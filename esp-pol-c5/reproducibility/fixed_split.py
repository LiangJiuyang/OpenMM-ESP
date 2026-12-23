"""Fixed-spline contrasts at the two A-21k grids of Fig. 2a.

Use the saved coordinates, references, automatic Gaussian parameter and
five-point table from the original controls. No selection, GPU or timing.
Without --check the static calculation prints a CSV to standard output.
"""
import csv, os, sys, tempfile, subprocess, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import fixed_grid_replay as old
import fixed_grid_screen as screen
import fixed_band as band
from static_particles import Operator, Water, rr
from cross_operators import swap_window

path=old.DATA/'fixed_split.csv'
fields=('force','dipole')
sizes=(60,80)

def compute(item):
    stage,j,x,B=item
    L=float(B[0,0])
    np.testing.assert_allclose(B,np.eye(3)*L)
    s=Water(old.records,x,L,.9)
    if stage=='screen':
        warm=Operator(s,old.split,60)
        w,_,_=warm.solve()
        del warm
        ref=Operator(s,5.75/.9,144,16)
        u,_,_=ref.solve(w,tol=1.e-11)
        F=ref.force(u)
        del ref
    else:
        F,u=old.common[j]
    out=[]
    for N in sizes:
        # Evaluate at the same coordinates with identical spline weights,
        # derivatives, stencil indices, grid origin and modulus corrections.
        g=Operator(s,old.alpha,N,5)
        y,res,_=g.solve(u,tol=1.e-11)
        a,b=rr(g.force(y),F),rr(y,u)
        p=swap_window(Operator(s,old.split,N,5),old.split,'spline')
        assert np.array_equal(p.ids,g.ids) and np.array_equal(p.w,g.w)
        del g
        v,r,_=p.solve(u,tol=1.e-11)
        c,d=rr(p.force(v),F),rr(v,u)
        del p
        out.append(dict(stage=stage,frame=j,ref_nm=.9 if stage=='screen' else 1.2,
            rc_nm=.9,N=N,P=5,alpha_inv_nm=old.alpha,gaussian_force=a,gaussian_dipole=b,
            prolate_force=c,prolate_dipole=d,gaussian_residual=res,prolate_residual=r))
    return out

def pairs(records):
    sp={(a['stage'],int(a['frame']),int(a['N']),a['window']):a for a in band.archived() if int(a['P'])==5}
    control={(stage,int(v['frame'])):v for stage,table in [('screen',screen.archived()),('later',old.archived())]
            for v in table if int(v['N'])==147}
    assert len(control)==25
    assert len(records)==50 and {(r['stage'],int(r['frame']),int(r['N'])) for r in records}=={
        (*k,n) for k in control for n in sizes}
    for r in records:
        stage=r['stage']
        j,n=int(r['frame']),int(r['N'])
        assert float(r['rc_nm'])==.9 and int(r['P'])==5
        assert abs(float(r['alpha_inv_nm'])-3.654825709716916)<1e-13
        assert float(r['ref_nm'])==(.9 if stage=='screen' else 1.2)
        res=[float(r[k+'_residual']) for k in ('prolate','gaussian')]
        assert all(0<a<1.02e-11 for a in res)
        ref=control[stage,j]
        suffix='cpu' if stage=='screen' else 'common'
        original=max(float(ref[q+'_'+suffix]) for q in fields)
        x=sp[stage,j,n,'spline']
        y=sp[stage,j,n,'fitted']
        for q in fields:
            np.testing.assert_allclose(float(x[q]),float(r['prolate_'+q]),rtol=5.e-6,atol=2.e-11)
        gs,ps=[max(float(r[op+'_'+q]) for q in fields) for op in ('gaussian','prolate')]
        fit=float(y['joint'])
        assert all(0<z<1 for z in (gs,ps,fit,original))
        yield dict(stage=stage,frame=j,ref_nm=float(r['ref_nm']),N=n,
            J_original147=original,J_gaussian_spline=gs,J_prolate_spline=ps,
            J_prolate_fitted=fit,gaussian_over_original=gs/original,
            prolate_over_original=ps/original,fitted_over_original=fit/original,
            split_ratio=gs/ps,window_ratio=ps/fit,
            force_ratio=float(r['gaussian_force'])/float(r['prolate_force']),
            dipole_ratio=float(r['gaussian_dipole'])/float(r['prolate_dipole']))

def outputs(records):
    """Separate force and dipole error ratios at N=80 in Fig. 2g,h."""
    control={(stage,int(a['frame'])):a for stage,arr in [('screen',screen.archived()),('later',old.archived())]
             for a in arr if int(a['N'])==147}
    fit={(a['stage'],int(a['frame'])):a for a in band.archived() if int(a['N'])==80 and int(a['P'])==5 and a['window']=='fitted'}
    assert len(control)==25 and set(control)==set(fit)
    for a in records:
        if int(a['N'])!=80:continue
        key=a['stage'],int(a['frame'])
        suffix='cpu' if key[0]=='screen' else 'common'
        assert float(a['ref_nm'])==float(fit[key]['ref_nm'])
        for metric in fields:
            referee=float(control[key][metric+'_'+suffix])
            for op in ['gaussian_spline','prolate_spline','prolate_fitted']:
                err=float(fit[key][metric] if op=='prolate_fitted' else a[op.split('_')[0]+'_'+metric])
                yield dict(stage=key[0],frame=key[1],ref_nm=float(a['ref_nm']),N=80,P=5,
                           output=metric,operator=op,relative_error=err,relative_error_147=referee,ratio=err/referee)

def joint_ratios(rows):
    """Aggregate errors within each method before forming the paired ratio."""
    groups = {}
    for row in rows:
        key = row['stage'], row['frame'], row['operator']
        by_output = groups.setdefault(key, {})
        assert row['output'] not in by_output
        by_output[row['output']] = row
    assert len(groups) == 75
    for (stage, frame, operator), pair in groups.items():
        f, u = pair['force'], pair['dipole']
        assert f['ref_nm'] == u['ref_nm'] and len(pair) == 2
        x, y = f['relative_error'], u['relative_error']
        p, q = f['relative_error_147'], u['relative_error_147']
        j = max(x, y) / max(p, q)
        assert x < y and p < q and j == u['ratio']
        yield dict(stage=stage, frame=frame, operator=operator, ref_nm=f['ref_nm'],
                   force80=x, dipole80=y, force147=p, dipole147=q,
                   joint80=max(x, y), joint147=max(p, q), joint_ratio=j,
                   force_ratio=x/p, dipole_ratio=y/q)

def archived():
    with path.open() as f:
        records=list(csv.DictReader(f))
    list(pairs(records))
    return records

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--check',action='store_true')
    options=ap.parse_args()
    expected=archived() if options.check else None
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                str(Path(__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        actual=[]
        with ProcessPoolExecutor(max_workers=options.workers,initializer=old.init,initargs=[lib]) as pool:
            for k,rows in enumerate(pool.map(compute,band.inputs())):
                print('Static frame',k+1,'of 25',file=sys.stderr,flush=True)
                actual.extend(rows)
                if not options.check:
                    if not k:
                        w=csv.DictWriter(sys.stdout,list(rows[0]))
                        w.writeheader()
                    w.writerows(rows)
                    sys.stdout.flush()
    list(pairs(actual))
    if options.check:
        for a,b in zip(actual,expected):
            for k in ('stage','frame','P','N','ref_nm','rc_nm'): assert str(a[k])==b[k]
            for op in ('gaussian','prolate'):
                for q in fields:
                    key=op+'_'+q
                    np.testing.assert_allclose(a[key],float(b[key]),rtol=5e-6,atol=2e-11)
        print('Verified 50 paired fixed-spline contrasts.')
if __name__=='__main__':main()
