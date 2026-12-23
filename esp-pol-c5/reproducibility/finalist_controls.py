"""Re-evaluate the numerical operators on the archived follow-up configurations.
Run after selection. Double precision only. No timings, new MD, GPU calls or changes
to the original two-method screen. The two extra control splits were not timed.
"""
from assignment_check import sp, Operator, Water, stencil, make_hybrid, rr
from origin_checks import single
from joint_tuning import DATA, times, fields, winners, beta
from force_vectors import frames, archived as vector_archive
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import csv, os, sys, tempfile, argparse, subprocess

def init(lib):
    global profiles, records, common
    sp.initialize(lib)
    profiles=sp.experiment('controls')
    profiles['single5']=single()
    records=sp.parse()
    with np.load(DATA/'vectors'/'ref-120.npz') as f:
        common=f['vectors'][:,:2].copy()
    assert common.shape==(20,2,21480,3)

def catalog():
    keys=sorted(times())
    assert len(keys)==12
    for k in keys:
        yield dict(**fields(k),timed=1,selected=int(k in winners().values()))
    for label in ('rank','single'):
        a=fields(('ESP',60,90,1))
        a['fit']=label
        yield dict(**a,timed=0,selected=0)

def compute(item):
    ix,x,B,gen,t,seed=item
    L=B[0,0]
    assert np.allclose(B,np.eye(3)*L)
    ref=Operator(Water(records,x,L,.9),5.75/.9,144,16)
    u,res,_=ref.solve(common[ix,1],tol=1.e-11)
    F=ref.force(u)
    del ref
    rows=[]
    for j,method in enumerate(catalog()):
        r=method['rc_nm']
        w=Water(records,x,L,r)
        scalar=method['alpha_rc']/r if method['method']=='PME' else profiles[method['fit']+'5']
        op=Operator(w,scalar,method['N'])
        if method['induced_pair_P']==4:
            op=make_hybrid(op,stencil(op,'weighted'))
        y,e,_=op.solve(u,tol=1.e-11)
        f=op.force(y)
        rows.append(dict(frame=ix,generator=str(gen),seed=int(seed),time_ps=int(round(t)),
            setting=j+1,**method,force_cpu=rr(f,F),dipole_cpu=rr(y,u),
            force_common=rr(f,common[ix,0]),dipole_common=rr(y,common[ix,1]),
            residual=e,ref_residual=res))
        del op,w
    return rows

channels=['force_cpu','dipole_cpu','force_common','dipole_common']
def check(data):
    opts=list(catalog())
    assert len(data)==len(opts)*20==280
    prior={(int(v['frame_index']),v['method'],v['channel']):v for v in vector_archive()[0]}
    for i,row in enumerate(data):
        ix,j=divmod(i,14)
        assert int(row['frame'])==ix and int(row['setting'])==j+1
        for key,v in opts[j].items():
            assert str(v)==str(row[key]) or (v is None and row[key]=='')
        assert 0<max(float(row[k]) for k in ('residual','ref_residual'))<1.02e-11
        assert all(np.isfinite(float(row[k])) and float(row[k])>0 for k in channels)
        if int(row['selected']):
            for k,h in [('force_cpu','multipole'),('dipole_cpu','dipoles')]:
                ref=prior[ix,row['method'],h]
                assert row['generator']==ref['generator'] and int(row['seed'])==int(ref['velocity_seed'])
                assert int(row['time_ps'])==int(ref['time_ps'])
                np.testing.assert_allclose(float(row[k]),float(ref['cpu_error']),atol=3.e-10,rtol=1.e-5)
    return data

def archived():
    with (DATA/'finalist_controls.csv').open() as f:return check(list(csv.DictReader(f)))

def maxima(rows):
    for j,method in enumerate(catalog()):
        block=[row for row in rows if int(row['setting'])==j+1]
        vals=np.asarray([[float(row[k]) for k in channels] for row in block])
        yield dict(setting=j+1,**method,**dict(zip(channels,vals.max(axis=0))),
                   n_over_1e4=int(sum(vals.max(axis=1)>1.e-4)),
                   n_over_95e6=int(sum(vals.max(axis=1)>9.5e-5)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
               str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=[lib]) as p:
            rows=[]
            for batch in p.map(compute,frames()):
                rows.extend(batch)
                print('Checked frame',len(rows)//14,file=sys.stderr,flush=True)
    check(rows)
    if args.check:
        for a,b in zip(rows,archived()):
            for k in channels:np.testing.assert_allclose(a[k],float(b[k]),atol=3.e-10,rtol=1.e-5)
        print('Checked all 280 configurations and operators')
    else:
        w=csv.DictWriter(sys.stdout,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':main()
