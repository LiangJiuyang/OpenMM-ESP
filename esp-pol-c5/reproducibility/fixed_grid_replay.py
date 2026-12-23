"""Check fixed 0.9 nm settings on 20 existing A-21k frames in double precision.
No trajectory generation, retiming or parameter selection. Uses the independent
CPU operator and two references. By default emits a CSV to standard output.
Use --check to recompute and compare with the supplied CSV.
"""
from assignment_check import sp, Operator, Water, rr
from joint_tuning import DATA
from force_vectors import frames
from audit_c5 import read
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import csv,os,sys,tempfile,argparse,subprocess

SETTINGS=(('PME',147),('ESP',60),('ESP',72),('ESP',80))
metrics=('force_cpu','dipole_cpu','force_common','dipole_common')
output=DATA/'fixed_grid_replay.csv'

def init(lib):
    global records,common,split,alpha
    sp.initialize(lib)
    records=sp.parse()
    split=sp.experiment('controls')['rank5']
    params={float(r['alpha_inv_nm']) for r in read('scan_frames') if
            r['study']=='mesh' and r['method']=='PME' and r['grid']=='147'}
    alpha,=params
    assert abs(alpha-3.654825709716916)<1.e-13
    with np.load(DATA/'vectors'/'ref-120.npz',allow_pickle=False) as f:
        common=f['vectors'][:,:2].copy()
    assert common.shape==(20,2,21480,3)

def compute(item):
    ix,x,B,gen,t,seed=item
    L=B[0,0]
    np.testing.assert_allclose(B,np.eye(3)*L)
    water=Water(records,x,L,.9)
    ref=Operator(water,5.75/.9,144,16)
    u,res,_=ref.solve(common[ix,1],tol=1.e-11)
    F=ref.force(u)
    del ref
    rows=[]
    for name,n in SETTINGS:
        op=Operator(water,alpha if name=='PME' else split,n,5)
        y,e,_=op.solve(u,tol=1.e-11)
        f=op.force(y)
        rows.append(dict(frame=ix,generator=str(gen),seed=int(seed),time_ps=int(round(t)),
                        method=name,N=n,rc_nm=.9,P=5,
                        force_cpu=rr(f,F),dipole_cpu=rr(y,u),
                        force_common=rr(f,common[ix,0]),dipole_common=rr(y,common[ix,1]),
                        residual=e,ref_residual=res))
        del op
    return rows

def check(rows):
    assert len(rows)==80
    for i,v in enumerate(rows):
        j,k=divmod(i,4)
        assert (v['method'],int(v['N']))==SETTINGS[k]
        assert int(v['frame'])==j and float(v['rc_nm'])==.9 and int(v['P'])==5
        assert max(float(v[key]) for key in ('residual','ref_residual'))<1.02e-11
        assert all(0<float(v[k])<1 for k in metrics)
        assert int(v['time_ps'])==20*(j%5+1)
        assert all(v[k]==rows[4*j][k] for k in ['seed','generator','time_ps'])
    return rows

def archived():
    with output.open() as f:return check(list(csv.DictReader(f)))

def summaries(rows):
    for ref in ('cpu','common'):
        for name,n in SETTINGS:
            def pair(N):
                vs=[v for v in rows if int(v['N'])==N]
                return np.array([[float(v[m+'_'+ref]) for m in ('force','dipole')] for v in vs])
            f=pair(n)
            baseline=pair(147)
            ratio=f.max(axis=1)/baseline.max(axis=1)
            yield dict(reference_nm=.9 if ref=='cpu' else 1.2,method=name,N=n,frames=len(f),
                       max_force=f[:,0].max(),max_dipole=f[:,1].max(),
                       joint_pass=int((f.max(axis=1)<=1e-4).sum()),
                       joint_below_pme=int((ratio<1).sum()),force_below_pme=int((f[:,0]<baseline[:,0]).sum()),
                       dipole_below_pme=int((f[:,1]<baseline[:,1]).sum()),
                       ratio_min=ratio.min(),ratio_max=ratio.max())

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
            for group in p.map(compute,frames()):
                rows.extend(group)
                print('Checked frame',len(rows)//4,file=sys.stderr,flush=True)
    check(rows)
    if args.check:
        for a,b in zip(rows,archived()):
            for k in metrics:np.testing.assert_allclose(a[k],float(b[k]),atol=3.e-10,rtol=1.e-5)
            for k in ('generator','seed','time_ps','method','N'):assert str(a[k])==b[k]
        print('All 80 evaluations agree with the archive.')
    else:
        w=csv.DictWriter(sys.stdout,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':main()
