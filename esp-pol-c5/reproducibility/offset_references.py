"""Compare the eight fixed-permanent-grid offsets with two stored reference vectors.
Use the 20 later AMOEBA configurations with the 0.60 nm and 1.20 nm references.
No new trajectory, simulation settings or timing.
"""
from relative_origin import archived as offsets, shifted
from assignment_check import sp, Operator, Water, rr
from joint_tuning import DATA
from force_vectors import frames
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import csv,os,sys,tempfile,argparse,subprocess,itertools

output=DATA/'offset_references.csv'
metrics=['force60','dipole60','force120','dipole120']
def init(lib):
    global records,ref,profile
    sp.initialize(lib)
    records=sp.parse()
    profile=sp.experiment('controls')['charge5']
    ref={}
    for n in (60,120):
        with np.load(DATA/'vectors'/('ref-%s.npz'%n),allow_pickle=False) as f:
            ref[n]=f['vectors'][:,:2].copy()
        assert ref[n].shape==(20,2,21480,3)
def compute(item):
    ix,x,B,gen,t,seed=item
    L=B[0,0]
    np.testing.assert_allclose(B,np.eye(3)*L)
    op=Operator(Water(records,x,L,.6),profile,90)
    rows=[]
    for d in itertools.product([0.,.5],repeat=3):
        h=shifted(op,d)
        u,e,_=h.solve(ref[120][ix,1],tol=1.e-11)
        f=h.force(u)
        v=dict(frame=ix,generator=str(gen),seed=int(seed),time_ps=int(round(t)),
            dx=d[0],dy=d[1],dz=d[2],aligned_axes=int(2*sum(d)),residual=e)
        for n in (60,120):
            v['force'+str(n)]=rr(f,ref[n][ix,0])
            v['dipole'+str(n)]=rr(u,ref[n][ix,1])
        rows.append(v)
    return rows

def check(rows):
    old=[v for v in offsets() if v['stage']=='later']
    assert len(rows)==len(old)==160
    for i,(v,a) in enumerate(zip(rows,old)):
        assert int(v['frame'])==int(a['frame'])==i//8
        assert all(float(v[k])==float(a[k]) for k in ('dx','dy','dz'))
        assert int(v['aligned_axes'])==2*sum(float(v[k]) for k in ('dx','dy','dz'))
        assert 0<float(v['residual'])<1.02e-11
        assert all(0<float(v[k])<1 for k in metrics)
        assert int(v['time_ps'])==20*((i//8)%5+1)
    return rows

def archived():
    with output.open() as f:return check(list(csv.DictReader(f)))
def summary(rows):
    orig=[v for v in offsets() if v['stage']=='later']
    for j in range(8):
        r=rows[j::8]
        s=orig[j::8]
        for width,ref in ((60,r),(90,s),(120,r)):
            a=np.array([[float(v[k+('' if width==90 else str(width))]) for k in ['force','dipole']] for v in ref])
            assert a.shape==(20,2)
            yield dict(dx=float(r[0]['dx']),dy=float(r[0]['dy']),dz=float(r[0]['dz']),
                 aligned_axes=int(r[0]['aligned_axes']),reference_nm=width/100,frames=len(a),
                 force_max=a[:,0].max(),dipole_max=a[:,1].max(),
                 force_fail=int(sum(a[:,0]>1.e-4)),dipole_fail=int(sum(a[:,1]>1.e-4)),
                 joint_fail=int(sum(a.max(axis=1)>1.e-4)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
               str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=[lib]) as p:
            rows=[]
            for group in p.map(compute,frames()):
                rows.extend(group)
                print('Checked frame',len(rows)//8,file=sys.stderr,flush=True)
    check(rows)
    if args.check:
        for a,b in zip(rows,archived()):
            for k in metrics:
                np.testing.assert_allclose(a[k],float(b[k]),atol=1.e-11,rtol=1.e-6)
                assert (a[k]<=1.e-4)==(float(b[k])<=1.e-4)
            for k in ('frame','generator','seed','time_ps','dx','dy','dz'):
                assert str(a[k])==b[k]
        print('160 offset evaluations agree with the archived data.')
    else:
        w=csv.DictWriter(sys.stdout,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':main()
