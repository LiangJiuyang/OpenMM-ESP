"""Hold all coordinates and the permanent source grid fixed. Shift the four-point
induced-pair mesh by 0 or half a cell per axis using both spread and gather.
This is a static CPU diagnostic separate from screening and timing.
"""
from assignment_check import sp,Operator,Water,stencil,make_hybrid,rr,basis
from assignment_validation import frames
from force_vectors import frames as later
from cross_operators import prepare
import cross_operators as base
from joint_tuning import DATA
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import csv,os,sys,argparse,subprocess,tempfile,itertools

def inputs():
    for j,(x,B,meta) in enumerate(frames()):yield j,x,B,'screen'
    for j,x,B,*rest in later():yield j,x,B,'later'
def shifted(op,offset):
    # Change only the coordinate-to-cell mapping. Same inverse moduli.
    q=stencil(op,'weighted')
    if any(offset):
        head,phase=np.divmod(op.s.x*(op.N/op.s.L)+np.asarray(offset),1.)
        q.ids=((head[:,:,None]+np.arange(-1,3))%op.N).astype(np.int32)
        q.w=basis(phase,'weighted')*(op.N/op.s.L)**np.arange(4)
    # The hybrid reads only the induced coupling from q.
    h=make_hybrid(op,q)
    assert h.rhs is op.rhs and h.s is op.s
    return h

def process(item):
    idx,x,B,stage=item
    L=B[0,0]
    np.testing.assert_allclose(B,np.eye(3)*L)
    w=Water(base.records,x,L,.6)
    op=Operator(w,base.designs['charge5'],90)
    ref=Operator(Water(base.records,x,L,.9),5.75/.9,144,16)
    y,_,_=op.solve()
    u,r,_=ref.solve(y,tol=1.e-11)
    F=ref.force(u)
    del ref
    out=[]
    for delta in itertools.product([0.,.5],repeat=3):
        h=shifted(op,delta)
        v,e,_=h.solve(u,tol=1.e-11)
        f=h.force(v)
        out.append(dict(stage=stage,frame=idx,dx=delta[0],dy=delta[1],dz=delta[2],
            force=rr(f,F),dipole=rr(v,u),residual=e,ref_residual=r))
    return out

def check(rows):
    assert len(rows)==280
    from cross_width import archived
    from finalist_controls import archived as extra
    ref=[v for v in archived() if v['scalar']=='charge' and v['uu']=='4' and float(v['rc_nm'])==.6]
    part=[a for a in extra() if a['method']=='ESP' and a['selected']=='1']
    assert len(ref)==15 and len(part)==20
    for i in range(35):
        a=rows[i*8]
        for j,delta in enumerate(itertools.product([0.,.5],repeat=3)):
            q=rows[i*8+j]
            assert q['stage']==('screen' if i<15 else 'later')
            assert int(q['frame'])==(i if i<15 else i-15)
            assert tuple(float(q[k]) for k in ('dx','dy','dz'))==delta
            assert 0<max(float(q[k]) for k in ['residual','ref_residual'])<1.02e-11
            assert min(float(q[k]) for k in ['force','dipole'])>0
        for name in ['force','dipole']:
            cmp=ref[i][name] if i<15 else part[i-15][name+'_cpu']
            np.testing.assert_allclose(float(a[name]),float(cmp),rtol=1.e-5,atol=3.e-10)
    return rows
def archived():
    with (DATA/'relative_origin.csv').open() as f:return check(list(csv.DictReader(f)))

def summary(rows):
    for stage in ('screen','later'):
        for delta in itertools.product([0.,.5],repeat=3):
            a=[v for v in rows if v['stage']==stage and tuple(float(v[k]) for k in ['dx','dy','dz'])==delta]
            assert len(a)==(15 if stage=='screen' else 20)
            z=np.asarray([[float(v[c]) for c in ['force','dipole']] for v in a])
            yield dict(stage=stage,dx=delta[0],dy=delta[1],dz=delta[2],n=len(a),force_max=z[:,0].max(),
                       dipole_max=z[:,1].max(),exceed_force=int(sum(z[:,0]>1.e-4)),exceed_dipole=int(sum(z[:,1]>1.e-4)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
               str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=prepare,initargs=[lib]) as p:
            rows=[]
            for batch in p.map(process,inputs()):
                rows.extend(batch)
                if len(rows)%40==0:print('Frames',len(rows)//8,file=sys.stderr,flush=True)
    check(rows)
    if args.check:
        for a,b in zip(rows,archived()):
            for k in ['force','dipole']:np.testing.assert_allclose(a[k],float(b[k]),atol=3.e-10,rtol=1.e-5)
        print('Verified 35 frames, each with 8 relative mesh origins')
    else:
        w=csv.DictWriter(sys.stdout,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':main()
