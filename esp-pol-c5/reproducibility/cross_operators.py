"""Post-selection numerical controls on every common grid in the A-21k refinement.
No GPU calls, MD or timing. Write CSV to stdout, or compare a previously generated CSV.
"""
import os, argparse, csv, subprocess, sys, tempfile, functools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import static_particles as sp
from static_particles import Water,Operator,rr
from assignment_validation import frames
import joint_tuning as joint

def common_grids():
    return [(int(r),n) for r,(a,b) in joint.only('plan')['grids'].items() for n in a if n in b]
def swap_window(applied,p,scheme):
    # Hold the scalar, near terms, self field, grid and cutoff fixed. Exchange
    # all spreading and gather weights together with the Fourier correction.
    op=applied
    s=op.s
    assert op.P==5
    orig=np.isscalar(p)
    new=scheme=='spline'
    if orig==new:return op
    _,_,old=sp.mesh_weights(s.x,s.L,op.N,5,orig)
    ids,w,weights=sp.mesh_weights(s.x,s.L,op.N,5,new)
    assert np.min(old)>0 and np.min(weights)>0
    factor=weights/old
    op.ids,op.w=ids,w
    op.m*=factor[:,None,None]*factor[None,:,None]*factor[None,None,:op.N//2+1]
    op.rhs=op.near()+op.mesh(s.d,True)+op.self_field*s.d
    return op
def prepare(lib):
    global designs,records,screen
    sp.initialize(lib)
    designs=sp.experiment('controls')
    records=sp.parse()
    screen=joint.validate_screen('initial')
def compute(data):
    index,(x,B,metadata)=data
    L=B[0,0]
    np.testing.assert_allclose(B,np.eye(3)*L)
    s=Water(records,x,L,.9)
    warm=Operator(s,designs['rank5'])
    u,_,_=warm.solve()
    del warm
    ref=Operator(s,5.75/.9,144,16)
    y,res,_=ref.solve(u,tol=1.e-11)
    F=ref.force(y)
    del ref,s
    result=[]
    for r,N in common_grids():
        s=Water(records,x,L,r/100)
        for design,scalar,which in [
            ('gauss1',joint.beta[0]*100/r,('PME',r,N,0)),
            ('gauss2',joint.beta[1]*100/r,('PME',r,N,1)),
            ('rank',designs['rank5'],('ESP',r,N,0)),
            ('charge',designs['charge5'],('ESP',r,N,2))]:
            op=Operator(s,scalar,N)
            same='spline' if np.isscalar(scalar) else 'fitted'
            for rule in [same,'fitted' if same=='spline' else 'spline']:
                op=swap_window(op,scalar,rule)
                mu,rho,n=op.solve(y,tol=1.e-10)
                f=op.force(mu)
                a,b=rr(f,F),rr(mu,y)
                gpu=joint.matrices(screen[which])[1,index,:2] if same==rule else [None,None]
                assert np.isfinite(a+b) and rho<1.e-10
                result.append(dict(snapshot=index,**metadata,rc_nm=r/100,N=N,scalar=design,
                   beta=joint.beta[which[3]] if np.isscalar(scalar) else None,assignment=rule,points=5,
                   force=a,dipole=b,solver_residual=rho,iterations=n,gpu_force=gpu[0],gpu_dipole=gpu[1]))
            del op
        del s
    return result
def verify(R):
    assert common_grids()==[(55,108),(60,96)]
    assert len(R)==len(set((v['snapshot'],v['rc_nm'],v['scalar'],v['assignment']) for v in R))==240
    for r,N in common_grids():
        for scalar in ('gauss1','gauss2','rank','charge'):
            for rule in ('spline','fitted'):
                rs=[v for v in R if round(100*float(v['rc_nm']))==r and v['scalar']==scalar and v['assignment']==rule]
                assert len(rs)==15 and all(int(a['N'])==N and int(a['points'])==5 for a in rs)
                assert sorted(int(a['snapshot']) for a in rs)==list(range(15))
                assert all(0<float(a['solver_residual'])<1.e-10 for a in rs)
                native=(rule=='spline')==scalar.startswith('gauss')
                for v in rs:
                    for k in ('force','dipole'):
                        assert np.isfinite(float(v[k])) and float(v[k])>0
                        if native:assert abs(float(v[k])-float(v['gpu_'+k]))<1.e-6
                        else:assert v['gpu_'+k] in ('',None)
    return R
def archived():
    with (joint.DATA/'cross_operators.csv').open() as f:return verify(list(csv.DictReader(f)))
def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--workers',type=int,default=1)
    args.add_argument('--check',action='store_true')
    opt=args.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        writer=None
        expect=archived() if opt.check else []
        count=0
        with ProcessPoolExecutor(max_workers=opt.workers,initializer=prepare,initargs=[lib]) as pool:
            for results in pool.map(compute,enumerate(frames())):
                for row in results:
                    if opt.check:
                        entry=expect[count]
                        for k in ('snapshot','scalar','assignment','N'):assert str(row[k])==entry[k]
                        for k in ('force','dipole'):np.testing.assert_allclose(row[k],float(entry[k]),rtol=1.e-5,atol=1.e-10)
                    else:
                        if writer is None:
                            writer=csv.DictWriter(sys.stdout,list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    count+=1
                sys.stdout.flush()
        assert count==240
        if opt.check:print(count,'static comparisons verified')
if __name__=='__main__':main()
