"""Post hoc accuracy checks only. No device, dynamics or selection calls.
Reuse ten coordinates from the completed GPU comparison in double precision.
"""
from pathlib import Path
import csv,os,subprocess,tempfile,argparse
import numpy as np
from static_particles import (initialize,parse,Water,Operator,experiment,norm,rr,dotcos,rc)
from seven_cutoffs import DIR,DATA,only,screened,validate
def cases():
    # Compare fits at the two adjacent tested ESP grids and check cancellation.
    for fit in ('rank5','charge5'):
        for grid in (84,90):
            yield (fit,6,grid)
    yield ('rank5',12,30)
    # Coarsen the fastest PME setting without changing the split or cutoff.
    for grid in (72,80,84,90,96,100,108):
        yield ('PME',7,grid)
def experiments():
    validate()
    designs=experiment('controls')
    beta=only('plan')['beta'][1]
    records=parse()
    obs=screened('holdout')
    with np.load(DATA/'holdout.npz',allow_pickle=False) as data:
        coords,boxes,seeds,times=(data[k] for k in ('positions_nm','box_vectors_nm','seeds','times_ps'))
    for i,(x,B) in enumerate(zip(coords,boxes)):
        L=B[0,0]
        np.testing.assert_allclose(B,np.eye(3)*L)
        s=Water(records,x,L,rc)
        warm=Operator(s,designs['rank5'])
        u,_,_=warm.solve()
        del warm
        alt=Operator(s,5.4/rc,120,14)
        v,_,_=alt.solve(u)
        f=alt.force(v)
        del alt
        ref=Operator(s,5.75/rc,144,16)
        y,res,_=ref.solve(v,tol=1.e-11)
        force=ref.force(y)
        dy,df=rr(v,y),rr(f,force)
        assert max(dy,df)<5.e-8
        del ref,s
        last=None
        for fit,r,N in cases():
            if last!=r:
                test=Water(records,x,L,r/10)
                last=r
            gaussian=fit=='PME'
            p=beta/(r/10) if gaussian else designs[fit]
            op=Operator(test,p,N)
            u,rho,n=op.solve(y)
            fixed=op.force(y)
            fh=op.force(u)
            a,b=fixed-force,fh-fixed
            norm2=norm(force)**2
            np.testing.assert_allclose(rr(fh,force)**2,(norm(a)**2+norm(b)**2+2*np.sum(a*b))/norm2,rtol=1.e-10)
            k=('PME' if gaussian else 'ESP',r,N,int(gaussian))
            other=obs.get(k) if fit!='charge5' else None
            gf,gd=other['common'][i][:2] if other else (None,None)
            yield dict(seed=int(seeds[i]),time_ps=int(round(times[i])),fit=fit,rc_nm=r/10,N=N,
                beta=beta if gaussian else None,force=rr(fh,force),dipole=rr(u,y),
                fixed=rr(fixed,force),response=norm(b)/norm(force),cosine=dotcos(a,b),
                residual=rho,iterations=n,ref_residual=res,ref_force_change=df,ref_dipole_change=dy,
                gpu_common_force=gf,gpu_common_dipole=gd)
            del op
        del test
def readback():
    with (DIR/'selection_checks.csv').open() as stream:
        for v in csv.DictReader(stream):
            yield {k:(t if k=='fit' else float(t) if t else None) for k,t in v.items()}
def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    opts=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        initialize(lib)
        data=[]
        for v in experiments():
            print(v['seed'],v['time_ps'],v['fit'],v['N'],*[v[k] for k in ('force','dipole','gpu_common_force','gpu_common_dipole')],flush=True)
            data.append(v)
        if opts.out:
            with opts.out.open('w',newline='') as f:
                tmp=csv.DictWriter(f,list(data[0]))
                tmp.writeheader()
                tmp.writerows(data)
        if opts.check:
            old=list(readback())
            assert len(data)==len(old)==120
            for a,b in zip(data,old):
                for k in ['seed','time_ps','fit','rc_nm','N','beta','gpu_common_force','gpu_common_dipole']:
                    assert a[k]==b[k]
                for k in ['force','dipole','fixed','response','cosine']:
                    np.testing.assert_allclose(a[k],b[k],rtol=5.e-5,atol=1.e-11)
            print('Verified 120 post hoc calculations.')
if __name__=='__main__':run()
