"""Static controls on saved A-21k coordinates. The ESP scalar split,
near field, response tolerance and retained Fourier band stay fixed.
A spline replaces the ESP transfer only. No PME parameters are selected,
no trajectories are generated and none of the controls are timed.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,csv,os,sys,tempfile,subprocess
import numpy as np
from static_particles import Operator, Water, norm, rr
import fixed_grid_replay as old
import fixed_grid_screen as screen
from cross_operators import swap_window

path=old.DATA/'fixed_band.csv'
def inputs():
    for j,x,B in screen.first():yield 'screen',int(j),x,B
    for j,x,B,*_ in old.frames():yield 'later',int(j),x,B

def band(L):
    # Count the signed integer vectors before real FFT packing, excluding k=0.
    r=18*L/(.9*2*np.pi)
    i=np.arange(-int(r),int(r)+1,dtype=int)
    k=i[:,None,None]**2+i[None,:,None]**2+i[None,None,:]**2
    assert r<20
    return r,int(np.count_nonzero((k>0)&(k<=r*r)))

def process(args):
    stage,j,x,B=args
    L=float(B[0,0])
    np.testing.assert_allclose(B,L*np.eye(3))
    radius,count=band(L)
    s=Water(old.records,x,L,.9)
    if stage=='screen':
        approx=Operator(s,old.split,60)
        w,_,_=approx.solve()
        del approx
        ref=Operator(s,5.75/.9,144,16)
        u,_,_=ref.solve(w,tol=1.e-11)
        F=ref.force(u)
        del ref
    else:
        F,u=old.common[j]
    def solve(op):
        mu,rho,_=op.solve(u,tol=1.e-11)
        return op.force(mu),mu,rho
    # Diagnostic P=12 at N=80 is common to all widths. Check convergence
    # with a different N and P on the original five frames.
    wide=solve(Operator(s,old.split,80,12))
    def report(N,P,assignment,result):
        a=dict(stage=stage,frame=j,ref_nm=.9 if stage=='screen' else 1.2,L_nm=L,
               radius=radius,modes=count,N=N,P=P,window=assignment,residual=result[2])
        for key,y,r,b in zip(('force','dipole'),result[:2],(F,u),wide[:2]):
            ds=(y-b)/norm(r)
            db=(b-r)/norm(r)
            a[key]=rr(y,r)
            a[key+'_transfer']=norm(ds)
            a[key+'_wide']=norm(db)
            a[key+'_cross']=2*np.sum(ds*db)
        a['joint']=max(a['force'],a['dipole'])
        return a
    rows=[report(80,12,'sinc',wide)]
    if stage=='screen':
        rows.append(report(60,16,'sinc',solve(Operator(s,old.split,60,16))))
    for n in (60,72,80):
        op=Operator(s,old.split,n)
        rows.append(report(n,5,'fitted',solve(op)))
        spline=swap_window(op,old.split,'spline')
        rows.append(report(n,5,'spline',solve(spline)))
        del op,spline
    return rows

def verify(rows):
    records=[('screen',v) for v in screen.archived()]+[('later',v) for v in old.archived()]
    prior={(t,int(a['frame']),int(a['N'])):a for t,a in records}
    index={(a['stage'],int(a['frame']),int(a['N']),int(a['P']),a['window']) for a in rows}
    assert len(rows)==len(index)==180
    for a in rows:
        t,j,n,p,w=a['stage'],int(a['frame']),int(a['N']),int(a['P']),a['window']
        assert (t,j,n) in prior
        assert (p,w) in ((5,'fitted'),(5,'spline')) or (w=='sinc' and ((n,p)==(80,12) or (t=='screen' and (n,p)==(60,16))))
        assert 0<float(a['residual'])<=1.02e-11
        radius,count=band(float(a['L_nm']))
        np.testing.assert_allclose(radius,float(a['radius']),rtol=1e-13)
        assert count==int(a['modes'])
        ref='cpu' if t=='screen' else 'common'
        for q in ('force','dipole'):
            e,dt,db,c=[float(a[q+k]) for k in ('','_transfer','_wide','_cross')]
            np.testing.assert_allclose(e*e,dt*dt+db*db+c,rtol=1.e-8,atol=1.e-18)
            if w=='fitted':
                np.testing.assert_allclose(e,float(prior[t,j,n][q+'_'+ref]),rtol=2.e-6,atol=5.e-11)
        assert float(a['joint'])==max(float(a['force']),float(a['dipole']))
    return rows

def archived():
    with path.open() as f:return verify(list(csv.DictReader(f)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--check',action='store_true')
    opt=p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        lib=Path(folder)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                       str(Path(__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=opt.workers,initializer=old.init,initargs=[lib]) as pool:
            rows=[]
            for ix,group in enumerate(pool.map(process,inputs())):
                rows.extend(group)
                print('Frame',ix+1,'of 25',file=sys.stderr,flush=True)
                if not opt.check:
                    if not ix:
                        w=csv.DictWriter(sys.stdout,list(rows[0]))
                        w.writeheader()
                    w.writerows(group)
                    sys.stdout.flush()
    verify(rows)
    if opt.check:
        for a,b in zip(rows,archived()):
            for k in ('stage','frame','P','N','window','modes'):assert str(a[k])==b[k]
            for k in ('force','dipole','force_transfer','dipole_transfer','joint'):
                np.testing.assert_allclose(a[k],float(b[k]),atol=2.e-11,rtol=5.e-6)
            for k in ('force_cross','dipole_cross'):
                np.testing.assert_allclose(a[k],float(b[k]),atol=1.e-15,rtol=2.e-5)
        print('Verified the 180 fixed-band controls.')
if __name__=='__main__':main()
