"""Offline C5 stencil diagnostic for saved A-21k inputs only.
Run alongside static_particles.py. This script does not launch MD or predict a speedup.
"""
import sys,copy,os,subprocess,tempfile,csv
from pathlib import Path
import argparse
import numpy as np
from numpy.polynomial.legendre import leggauss
import static_particles as sp
from static_particles import Water,Operator,rr,norm,experiment,A

def exponent(m):
    return 16 if m=='weighted' else m

def density_series(m):
    c=np.asarray([1.,-3.,3.,-1.])
    powers=exponent(m)*np.arange(4)
    if m=='weighted':
        return np.r_[powers,powers+8],np.r_[c,4*c]
    return powers,c

def basis(t,m):
    # Quadratic B-spline convolved with (1-(2u)**m)**3 on [-1/2,1/2].
    # Integrate against (x-1/2-u)_+^2/2 with respect to the density.
    assert m in (2,16,'weighted')
    powers,c=density_series(m)
    Z=np.sum(c/(powers+1))
    def primitive(x):
        z=np.clip(x-.5,-.5,.5)*2
        a=np.zeros_like(z)
        b=np.zeros_like(z)
        d=np.zeros_like(z)
        g=np.zeros_like(z)
        for coeff,k in zip(c/Z,powers):
            w=z**k
            a+=coeff*(z*w+1)/(2*(k+1))
            b+=coeff*(z**2*w-1)/(4*(k+2))
            d+=coeff*(z**3*w+1)/(8*(k+3))
            g+=coeff*w
        v=x-.5
        return np.stack([.5*(v*v*a-2*v*b+d),v*a-b,a,g],axis=-1)
    # Values at the four integer shifts on a unit phase interval.
    q=[primitive(t+j) for j in range(4)]
    z0=q[0]
    z1=q[1]-3*z0
    z2=q[2]-3*q[1]+3*z0
    z3=q[3]-3*q[2]+3*q[1]-z0
    lanes=np.stack([z3,z2,z1,z0],axis=-2)
    np.testing.assert_allclose(lanes.sum(axis=-2)-np.array([1.,0,0,0]),0.,atol=2.e-13)
    return lanes

def stencil(op,m):
    s,N=op.s,op.N
    width=N/s.L
    head,phase=np.divmod(s.x*width,1.)
    ids=((head[:,:,None]+np.arange(-1,3))%N).astype(np.int32)
    w=basis(phase,m)*width**np.arange(4)
    z,a=leggauss(96)
    u=z/2
    g=a*(1-z**exponent(m))**3
    if m=='weighted':g*=1+4*z**8
    fr=np.fft.fftfreq(N)
    fourier=(np.cos(2*np.pi*fr[:,None]*u)@g)/g.sum()*np.sinc(fr)**3
    assert np.min(fourier)>.1
    old=sp.moduli(sp.arrays(next((sp.D/'profiles').glob('A21*'))),16,N)
    ratio=1/(old*fourier**2)
    alt=copy.copy(op)
    alt.P,alt.ids,alt.w=4,ids,w
    alt.m=op.m*ratio[:,None,None]*ratio[None,:,None]*ratio[None,None,:N//2+1]
    alt.rhs=op.rhs-op.mesh(s.d,True)+alt.mesh(s.d,True)
    return alt

def uu_force(op,mu):
    # Only the induced-induced mesh energy changes.
    v=copy.copy(op)
    v.s=copy.copy(op.s)
    v.s.q=np.zeros_like(op.s.q)
    v.s.Q=np.zeros_like(op.s.Q)
    return v.mesh(mu,True,True)[2]

def delta_U(op,alt,mu):
    return -.5*np.sum(mu*(alt.mesh(mu)-op.mesh(mu)))*138.93545764438198

class Hybrid(Operator):
    def coupled(self,moment):
        return self.uu.coupled(moment)
    def force(self,moment):
        return super().force(moment)+(uu_force(self.uu,moment)-uu_force(self,moment))*138.93545764438198

def make_hybrid(op,alt):
    h=Hybrid.__new__(Hybrid)
    h.__dict__=op.__dict__.copy()
    h.uu=alt
    return h

def check_basis(m):
    phase=np.linspace(0.,1.,257)
    v=basis(phase,m)
    d=np.arange(-1,3)-phase[:,None]
    moments=[np.sum(v[:,:,0]*d**j,axis=1) for j in range(4)]
    assert max(np.ptp(a) for a in moments[:3])<1.e-12
    assert np.ptp(moments[3])>1.e-7
    assert np.max(np.abs(v[0,:3]-v[-1,1:]))<1e-12
    assert np.max(np.abs([v[0,3],v[-1,0]]))<1e-12
    # Continuity through order five follows from the two derivatives
    # of g at the endpoints. Verify derivatives one to three numerically.
    u=np.linspace(.01,.99,100)
    h=1.e-5
    diff=(basis(u+h,m)-basis(u-h,m))/(2*h)
    assert np.max(abs(diff[:,:,:3]-basis(u,m)[:,:,1:]))<2.e-6

def gradient(op,alt,u,m):
    delta=(uu_force(alt,u)-uu_force(op,u))*138.93545764438198
    h=5.e-6
    d=delta/np.max(abs(delta))
    # Stay on the current polynomial piece of the rounded P5 coefficients.
    # Only the finite-difference direction is masked. All norms use all particles.
    phase=op.s.x*(op.N/op.s.L)*16
    d[abs(phase-np.rint(phase))<1.05*h*(op.N/op.s.L)*16]=0
    assert np.count_nonzero(d)>.98*d.size
    def energy(h):
        x=op.s.x+d*h
        v=copy.copy(op)
        v.s=copy.copy(op.s)
        v.s.x=x
        v.ids,v.w,_=sp.mesh_weights(x,v.s.L,op.N,5)
        return delta_U(v,stencil(v,m),u)
    predicted=-np.sum(delta*d)
    z=abs((energy(h)-energy(-h))/(2*h*predicted)-1)
    print('P4-P5 directional error',op.s.rc,op.N,m,z,file=sys.stderr,flush=True)
    return z

def trials(extended=False):
    for m in [2,16,'weighted']:check_basis(m)
    designs=experiment('controls')
    records=sp.parse()
    with np.load(A/'frames.npz',allow_pickle=False) as f:
        coords,boxes,frames=(f[k] for k in ['positions_nm','box_vectors_nm','indices'])
    for i,(x,B,frame) in enumerate(zip(coords,boxes,frames)):
        s=Water(records,x,B[0,0],.9)
        warm=Operator(s,designs['rank5'])
        u,_,_=warm.solve()
        del warm
        ref=Operator(s,5.75/.9,144,16)
        y,res,_=ref.solve(u,tol=1e-11)
        force=ref.force(y)
        del ref
        for radius,n in ([(.6,90),(.6,96),(.6,108),(.9,60)] if extended else [(.6,90),(.6,96),(.9,60)]):
            water=Water(records,x,B[0,0],radius) if radius!=.9 else s
            op=Operator(water,designs['rank5'],n)
            for m in (['weighted'] if extended and n!=108 else [0,2,16,'weighted'] if extended else [0,2,16]):
                if m:
                    alt=stencil(op,m)
                    hybrid=make_hybrid(op,alt)
                tests=[('P5',op)] if m==0 else [('P4_all',alt),('P4_mutual',hybrid)]
                for code,test in tests:
                    mu,res,it=test.solve(y)
                    f=test.force(mu)
                    work=None
                    if i==0 and code=='P4_mutual':
                        work=gradient(op,alt,mu,m)
                        assert np.isfinite(work) and work<2e-6,work
                    yield dict(frame=int(frame),rc_nm=radius,N=n,assignment=code,m=m,
                               multipole_force=rr(f,force),dipole=rr(mu,y),residual=res,
                               extra_work_check=work)
                    del test
                if m:del alt,hybrid
                del tests
            del water,op
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended',action='store_true',help='Include the weighted four-point window and a finer grid')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        sp.initialize(lib)
        writer=None
        for row in trials(args.extended):
            if writer is None:
                writer=csv.DictWriter(sys.stdout,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
