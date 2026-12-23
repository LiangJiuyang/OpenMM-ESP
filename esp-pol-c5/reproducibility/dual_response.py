"""Exercise the reciprocal Hessian contraction on distinct test right-hand sides.
Static double-precision control on frame 15, no simulation, GPU, timing or training.
"""
import sys,csv,os,subprocess,tempfile,copy
from pathlib import Path
import numpy as np
from assignment_validation import frames
from assignment_check import stencil,make_hybrid,uu_force,sp,norm,Operator,Water
from joint_tuning import DATA

KE=138.93545764438198
N=90
radius=.60
eps=1.e-12
def hessian(alt,dip):
    v=copy.copy(alt)
    v.s=copy.copy(alt.s)
    v.s.q=np.zeros_like(v.s.q)
    v.s.Q=np.zeros_like(v.s.Q)
    return v.mesh(dip,True,True)[1]

def measure():
    records=sp.parse()
    p=sp.experiment('controls')['charge5']
    x,B,meta=next(frames())
    L=B[0,0]
    assert meta['frame']==15
    def make(t):
        s=Water(records,t,L,radius)
        op=Operator(s,p,N)
        return make_hybrid(op,stencil(op,'weighted'))
    center=make(x)
    rng=np.random.default_rng(59261)
    a=rng.normal(size=x.shape)
    a*=norm(center.rhs)/norm(a)
    zero=np.zeros_like(x)
    def solve(op,sign,guess=None):
        work=copy.copy(op)
        work.rhs=op.rhs+sign*a
        return work.solve(guess,tol=eps)[:2]
    d,ed=solve(center,+1)
    q,eq=solve(center,-1)
    u=(d+q)/2
    v=(d-q)/2
    # Permanent and permanent-induced blocks depend on u. The near
    # quadratic term evaluated at u is corrected by subtracting Q(v).
    # The induced mesh term is reconstructed from opposite dipoles.
    alt=center.uu
    near=lambda t:center.near(t)[2]
    base=center.force(u)-KE*(uu_force(alt,u)+(near(v)+near(-v))/2-near(zero))
    hd,hq=hessian(alt,d),hessian(alt,q)
    mv=lambda h,t:np.einsum('ijk,ik->ij',h,t)
    f=base-KE*(mv(hd,q)+mv(hq,d))/2
    wrong=base-KE*(mv(hd,d)+mv(hq,q))/2
    def energy(t):
        op=make(t)
        uu,r=solve(op,+1,d)
        vv,s=solve(op,-1,q)
        # At stationarity the reduced energy can use either reciprocal contraction.
        lhs=np.sum((op.rhs-a)*uu)
        rhs=np.sum((op.rhs+a)*vv)
        assert abs(lhs-rhs)<1.e-10*max(abs(lhs),1.)
        return sp.energy_fixed(op.s,p,zero,N)-KE*(lhs+rhs)/4,max(r,s)
    phases=x*(N/L)*16
    dirs=[('force',f),('crossed minus same',f-wrong),('seeded normal',rng.normal(size=x.shape))]
    for name,w in dirs:
        w=w/abs(w).max()
        w[abs(phases-np.rint(phases))<1.1*5.e-6*(N/L)*16]=0
        frac=np.count_nonzero(w)/w.size
        assert frac>.98
        target=-np.sum(f*w)
        ctrl=-np.sum(wrong*w)
        for h in [5.e-6,2.5e-6]:
            lo,em=energy(x-h*w)
            hi,ep=energy(x+h*w)
            deriv=(hi-lo)/(2*h)
            yield dict(frame=15,rc_nm=radius,N=N,uu=4,seed=59261,perturbation_over_field=norm(a)/norm(center.rhs),
                    channel_distance_over_direct=norm(d-q)/norm(d),direction=name,active_fraction=frac,
                    h_nm=h,minus_kJ_mol=lo,plus_kJ_mol=hi,quotient=deriv,opposite_channel=target,same_channel=ctrl,
                    opposite_error=abs(target/deriv-1),same_error=abs(ctrl/deriv-1),
                    largest_scaled_residual=max(ed,eq,em,ep))

def archived():
    with (DATA/'dual_response.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==6 and len({(r['direction'],r['h_nm']) for r in rows})==6
    for rr in rows:
        r={k:float(v) for k,v in rr.items() if k!='direction'}
        assert r['frame']==15 and r['N']==90 and r['uu']==4
        assert r['largest_scaled_residual']<=1.01*eps and r['active_fraction']>.98
        slope=(r['plus_kJ_mol']-r['minus_kJ_mol'])/(2*r['h_nm'])
        np.testing.assert_allclose(slope,r['quotient'])
        for k in ('opposite','same'):
            np.testing.assert_allclose(abs(r[k+'_channel']/slope-1),r[k+'_error'])
    return rows
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                       str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        sp.initialize(lib)
        rows=list(measure())
    if '--check' in sys.argv:
        for a,b in zip(rows,archived()):
            assert a['direction']==b['direction']
            for k in ('opposite_channel','same_channel','quotient'):
                np.testing.assert_allclose(a[k],float(b[k]),rtol=1.e-5,atol=1.e-6)
        print('Checked',len(rows),'projections with two different right-hand sides.')
    else:
        writer=csv.DictWriter(sys.stdout,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
