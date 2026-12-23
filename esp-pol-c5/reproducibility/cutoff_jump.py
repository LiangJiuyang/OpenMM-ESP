"""Force limits for oxygen pairs in five A-21k configurations.
Uniformly move each pair along its separation axis. Keep both orientations
and the reference induced dipoles fixed. No trajectory is generated.
"""
import os,csv,tempfile,subprocess,argparse
from pathlib import Path
import numpy as np
import static_particles as sp
from endpoint_test import radial,experiment
from origin_checks import single
def norm(x):return np.sqrt(np.mean(np.sum(x*x,axis=1)))
def dot(u,v):return np.sum(u*v,axis=1,keepdims=True)
def mul(T,v):return np.einsum('nij,nj->ni',T,v)
def terms(s,mu,i,j,r):
    qi,qj=s.q[i,None],s.q[j,None]
    u,v=s.d[i]+mu[i],s.d[j]+mu[j]
    I,J=s.Q[i],s.Q[j]
    A,B=mul(I,r),mul(J,r)
    a,c=dot(u,r),dot(v,r)
    g,h=dot(r,A),dot(r,B)
    ij=np.sum(I*J,axis=(1,2))[:,None]
    t=[qi*qj,qi*c-qj*a+dot(u,v),qi*h+qj*g-a*c+2*(dot(u,B)-dot(v,A)+ij),
       c*g-a*h-4*dot(A,B),g*h]
    d=[qi*v-qj*u,2*(qi*B+qj*A+mul(J,u)-mul(I,v))-c*u-a*v,
       g*v-h*u+2*(c*A-a*B)-4*(mul(I,B)+mul(J,A)),2*(g*B+h*A),0]
    return t,[w*r-z for w,z in zip(t,d)]
def process(s,mu,rc,profiles,frame):
    ij=sp.cKDTree(s.x[::3]%s.L,boxsize=s.L).query_pairs(rc+.005,output_type='ndarray')*3
    i,j=ij.T
    r=s.x[i]-s.x[j];r-=s.L*np.rint(r/s.L)
    sel=np.linalg.norm(r,axis=1)>=rc-.005
    i,j=i[sel],j[sel]
    r=rc*sp.unit(r[sel])
    assert len(i)>1000 and (i!=j).all()
    t,coeff=terms(s,mu,i,j,r)
    _,perm=terms(s,mu*0,i,j,r)
    bare=np.cumprod([1.,3.,5.,7.,9.])/rc**np.arange(3,12,2)
    k=138.93545764438198
    # Thole correction on the induced terms, excluding no intermolecular pair.
    tau=.39*(rc/(s.damp[i]*s.damp[j]))**3
    assert np.ptp(tau)==0
    w=float(tau[0])
    th=np.exp(-w)*np.array([1,1+w,1+w+.6*w*w,1+w+w*w*(18+9*w)/35,0])
    contraction=lambda a,b:k*sum(x*y*z for x,y,z in zip(bare,a,b))
    damping=contraction(th,[x-y for x,y in zip(perm,coeff)])
    for name,p in profiles.items():
        order=0 if name=='single' else int(name[-1])
        rounded=np.array([radial(p,m,1.) for m in range(1,6)])
        # Impose the exact endpoint conditions. Report finite coefficient
        # residuals separately so tiny computed roundoff is not called damping.
        exact=rounded.copy()
        exact[:order]=0.
        raw=contraction(exact,coeff)
        residue=contraction(rounded-exact,coeff)
        eps=1.e-6
        def inside(q):
            q=q/rc
            y=[radial(p,m,q) for m in range(1,6)]
            return k*sum(x*a*b/q**(2*m+3) for m,(x,a,b) in
                     enumerate(zip(bare,y,terms(s,mu,i,j,q*r)[1])))
        limit=2*inside(rc*(1-eps))-inside(rc*(1-2*eps))
        error=norm(limit-(raw+residue))
        assert error<1.e-8,(name,rc,error)
        yield dict(frame=int(frame),rc_nm=rc,profile=name,pairs=len(i),thole_exponent=w,
                  bare=norm(raw),damping=norm(damping),physical=norm(raw+damping),
                  coefficient_residue=norm(residue),extrapolation_error=error)
def generate():
    records=sp.parse()
    profiles={'single':single(),**experiment('controls')}
    with np.load(sp.A/'frames.npz') as f:
        for x,B,fr in zip(f['positions_nm'],f['box_vectors_nm'],f['indices']):
            s=sp.Water(records,x,B[0,0],.9)
            op=sp.Operator(s,profiles['rank5'])
            u,_,_=op.solve()
            del op
            ref=sp.Operator(s,5.75/.9,144,16)
            mu,_,_=ref.solve(u,tol=1.e-11)
            del ref
            for rc in [.55,.60,.90]:
                yield from process(s,mu,rc,profiles,fr)
            del s
def pool(rows):
    for rc in [.55,.60,.90]:
        for fit in ['single','rank4','rank5','charge5']:
            r=[x for x in rows if float(x['rc_nm'])==rc and x['profile']==fit]
            assert len(r)==5
            w=np.array([int(x['pairs']) for x in r])
            yield dict(rc_nm=rc,profile=fit,pairs=int(w.sum()),
                      **{k:np.sqrt(w@np.array([float(x[k])**2 for x in r])/w.sum()) for k in
                       ['bare','damping','physical','coefficient_residue','extrapolation_error']})
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path)
    args=a.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                       str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        sp.initialize(lib)
        rows=list(generate())
    if args.out:
        with args.out.open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        from audit_c5 import read
        saved=read('cutoff_jump')
        assert len(saved)==len(rows)
        for orig,new in zip(saved,rows):
            for k in orig:
                if k=='profile':assert orig[k]==new[k]
                elif k=='coefficient_residue' or k=='extrapolation_error':
                    assert new[k]<1.e-8 and float(orig[k])<1.e-8
                else:np.testing.assert_allclose(float(orig[k]),new[k],atol=0.,rtol=1.e-5)
    for r in pool(rows):print(r)
