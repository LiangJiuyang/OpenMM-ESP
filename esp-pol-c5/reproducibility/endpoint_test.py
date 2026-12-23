"""Compare endpoint constraints at fixed fitting weights, basis and assignment.
All operations are spectral diagnostics on the archived A-21k inputs."""
from rank_powers import A,D,rc,M,moments,outside,arrays,terms
import json,functools
import numpy as np
from scipy.special import spherical_jn
from scipy.linalg import eigh_tridiagonal
from numpy.polynomial import legendre as lg,chebyshev as ch

def even_basis(c,count,dim):
    k=2*np.arange(dim,dtype=float)
    diag=k*(k+1)+c**2*(2*k*(k+1)-1)/((2*k+3)*(2*k-1))
    off=c**2*(k[:-1]+1)*(k[:-1]+2)/((2*k[:-1]+3)*np.sqrt((2*k[:-1]+1)*(2*k[:-1]+5)))
    _,eig=eigh_tridiagonal(diag,off)
    result=np.zeros((count,2*dim))
    result[:,::2]=eig[:,:count].T*np.sqrt(k+.5)
    return result

def transform(p,q):
    order=np.arange(0,p.shape[-1],2)
    return (p[...,::2]*(2*(-1.)**(order//2)))@spherical_jn(order[:,None],q)

def solve(B,n,T):
    C=np.vstack([B[:,0]]+[lg.legval(1.,lg.legder(B.T,d)) for d in range(n)])
    d=np.r_[1.,np.zeros(n)]
    s=np.linalg.norm(C,axis=1)
    C,d=C/s[:,None],d/s
    u,w,v=np.linalg.svd(C,full_matrices=True)
    x=v[:n+1].T@((u.T@d)/w)
    Z=v[n+1:].T
    x+=Z@np.linalg.lstsq(T@Z,-T@x,rcond=None)[0]
    assert np.linalg.norm(C@x-d)<1e-12
    return x@B

@functools.lru_cache(maxsize=3)
def experiment(weights=False):
    L=np.median(np.loadtxt(A/'calibration_edges_nm.txt'))
    v=moments()
    ref=arrays(D/'design_baseline.txt')
    grid=np.arange(-30,30)
    idx=np.array(np.meshgrid(grid,grid,grid,indexing='ij')).reshape(3,-1)
    radius=(idx**2).sum(axis=0)
    step=2*np.pi*rc/L
    use=(radius>0)&(radius*step**2<=18**2)
    sh=radius[use]
    multiplicity=np.bincount(sh)
    k2=sh*(2*np.pi/L)**2
    powers=terms(ref,256,np.abs(idx[:,use]),k2,L,v,None,shells=sh)
    shell=np.flatnonzero(multiplicity)
    power=powers[:,:,shell]
    q=np.sqrt(shell)*step
    rank=v[:,None]*(q/rc)**(2*np.arange(3)[:,None])
    base=ch.chebval(2*(q/18)**2-1,ref['split_cheb'])
    den=(rank*(multiplicity[shell]*base**2/(q/rc)**2))@rank.T
    qo,om=outside(L,v)
    i,j=np.indices((3,3))
    groups=(i>=0,(i==2)|(j==2),(i==2)&(j==2))
    W=sum(w*mask/den[mask].sum() for w,mask in zip([.899,.100,.001],groups))
    weight=np.sum(W[:,:,None]*np.concatenate((power,32*om),axis=2),axis=(0,1))
    B=even_basis(14.471,12,48)
    T=transform(B,np.r_[q,qo]).T*np.sqrt(weight[:,None])
    frozen=np.asarray(json.loads((D/'fit_summary.json').read_text())['AMOEBA_split']['psi_legendre_integral_0_to_1_normalized'])
    if weights=='orders':
        selected=arrays(next((D/'profiles').glob('A21*')))
        power2=terms(selected,16,np.abs(idx[:,use]),k2,L,v,None,shells=sh)[:,:,shell]
        result=[]
        for n in (3,4,5):
            p=solve(B,n,T)
            for name,power0 in [('initial',power),('selected',power2)]:
                sa=(power0@transform(p,q)**2).sum()
                so=(om@transform(p,qo)**2).sum()
                result.append(dict(order=n,window=name,aliases=sa,omitted=so,
                                   alias_fraction=sa/(sa+so),P_all=np.sqrt((sa+so)/den.sum())))
        return result
    if weights:
        # Counterfactual C5 fit with the same initial window and only the charge pair.
        C=(np.concatenate((power,32*om),axis=2)[0,0]/den[0,0])
        Tc=transform(B,np.r_[q,qo]).T*np.sqrt(C[:,None])
        selected=arrays(next((D/'profiles').glob('A21*')))
        power2=terms(selected,16,np.abs(idx[:,use]),k2,L,v,None,shells=sh)[:,:,shell]
        if weights=='controls':
            return {'rank4':solve(B,4,T),'rank5':solve(B,5,T),'charge5':solve(B,5,Tc)}
        out=[]
        for key,fit in (('rank',T),('charge',Tc)):
            p=solve(B,5,fit)
            for window,alias in (('initial',power),('selected',power2)):
                A0=alias@transform(p,q)**2
                O0=om@transform(p,qo)**2
                a,b,d=[np.sqrt((A0[g]+O0[g]).sum()/den[g].sum()) for g in groups]
                out.append(dict(fit=key,window=window,P_all=a,P_with_Q=b,P_QQ=d,
                                objective_rank=(W*(A0+32*O0)).sum(),
                                objective_charge=(A0+32*O0)[0,0]/den[0,0]))
        return out
    result={}
    for n in [3,4,5]:
        p=solve(B,n,T)
        err=(power@transform(p,q)**2)+(om@transform(p,qo)**2)
        proxies=[np.sqrt(err[g].sum()/den[g].sum()) for g in groups]
        jets=np.array([lg.legval(1.,lg.legder(p,j)) for j in range(3,6)])
        if n==5:
            np.testing.assert_allclose(p,frozen,rtol=0,atol=2e-11)
        result[n]=(p,proxies,jets)
    return result
def intervals(p,start,stop,order=24):
    # Use short panels so the cosine transform is resolved over all bands.
    x,w=lg.leggauss(order)
    t=np.arange(start,stop,4.0)[:,None]+2*(1+x)
    chi=transform(p,t.ravel()).reshape(t.shape)
    return (t**8*chi**2*2*w).sum()
def radial(p,m,x):
    """Direct / bare radial coefficient from psi, evaluated on the inside."""
    a=lg.legint(p)
    for j in range(m):
        a=lg.legsub((2*j+1)*a,lg.legmulx(lg.legder(a)))
    return 1-lg.legval(x,a)/np.prod(np.arange(1,2*m+1,2))

@functools.lru_cache(maxsize=1)
def bands():
    edges=2.**np.arange(5,11)
    return edges,np.array([[intervals(v[0],q,q*2) for q in edges] for v in experiment().values()])

def curves():
    x=np.linspace(.94,1,301)
    return x,np.array([radial(v[0],5,x) for v in experiment().values()])

def summary():
    _,B=bands()
    for index,(n,(p,proxy,jets)) in enumerate(experiment().items()):
        yield dict(order=n,all_pairs=proxy[0],with_quadrupole=proxy[1],QQ=proxy[2],
                left_m4=radial(p,4,1.),left_m5=radial(p,5,1.),
                Q1024_over_Q512=B[index,-1]/B[index,-2],integrand_derivative_n=jets[n-3])

if __name__=='__main__':
    designs=experiment('orders')
    np.testing.assert_allclose([r['P_all']*1e5 for r in designs],[8.814,6.904,9.083,7.185,9.469,7.584],atol=.00051,rtol=0)
    assert round(designs[-1]['alias_fraction']*100,2)==98.83
    sensitivity=experiment(True)
    np.testing.assert_allclose([r['P_all']*1e5 for r in sensitivity],[9.469,7.584,9.610,7.231],atol=.00051,rtol=0)
    assert all(sensitivity[i]['objective_rank']<sensitivity[i+2]['objective_rank'] for i in (0,1))
    rows=list(summary())
    np.testing.assert_allclose([r['Q1024_over_Q512'] for r in rows],[2.019,.501,.125],atol=.00051,rtol=0)
    np.testing.assert_allclose([r['all_pairs']*1e5 for r in rows],[8.814,9.083,9.469],atol=.00051,rtol=0)
    np.testing.assert_allclose([r['left_m5'] for r in rows],[.03328,.06560,0],rtol=0,atol=5e-6)
    edges,B=bands()
    for i,(n,(psi,proxy,jets)) in enumerate(experiment().items()):
        for N in (16,32):
            alt=np.array([intervals(psi,r,2*r,N) for r in edges[2:]])
            np.testing.assert_allclose(alt,B[i,2:],rtol=1e-5,atol=0)
        print('C%d  proxy %.6g  endpoint %.6g  last octave ratio %.6g' %
              (n,proxy[0],rows[i]['left_m5'],rows[i]['Q1024_over_Q512']))
