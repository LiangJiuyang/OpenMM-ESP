"""Static dispersion and directional-energy checks using five archived H-21k frames.
All grid-origin tests use the same laboratory positions. No MD or GPU is required.
"""
import hashlib, json
import xml.etree.ElementTree as ET
import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.special import sici
from audit_c5 import DIR,profiles,R
F=DIR/'h21_static'
N,rc=42,.7

def read_frames():
    dtype=np.dtype([('frame','<u4'),('time','<f8'),('box','<f8',(3,3)),
                    *((n,'<f8',(21480,3)) for n in ['positions','force','nonbonded','dipoles'])])
    x=np.fromfile(F/'esp.bin',dtype=dtype,count=5,offset=24)
    with np.load(F/'R2.npz',allow_pickle=False) as r:
        assert np.array_equal(x['frame'],r['source_indices'])
        ref=r['total_force'].copy()
    return x,ref

def direction():
    x,ref=read_frames()
    path=F/'directional.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='d17317a2fcf361ac5fc625f8cf43188611d9059df34b7b65bb7d4d0cd4f39f06'
    archive=json.loads(path.read_text())
    prior=R['hippo']['H-21k']['package']['directional']['frames']
    h=archive['step_nm']
    assert h==.0007 and archive['offsets']==[-4,-2,-1,1,2,4] and len(archive['frames'])==len(prior)==5
    for i,(row,old) in enumerate(zip(archive['frames'],prior)):
        assert row['frame']==old['frame']==x[i]['frame']
        w=row['work_gradient_kJ_mol_nm']
        E=dict(zip(archive['offsets'],row['potential_kJ_mol']))
        d=ref[i]/np.max(np.abs(ref[i]))
        check=-(x[i]['force']*d).sum()
        out=dict(frame=row['frame'],step_nm=h,work=w,projection_separate_static=check,
                 relative_difference_projection=abs(check/w-1))
        assert out['relative_difference_projection']<3e-9
        out.update({'E_'+str(j):E[j] for j in E})
        for j,name in enumerate(['fine','coarse']):
            u=2**j
            v=(8*(E[u]-E[-u])-(E[2*u]-E[-2*u]))/(12*h*u)
            err=abs(v-w)/abs(w)
            np.testing.assert_allclose(v,old['energy_gradients_kJ_mol_nm'][j],rtol=1e-13,atol=0)
            np.testing.assert_allclose(err,old['relative_error'][j],rtol=1e-10,atol=0)
            out[name]=v
            out[name+'_error']=err
        yield out

def radial(q,profile):
    """Fourier transform of the dimensionless H6 and its inverse-sixth tail."""
    t,w=np.polynomial.legendre.leggauss(96)
    t=(1+t)/2
    H=np.polynomial.chebyshev.chebval(2*t*t-1,profile['h6_cheb'])
    core=np.sinc(q[:,None]*t/np.pi)@(t*t*H*w/2)
    tail=np.sinc(q/np.pi)/4+np.cos(q)/12-(q*np.sin(q)+q*q*np.cos(q))/24
    tail+=q**3*(np.pi/2-sici(q)[0])/24
    return (core+tail)*(4*np.pi/rc**3)

def multipliers(L,profile):
    n=np.rint(np.fft.fftfreq(N)*N).astype(int)**2
    shells=n[:,None,None]+n[None,:,None]+n[None,None,:N//2+1]
    q=2*np.pi*rc/L*np.sqrt(np.arange(1+int(shells.max())))
    assert q.max()<32
    X=q*4096/32
    j=X.astype(int)
    u=X-j
    y=profile['fourier_values']
    a,b,c,d=y[abs(j-1)],y[j],y[j+1],y[j+2]
    table=b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)))
    direct=radial(q,profile)
    j=profile['inv_moduli42']
    scale=j[:,None,None]*j[None,:,None]*j[None,None,:N//2+1]*(N/L)**3
    return table[shells]*scale,direct[shells]*scale

def mesh(x,L,C,shift,profile,multipliers):
    u=N*x/L+shift
    cell=np.floor(u).astype(int)
    z=u-cell-.5
    w,dw=[poly.polyval(z,profile[k].reshape(-1,5)).transpose(2,0,1) for k in ('spread','d1')]
    # w[axis,lane,site]. Deposit and gather the same 125 weights.
    ix=((cell.T[:,None,:]+np.arange(5)[None,:,None])%N).astype(np.int32)
    index=((((ix[0,:,None,None]*N+ix[1,None,:,None])*N)+ix[2,None,None,:])).reshape(125,-1)
    def outer(a,b,c):return (a[:,None,None]*b[None,:,None]*c[None,None,:]).reshape(125,-1)
    density=np.bincount(index.ravel(),weights=(outer(*w)*C).ravel(),minlength=N**3).reshape((N,)*3)
    transform=np.fft.rfftn(density)
    phi=[np.fft.irfftn(transform*m,s=density.shape,axes=(0,1,2)).ravel()[index] for m in multipliers]
    forces=[np.empty_like(x) for _ in phi]
    for i in range(3):
        component=outer(*[dw[j] if j==i else w[j] for j in range(3)])
        for v,f in zip(phi,forces):
            f[:,i]=np.einsum('ij,ij->j',v,component)*C*N/L
    return forces

def diagnostic():
    x,ref=read_frames()
    profile,=[p for name,p,b in profiles() if 'D6' in name]
    C=np.array([float(row.attrib['c6']) for row in ET.parse(F/'system.xml').iter('Particle') if 'c6' in row.attrib])
    assert C.size==21480
    def net(y):return y.reshape(-1,3,3).sum(axis=1)
    norm=np.linalg.norm
    for i,frame in enumerate(x):
        L=frame['box'][0,0]
        np.testing.assert_allclose(frame['box'],np.eye(3)*L)
        multip=multipliers(L,profile)
        refnet=net(ref[i])
        err=net(frame['force']-ref[i])
        a,b=mesh(frame['positions'],L,C,0.,profile,multip)
        c,d=mesh(frame['positions'],L,C,.5,profile,multip)
        diff=net(a-c)/2
        alt=net(b-d)/2
        corr=lambda z:np.corrcoef(err.ravel(),z.ravel())[0,1]
        assert norm(diff-alt)<6.5e-9*norm(diff)
        assert .671<corr(diff)<.682 and .670<norm(diff)/norm(err)<.677
        yield dict(frame=int(frame['frame']),correlation=corr(diff),direct_correlation=corr(alt),
                   direction_difference=norm(diff-alt)/norm(diff),norm_ratio=norm(diff)/norm(err),
                   original=norm(err)/norm(refnet),remaining=norm(err-diff)/norm(refnet))

if __name__=='__main__':
    for v in direction():print('projection',v['frame'],v['relative_difference_projection'],v['fine_error'],v['coarse_error'])
    rows=list(diagnostic())
    assert sum(v['remaining']>1e-4 for v in rows)==3
    for v in rows:print(v['frame'],' '.join(f'{k}={z:.8g}' for k,z in v.items() if k!='frame'))
