"""Independent static comparison of scalar fits on the five saved A-21k configurations.
Double precision throughout. No trajectory, timing claims or GPU calls.
Requires a C++17 compiler, NumPy and SciPy. The C++ file has no external dependencies.
"""
from pathlib import Path
from ctypes import CDLL,c_void_p,c_double,c_int
import xml.etree.ElementTree as ET
import math,tempfile,subprocess,os
import numpy as np
from numpy.polynomial import legendre as lg
from scipy.spatial import cKDTree
from scipy.interpolate import BSpline
from scipy.special import gammainc
from scipy.fft import rfftn,irfftn
from rank_powers import A,D,arrays,rc
from endpoint_test import experiment,transform
from audit_c5 import moduli,sub
def initialize(lib):
    global cpu
    cpu=CDLL(str(Path(lib).resolve()))
    for name,types in [('energy','ipddppppppip'),('polar','ipppp'),('pairs','ipddppppppippppp'),('transfer','iiippppppppp')]:
        method=getattr(cpu,name)
        method.argtypes=[{'i':c_int,'d':c_double,'p':c_void_p}[k] for k in types]
        method.restype=c_double if name=='energy' else None
def ptr(*a):
    for v in a:
        if v is None:yield None
        else:
            assert v.flags['C_CONTIGUOUS'] and v.dtype in (np.float64,np.int32)
            yield v.ctypes.data
def parse():
    # Verify the water-specific symmetry assumptions, including covalent topology.
    records=[]
    for _,s in ET.iterparse(A/'system.xml',events=['end']):
        if 'charge' not in s.attrib or s.find('Quadrupole') is None:continue
        i=len(records)
        def ids(k):return {int(x.attrib['v']) for x in s.find(k)}
        others={i//3*3+j for j in range(3)}
        assert ids('PolarizationCovalent11')==others
        assert ids('Covalent12')|ids('Covalent13')==others-{i}
        assert not ids('Covalent14') and not ids('Covalent15')
        assert int(s.attrib['axisType'])==int(i%3==0)
        assert float(s.attrib['thole'])==.39
        ids2=[int(s.attrib[k]) for k in ('multipoleAtomZ','multipoleAtomX')]
        assert set(ids2)==others-{i}
        records.append(ids2+[float(s.attrib[k]) for k in ('charge','damp','polarity')]+
                       [float(s.find('Dipole').attrib['d%d'%k]) for k in range(3)]+
                       [float(s.find('Quadrupole').attrib['q%d'%k]) for k in range(9)])
        s.clear()
    assert len(records)==21480
    return np.asarray(records)
def unit(v):return v/np.linalg.norm(v,axis=1,keepdims=True)
def dot(x,y):return np.einsum('ij,ij->i',x,y)[:,None]
def proj(v,b):
    u=unit(v)
    return (b-dot(u,b)*u)/np.linalg.norm(v,axis=1,keepdims=True)
class Water:
    def __init__(self,records,x,L,rc=rc):
        self.x=x
        self.L=L
        self.rc=rc
        self.n=len(x)
        self.q,self.damp,alpha=records[:,2:5].T.copy()
        self.sqrt=np.sqrt(alpha)[:,None]
        self.loc=records[:,5:8]
        self.quad=records[:,8:].reshape(-1,3,3)
        assert np.max(abs(np.trace(self.quad,axis1=1,axis2=2)))<1e-14
        self.zid,self.xid=records[:,:2].T.astype(int)
        self.bis=(np.arange(self.n)%3==0)[:,None]
        def bond(i):
            a=x[i]-x
            return a-L*np.rint(a/L)
        self.zbond=bond(self.zid)
        self.xbond=bond(self.xid)
        self.e=unit(self.xbond)
        self.z0=unit(self.zbond)+self.bis*self.e
        self.z=unit(self.z0)
        self.x0=self.e-dot(self.e,self.z)*self.z
        self.ex=unit(self.x0)
        R=np.stack([self.ex,np.cross(self.z,self.ex),self.z],axis=2)
        self.R=R
        self.d=(R@self.loc[:,:,None]).reshape(-1,3).copy()
        self.Q=np.ascontiguousarray(R@self.quad@R.transpose(0,2,1))
        self.ij=cKDTree(x%L,boxsize=L).query_pairs(rc,output_type='ndarray').astype(np.int32)
    def orient(self,E,H):
        # Backpropagate the Cartesian force through the two-bond local frame.
        B=E[:,:,None]*self.loc[:,None,:]-2*(H@self.R@self.quad)
        a,b,c=B.transpose(2,0,1)
        ex=proj(self.x0,a+np.cross(b,self.z))
        ez=c+np.cross(self.ex,b)-dot(self.e,self.z)*ex-dot(ex,self.z)*self.e
        h=proj(self.z0,ez)
        gx=proj(self.xbond,ex-dot(ex,self.z)*self.z+self.bis*h)
        gz=proj(self.zbond,h)
        f=-gx-gz
        np.add.at(f,self.zid,gz)
        np.add.at(f,self.xid,gx)
        return f
def radial(p,K=4096,rc=rc):
    # Radii from -1/K through (K+1)/K, four-point interpolation at each pair.
    x=np.arange(-1,K+2)/K
    values=[]
    if np.isscalar(p):
        r=abs(x*rc)
        for m in range(1,6):
            a=math.prod(range(1,2*m,2))
            y=np.ones_like(x)
            valid=r>0
            y[valid]=a*gammainc(m+.5,(p*r[valid])**2)/r[valid]**(2*m+1)
            y[~valid]=a*p**(2*m+1)/math.gamma(m+1.5)
            values.append(y)
    else:
        a=lg.legdiv(lg.legint(p),[0.,1.])[0]/rc
        for m in range(1,6):
            a=-lg.legdiv(lg.legder(a),[0.,1.])[0]/rc**2
            values.append(lg.legval(x,a))
    return np.array(values).T.copy()
def pme5_weights(phase,N):
    # AMOEBA order-5 cardinal B-spline on the five points ending at floor(t).
    # The half-box shift has already been applied in mesh_weights.
    # The odd mesh here is the fixed 147^3 control from the original code.
    B=BSpline.basis_element(np.arange(6))
    w=np.stack([B(phase[...,None]+np.arange(4,-1,-1),nu=j) for j in range(4)],axis=-1)
    # Reproduce the squared zero-phase modulus and the 50-image correction.
    m=abs(np.fft.fft(B(np.arange(4,-1,-1)),N))**2
    j=N//2
    if N%2==0:
        assert np.array_equal(np.flatnonzero(m<1.e-7),[j])
        m[j]=.9*(m[j-1]+m[j+1])
        k=np.fft.fftfreq(N)[:,None]
    else:
        assert N==147 and np.min(m)>1.e-7
        # Host zeta loop uses i=1,...,N and subtracts N when i>floor(N/2).
        i=np.arange(1,N+1)
        k=((i-1-N*(i>j))/N)[:,None]
    h=np.r_[1:51,-50:0]
    ratios=(k/(k+h))**5
    inverse=((1+np.sum(ratios,axis=1))/(1+np.sum(ratios**2,axis=1)))**2/m
    return w,inverse

def mesh_weights(x,L,N,P,gaussian=False):
    scaled=x*(N/L)
    if gaussian and P==5 and N%2:
        # An integer part of N/2 only relabels a periodic grid. Keep its fraction.
        scaled=scaled+.5
    head=np.floor(scaled).astype(int)
    phase=scaled-head
    if P==5 and gaussian:
        head-=4
        w,inverse=pme5_weights(phase,N)
    elif P==5:
        s=arrays(next((D/'profiles').glob('A21*')))
        b=(phase*16).astype(int)
        z=phase*16-b-.5
        w=np.empty((*phase.shape,5,4))
        for j,key in enumerate(('spread','d1','d2','d3')):
            table=s[key].astype(np.float32).astype(float).reshape(-1,5,16)
            w[...,j]=0
            for coef in table[::-1]:
                w[...,j]*=z[...,None]
                w[...,j]+=coef.T[b]
        inverse=moduli(s,16,N)
    else:
        assert P%2==0
        head-=P//2-1
        delta=scaled[:,:,None]-head[:,:,None]-np.arange(P)
        spline=BSpline.basis_element(np.arange(-P//2,P//2+1))
        w=np.stack([spline(delta,nu=j) for j in range(4)],axis=-1)
        inverse=np.sinc(np.fft.fftfreq(N))**(-2*P)
    indices=((head[:,:,None]+np.arange(P))%N).astype(np.int32)
    assert abs(w[:,:,:,0].sum(axis=2)-1).max()<1e-6
    w*=(N/L)**np.arange(4)
    return indices,w,inverse
class Operator:
    def __init__(self,s,p,N=60,P=5,K=4096):
        self.s=s
        self.N=N
        self.P=P
        rc=s.rc
        self.table=radial(p,K,rc)
        self.self_field=self.table[1,0]
        self.ij=s.ij
        self.tensor=np.empty((len(s.ij),5))
        self.ids,self.w,inv=mesh_weights(s.x,s.L,N,P,np.isscalar(p))
        ks=np.rint(np.fft.fftfreq(N)*N)**2
        k2=(2*np.pi/s.L)**2*(ks[:,None,None]+ks[None,:,None]+ks[None,None,:N//2+1])
        active=k2>0
        self.m=np.zeros_like(k2)
        if np.isscalar(p):
            self.m[active]=4*np.pi*np.exp(-k2[active]/(4*p**2))/k2[active]
        else:
            active&=k2*rc**2<=18**2
            vals,idx=np.unique(k2[active],return_inverse=True)
            self.m[active]=2*np.pi*transform(p,np.sqrt(vals)*rc)[idx]/k2[active]
        self.m*=inv[:,None,None]*inv[None,:,None]*inv[None,None,:N//2+1]*(N/s.L)**3
        self.rhs=self.near()+self.mesh(s.d,True)+self.self_field*s.d
    def near(self,mu=None):
        s=self.s
        E=np.zeros_like(s.d)
        F=None if mu is None else np.zeros_like(s.d)
        H=None if mu is None else np.zeros_like(s.Q)
        cpu.pairs(len(s.ij),s.ij.ctypes.data,s.L,s.rc,*ptr(s.x,s.q,s.d,s.Q,s.damp,self.table),len(self.table)-3,
                  *ptr(self.tensor,E,mu,F,H))
        return E if mu is None else (E,H,F)
    def mesh(self,dip,permanent=False,force=False):
        s=self.s
        args=[s.n,self.N,self.P,*ptr(self.ids,self.w,s.q,dip,s.Q if permanent else None)]
        b=np.zeros((self.N,)*3)
        cpu.transfer(*args,*ptr(b,None,None,None))
        phi=np.ascontiguousarray(irfftn(rfftn(b)*self.m,s=b.shape))
        E=np.empty_like(s.d)
        H=np.empty_like(s.Q) if force else None
        F=np.empty_like(s.d) if force else None
        assert phi.shape==b.shape
        cpu.transfer(*args,*ptr(phi,E,F,H))
        return (E,H,F) if force else E
    def coupled(self,dip):
        z=self.mesh(dip)+self.self_field*dip
        cpu.polar(len(self.ij),*ptr(self.ij,self.tensor,dip,z))
        return z
    def force(self,mu):
        s=self.s
        dip=s.d+mu
        e,h,f=self.mesh(dip,True,True)
        e1,h1,f1=self.near(mu)
        return (f+f1+s.orient(e+e1+self.self_field*dip,h+h1))*138.93545764438198
    def solve(self,initial=None,tol=1.e-10):
        D=self.s.sqrt
        b=D*self.rhs
        def H(v):return v-D*self.coupled(D*v)
        def norm2(x):return float(np.sum(x*x))
        y=np.zeros_like(b) if initial is None else initial/D
        r=b.copy() if initial is None else b-H(y)
        p=r.copy()
        rho=norm2(r)
        for j in range(100):
            Hp=H(p)
            length=np.sum(p*Hp)
            assert length>0
            t=rho/length
            y+=t*p
            r-=t*Hp
            next_r=norm2(r)
            if next_r<=tol**2*norm2(b):break
            p=r+(next_r/rho)*p
            rho=next_r
        residual=np.sqrt(norm2(b-H(y))/norm2(b))
        assert residual<tol*1.01
        return D*y,residual,j+1

def energy_fixed(s,p,mu,N=60,P=5,K=4096):
    # Independent energy contraction. Only geometry-dependent terms contribute.
    rc=s.rc
    op=Operator(s,p,N,P,K)
    z=np.arange(-1,K+2)/K
    if np.isscalar(p):
        from scipy.special import erf
        r=z*rc
        g=np.full_like(r,2*p/np.sqrt(np.pi))
        np.divide(erf(p*r),r,where=r!=0,out=g)
    else:g=lg.legval(z,lg.legdiv(lg.legint(p),[0.,1.])[0])/rc
    table=np.column_stack([g,op.table[:,:4]])
    short=cpu.energy(len(s.ij),s.ij.ctypes.data,s.L,s.rc,*ptr(s.x,s.q,s.d,s.Q,s.damp,table),K,mu.ctypes.data)
    dip=s.d+mu
    b=np.zeros((N,)*3)
    cpu.transfer(s.n,N,P,*ptr(op.ids,op.w,s.q,dip,s.Q,b,None,None,None))
    self_cross=-op.self_field*np.sum(mu*s.d)
    return (short+self_cross+.5*np.sum(b*irfftn(rfftn(b)*op.m,s=b.shape)))*138.93545764438198

def directional(records,x,L,p,mu,F,N=60,rc=rc):
    d=F/np.max(np.abs(F))
    w=-np.sum(F*d)
    vals=[]
    for h in [2.e-5,1.e-5]:
        energies=[energy_fixed(Water(records,x+sign*h*d,L,rc),p,mu,N) for sign in (-1,1)]
        vals.append(abs((energies[1]-energies[0])/(2*h*w)-1))
    return vals

def norm(x):return np.sqrt(np.sum(x*x))
def rr(x,y):return norm(x-y)/norm(y)
def dotcos(x,y):return np.sum(x*y)/(norm(x)*norm(y))

def experiments():
    # Water-specific double-precision calculation only. Kept separate from production timing.
    designs=experiment('controls')
    records=parse()
    with np.load(A/'frames.npz',allow_pickle=False) as f:
        coords=f['positions_nm']; boxes=f['box_vectors_nm']; frames=f['indices']
    srmu=sub('A-21k','ESP','induced_dipoles',key='reference_rms')
    srforce=sub('A-21k','ESP','affected_force',key='reference_rms')
    for i,(x,B,frame) in enumerate(zip(coords,boxes,frames)):
        np.testing.assert_allclose(B,np.eye(3)*B[0,0])
        s=Water(records,x,B[0,0])
        warm=Operator(s,designs['rank5'])
        u,_,_=warm.solve()
        del warm
        alt=Operator(s,5.4/rc,120,14)
        v,_,_=alt.solve(u)
        f=alt.force(v)
        del alt
        ref=Operator(s,5.75/rc,144,16)
        y,r,n=ref.solve(v,tol=1e-11)
        force=ref.force(y)
        dy,df=rr(v,y),rr(f,force)
        assert dy<5e-8 and df<5e-8
        assert abs(norm(y)/np.sqrt(s.n)/srmu[i]-1)<1e-6
        assert abs(norm(force)/np.sqrt(s.n)/srforce[i]-1)<1e-6
        cases=[(name,p,60,rc) for name,p in designs.items()]
        cases.extend(('cutoff',designs['rank5'],n,r/10) for r,n in [(6,90),(12,30),(7,70),(8,56),(6,96)])
        for name,p,grid,radius in cases:
            test=s if radius==rc else Water(records,x,B[0,0],radius)
            op=Operator(test,p,grid)
            u,res,its=op.solve(y)
            fh=op.force(u)
            fixed=op.force(y)
            # Two direction checks on the first configuration of each fit.
            coarse,fine=directional(records,x,s.L,p,u,fh,grid,radius) if i==0 else (None,None)
            if i==0:assert max(coarse,fine)<1e-6
            # F_h(y_h)-F = (F_h(y)-F) + (F_h(y_h)-F_h(y)).
            space=fixed-force
            response=fh-fixed
            net=fh-force
            # In the symmetric coordinates H(y_h-y) = db - dH y_h - residual.
            sqrt=s.sqrt
            db=sqrt*(op.rhs-ref.rhs)
            th=sqrt*op.coupled(u)
            t=sqrt*ref.coupled(u)
            rhs=sqrt*op.rhs
            residual=rhs+th-u/sqrt
            q=(u-y)/sqrt
            joint=db+th-t-residual
            lhs=q-sqrt*ref.coupled(u-y)
            assert norm(lhs-joint)<1.2e-11*norm(rhs)
            dot=np.sum(response*space)/norm(force)**2
            np.testing.assert_allclose(norm(net)**2,norm(response)**2+norm(space)**2+2*dot*norm(force)**2,rtol=1.e-11)
            yield dict(frame=int(frame),design=name,grid=grid,rc_nm=radius,mu_RRMS=rr(u,y),force_RRMS=rr(fh,force),
                       fixed_mu_force=rr(fixed,force),response_force=norm(response)/norm(force),
                       cosine=dotcos(response,space),relative_reduction=1-norm(net)/norm(space),
                       scaled_field=norm(db)/norm(rhs),scaled_coupling=norm(th-t)/norm(rhs),
                       field_cosine=dotcos(db,th-t),change_scaled=norm(q)/norm(y/sqrt),
                       rhs_change=norm(joint)/norm(rhs),observed_gain=norm(q)/norm(joint),
                       direct_residual=res,iterations=its,reference_residual=r,
                       reference_mu=norm(y)/np.sqrt(s.n),reference_force=norm(force)/np.sqrt(s.n),
                       ref_mu_change=dy,ref_force_change=df,
                       archive_mu_norm=srmu[i],archive_force_norm=srforce[i],
                       work_error_2e_minus5_nm=coarse,work_error_1e_minus5_nm=fine)
            del op,test
        del ref

def run():
    import argparse,csv
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path)
    a.add_argument('--check',action='store_true')
    args=a.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        initialize(lib)
        data=[]
        for record in experiments():
            data.append(record)
            print(record['frame'],record['design'],record['grid'],*['%.7g'%record[k] for k in ('mu_RRMS','force_RRMS','cosine','relative_reduction','observed_gain')],flush=True)
        if args.out:
            with args.out.open('w',newline='') as f:
                w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
        if args.check:
            with (D/'static_particles.csv').open() as f:expected=list(csv.DictReader(f))
            assert len(data)==len(expected)==40
            for new,old in zip(data,expected):
                assert new['design']==old['design'] and new['frame']==int(old['frame'])
                assert int(old['grid'])==new['grid'] and float(old['rc_nm'])==new['rc_nm']
                for k in ('mu_RRMS','force_RRMS','fixed_mu_force','response_force','cosine','relative_reduction',
                          'scaled_field','scaled_coupling','rhs_change','observed_gain','reference_mu','reference_force'):
                    np.testing.assert_allclose(new[k],float(old[k]),rtol=5.e-5,atol=1.e-11)
            print('Verified 40 records.')
if __name__=='__main__':run()
