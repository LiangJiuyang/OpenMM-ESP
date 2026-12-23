"""Coefficient tests at all stored polynomial joins. No particles or GPU runs."""
import numpy as np
from numpy.polynomial.polynomial import polyval,polyder
from audit_c5 import DIR,profiles

def near_tables():
    for name,n,stored,degree in [('AMOEBA',1024,10,8),('HIPPO C',32,12,11)]:
        file,=[s for s in (DIR/'implementation').rglob('C5NearTableData.h') if f'intervals={n};' in s.read_text()]
        body=file.read_text().split(']={')[1].split('}')[0]
        coeff=np.fromstring(body.strip().rstrip(','),sep=',').reshape(n,stored)
        yield name,n,coeff[:,:degree+1].T,4
    d6,=[s['hermite_coefficients'] for name,s,b in profiles() if 'D6' in name]
    yield 'HIPPO D',4096,d6.reshape(-1,12).T,0

def check_windows():
    """Maximal discrepancy over all unit-norm one-dimensional mesh vectors."""
    for name,s,b in profiles():
        channel='AMOEBA' if name.startswith('A') else ('HIPPO D' if 'D6' in name else 'HIPPO C')
        max_order=1 if 'D6' in name else 3
        def vec(order,endpoint,offset):
            p=s[['spread','d1','d2','d3'][order]].reshape(-1,5,b)
            y=polyval(.5-offset if endpoint=='left' else -.5+offset,p)
            # Joins 1..b-1 are interior. The last join shifts the entire stencil by one.
            if endpoint=='right':y=np.roll(y,-1,axis=1)
            z=np.vstack([y,np.zeros(b)])
            if endpoint=='right':z[:,-1]=np.roll(z[:,-1],1)
            return z
        norm=lambda x:np.linalg.norm(x,axis=0).max()
        for d in range(max_order):
            dl,dr=[vec(d+1,side,0) for side in ('left','right')]
            mid=.5*(dl+dr)
            a,b0=[vec(d,side,0) for side in ('left','right')]
            for j in [3,5,7,9,11,13,15]:
                u=2.**-j
                fd=(vec(d,'right',u)-vec(d,'left',u))*(b/(2*u))
                yield dict(channel=channel,order=d,joins=b,fraction=u,mesh_step=u/b,
                           jump=norm(a-b0),derivative_jump=norm(dr-dl),largest_lane_jump=np.max(np.abs(dr-dl)),
                           max_derivative=norm(mid),error=norm(fd-mid),relative=norm(fd-mid)/norm(mid))

def check_tables():
    """Central differences in z=(r/rc)^2, crossing every interior table node."""
    for channel,n,p,d in near_tables():
        a=polyder(p,d,scl=n)
        b=polyder(p,d+1,scl=n)
        left=lambda p,x:polyval(1.-x,p[:,:-1])
        right=lambda p,x:polyval(x,p[:,1:])
        norm=lambda x:np.abs(x).max()
        mid=.5*(left(b,0)+right(b,0))
        for j in [3,5,7,9,11,13,15]:
            u=2.**-j
            fd=(right(a,u)-left(a,u))*(n/(2*u))
            yield dict(channel=channel,order=d,joins=n-1,fraction=u,z_step=u/n,
                       jump=norm(right(a,0)-left(a,0)),derivative_jump=norm(right(b,0)-left(b,0)),
                       max_derivative=norm(mid),error=norm(fd-mid),relative=norm(fd-mid)/norm(mid))
if __name__=='__main__':
    assert np.isclose(max(r['largest_lane_jump'] for r in check_windows()),8.9947134e-6,rtol=1e-5,atol=0)
    assert len(list(check_windows()))==49 and len(list(check_tables()))==21
    assert max(r['relative'] for r in check_tables() if r['fraction']==2**-11)<1e-8
    for get in [check_windows,check_tables]:
        rows=list(get())
        for c,d in sorted({(r['channel'],r['order']) for r in rows}):
            x=[r for r in rows if r['channel']==c and r['order']==d]
            print(c,d,'jumps %.3g %.3g peak %.3g'%(x[0]['jump'],x[0]['derivative_jump'],x[0]['max_derivative']),
                  'relative errors', ' '.join('%.3g'%i['relative'] for i in x))
