"""Reconstruct the ordered rank-pair proxy for AMOEBA from physical inputs.
The stored fitted spectra and two assignment windows are inputs. The nine
alias/omitted powers per window are checked only after computing them."""
from pathlib import Path
import json, math
from itertools import product
import xml.etree.ElementTree as ET
import numpy as np
from scipy.special import spherical_jn

root=Path(__file__).resolve().parent
D=root/'source_data/c5'
A=root/'replay/A21'
M=60
rc=.9

def moments():
    # Process serialized multipoles one at a time.
    v=np.zeros(3);count=0
    for event,part in ET.iterparse(A/'system.xml',events=['end']):
        if 'charge' not in part.attrib or part.find('Quadrupole') is None:continue
        d=np.array(list(part.find('Dipole').attrib.values()),float)
        Q=np.array([float(part.find('Quadrupole').attrib['q%d'%k]) for k in range(9)]).reshape(3,3)
        Q-=np.eye(3)*np.trace(Q)/3
        v+=[float(part.attrib['charge'])**2,d@d/3,2*(Q*Q).sum()/15]
        count+=1
        part.clear()
    assert count==21480
    return v/count

def arrays(path):
    return {p[0]:np.array(p[2:],float) for line in path.read_text().splitlines() if len(p:=line.split())>2}
def defect(w,bins):
    # For each phase the five nonzero offsets live in [-2.5,2.5].
    tables=[w[k].astype(np.float32).astype(float).reshape(-1,5,bins) for k in ('spread','d1','d2','d3')]
    nodes,weight=np.polynomial.legendre.leggauss(24)
    x=nodes/2
    u=(x[None,None,:]+.5+np.arange(bins)[None,:,None])/bins+1.5-np.arange(5)[:,None,None]
    quadrature=np.polynomial.polynomial.polyval(x,tables[0])*(weight*.5/bins)
    p=(np.arange(4096)+.38196601125)/4096
    t=np.arange(-3,5)[:,None]-p
    cell=(t+2.5)*bins
    index=np.floor(cell).astype(int)
    good=(index>=0)&(index<bins*5)
    valid=np.clip(index,0,5*bins-1)
    jets=[]
    for co in tables:
        coeff=co[:,4-valid//bins,valid%bins]
        a=np.zeros_like(t)
        for c in coeff[::-1]:a=a*(cell-index-.5)+c
        jets.append(a*good)
    grid=2*np.pi*np.arange(M//2+1)/M
    power=grid[None,:]**(2*np.arange(4)[:,None])
    defects=np.zeros_like(power)
    for j,k in enumerate(grid):
        phi=np.sum(np.cos(k*u)*quadrature)
        phase=np.exp(1j*k*t)/phi
        for l in range(4):
            defects[l,j]=np.mean(abs((phase*jets[l]).sum(axis=0)-(-1j*k)**l)**2)
    return power,defects
def retained(coeff,q):
    # Emulate the stored single-precision, non-fused Clenshaw recurrence.
    x=(q/18).astype(np.float32)
    t=np.float32(2)*x*x-np.float32(1)
    c=coeff.astype(np.float32)
    hi=np.zeros_like(t);lo=np.zeros_like(t)
    for v in c[:0:-1]:
        hi,lo=(np.float32(2)*t)*hi-lo+v,hi
    return c[0]+t*hi-lo
def terms(w,bins,axes,k2,L,v,spectrum,shells=None):
    pure,defects=defect(w,bins)
    packed=pure+defects
    i,j,k=axes
    B=[]
    for n in range(4):
        err=np.zeros_like(k2)
        for a in range(n+1):
            for b in range(n-a+1):
                c=n-a-b
                factor=math.comb(n,a)*math.comb(n-a,b)
                err+=factor*(defects[a,i]*packed[b,j]*packed[c,k]+pure[a,i]*defects[b,j]*packed[c,k]+pure[a,i]*pure[b,j]*defects[c,k])
        B.append(err/(L/M)**(2*n))
    out=np.zeros((3,3) if shells is None else (3,3,int(max(shells))+1))
    for s,t in product(range(3),repeat=2):
        alias=(B[s]*k2**(t+1)+B[t+1]*k2**s+B[s]*B[t+1])/k2**2
        if shells is None:
            out[s,t]=(alias*spectrum**2).sum()*v[s]*v[t]
        else:
            out[s,t]=np.bincount(shells,weights=alias*v[s]*v[t])
    return out
def outside(L,v):
    step=2*np.pi*rc/L
    m=int(32/step)
    axis=np.arange(-m,m+1)**2
    n=np.bincount((axis[:,None,None]+axis[None,:,None]+axis[None,None,:]).ravel())
    q=step*np.sqrt(np.arange(n.size))
    use=(q>18)&(q<=32)&(n>0)
    z,w=np.polynomial.legendre.leggauss(384)
    r=32+48*(z+1)
    q=np.r_[q[use],r]
    counts=np.r_[n[use],48*w*4*np.pi*r**2/step**3]
    rank=v[:,None]*(q/rc)**(2*np.arange(3)[:,None])
    return q,rank[:,None,:]*rank[None,:,:]*(counts/(q/rc)**2)
def tail(p,L,v):
    q,powers=outside(L,v)
    order=np.arange(0,len(p),2)
    chi=(2*(-1.)**(order//2)*p[order])@spherical_jn(order[:,None],q)
    return powers@chi**2
def rebuild():
    info=json.loads((D/'fit_summary.json').read_text())
    L=np.median(np.loadtxt(A/'calibration_edges_nm.txt'))
    v=moments()
    p=np.array(info['AMOEBA_split']['psi_legendre_integral_0_to_1_normalized'])
    old=arrays(D/'design_baseline.txt')
    new=arrays(next((D/'profiles').glob('A21*')))
    axis=np.arange(-30,30)
    ijk=np.array(np.meshgrid(axis,axis,axis,indexing='ij')).reshape(3,-1)
    k2=(ijk**2).sum(axis=0)*(2*np.pi/L)**2
    mask=(k2>0)&(k2*rc**2<=18**2)
    axes=np.abs(ijk[:,mask]);k2=k2[mask]
    q=np.sqrt(k2)*rc
    kref=np.polynomial.chebyshev.chebval(2*(q/18)**2-1,old['split_cheb'])
    kfit=retained(new['split_cheb'],q)
    rank=v[:,None]*k2**np.arange(3)[:,None]
    denom=(rank*(kref**2/k2))@rank.T
    omitted=tail(p,L,v)
    result=[(name,terms(data,bins,axes,k2,L,v,kfit),omitted,denom) for name,data,bins in [('initial',old,256),('selected',new,16)]]
    return result
def main():
    result=rebuild()
    controls=json.loads((D/'fit_summary.json').read_text())['AMOEBA_window']
    for name,alias,omit,denom in result:
        ref=controls['baseline'] if name=='initial' else controls['selected']['metrics']
        for k,value in [('alias_power_per_ordered_rank_pair',alias),('omitted_power_per_ordered_rank_pair_q128',omit)]:
            print(name,k,'largest relative discrepancy',abs(value/ref[k]-1).max())
            np.testing.assert_allclose(value,ref[k],rtol=1e-6,atol=0)
        i,j=np.indices((3,3))
        ratios=[np.sqrt((alias+omit)[m].sum()/denom[m].sum()) for m in (i>=0,(i==2)|(j==2),(i==2)&(j==2))]
        print(name,'all, quadrupole-containing and QQ',*ratios)
        np.testing.assert_allclose(ratios,[ref[k+'_RMS_q128'] for k in ('combined','quadrupole_combined','QQ_combined')],rtol=1e-6)
if __name__=='__main__':main()
