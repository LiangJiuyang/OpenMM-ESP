"""Generate the mixed assignment and the charge-pair objective on the original basis."""
import numpy as np
from pathlib import Path
from assignment_check import basis,experiment
from numpy.polynomial.polynomial import polyfit,polyval
from numpy.polynomial.legendre import leggauss
import json
out=Path(__file__).resolve().parent
psi=experiment('controls')['charge5']
np.savetxt(out/'charge.leg',psi,fmt='%.17g')
# Expand the analytic third derivative locally, integrate three times
# from the exact center values, derive all three tables from FP32 bases.
order=11
cells=64
x=.5*np.cos(np.pi*(np.arange(24)+.5)/24)
t=(x[:,None]+.5+np.arange(cells))/cells
center=basis((.5+np.arange(cells))/cells,'weighted').transpose(1,0,2)
jet=basis(t,'weighted')[:,:,:,3].transpose(0,2,1)
a=polyfit(x,jet.reshape(len(x),-1),order-4).reshape(order-3,4,cells)
for j in range(2,-1,-1):
    a=np.concatenate((center[None,:,:,j],a/(cells*np.arange(1,len(a)+1)[:,None,None])))
coeff=np.zeros((order,4,cells,4),'f')
coeff[:,:,:,0]=a
for j in range(1,4):
    coeff[:-1,:,:,j]=coeff[1:,:,:,j-1]*np.arange(1,order,dtype='f')[:,None,None]*cells
y=np.linspace(-.5,.5,129)
check=basis((y[:,None]+.5+np.arange(cells))/cells,'weighted').transpose(2,1,3,0)
recovered=polyval(y.astype('f'),coeff)
peak=np.max(abs(recovered-check),axis=(0,1,3))
print('FP32 value, D1, D2, D3 max errors',peak)
assert np.all(peak<[1.5e-7,2.e-7,1.e-6,4.e-6])
d=np.max(abs(np.arange(1,order)[:,None,None,None]*coeff[1:,:,:,:3]*cells-coeff[:-1,:,:,1:]),axis=(0,1,2))
print('coefficient derivative errors',d)
z,w=leggauss(96)
g=w*(1-z**16)**3*(1+4*z**8)
def init(v):
    return '{'+','.join('%.9eF'%x for x in v.ravel())+'}'
s='#pragma once\nnamespace P4Window {\n'
for j in range(4):
    s+='static const float W%d[]='%j+init(coeff[::-1,:,:,j].transpose(1,2,0))+';\n'
s+='inline std::vector<float> inverse(int n){\n'
for n in [60,70,72,81,90,96,108]:
    freq=np.fft.fftfreq(n)
    val=(np.cos(np.pi*freq[:,None]*z)@g)/g.sum()*np.sinc(freq)**3
    assert val.min()>.1
    s+='if(n==%d)return '%n+init((1/val**2).astype('f'))+';\n'
s+='throw std::runtime_error("unregistered P4 mesh");}\n}\n'
(out/'P4Window.h').write_text(s)
