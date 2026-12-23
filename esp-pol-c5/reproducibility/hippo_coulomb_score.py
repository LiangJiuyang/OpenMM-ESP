"""Score the two saved HIPPO Coulomb designs in Supplementary Note S5.

Only the fixed-window scalar equations are solved. This script implements
the archived independent evaluation, with exact shells and a radial tail.
It needs neither the optimizer nor a molecular dynamics installation.
"""
import hashlib
import json
from math import comb, factorial, pi
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial, legendre as lg, chebyshev as ch
from scipy.special import spherical_jn
from dispersion_design import pswf_basis, _affine

DATA = Path(__file__).resolve().parent/'source_data'/'c5'
N = 90
R = 0.70
Q = 32.


# Original shape-16 convolution in hippo_c5_joint/optimize.py.
def polynomial_window(shape):
    """Convolve centered B4 with an even, normalized C1 density.

    The density and its first derivative vanish at both endpoints. This
    gives a C5 convolution, and the B4 integer-shift sum preserves mass.
    """
    u = Polynomial((0., 1.))
    density = (1-4*u**2)**2*(1+4*shape*u**2)
    integral = density.integ()
    density /= integral(.5)-integral(-.5)
    moments = [(density*u**j).integ() for j in range(4)]
    rows = []
    for cell in range(-2,3):
        poly = Polynomial([0.])
        for j in range(5):
            shift = cell+2-j
            if shift < 0:
                continue
            coordinate = u+shift
            upper = .5 if shift else u
            convolution = sum((-1)**d*comb(3,d)*coordinate**(3-d)*(p(upper)-p(-.5))
                              for d,p in enumerate(moments))
            poly += (-1)**j*comb(4,j)*convolution/6
        rows.append(np.pad(poly.coef,(0,(11 if shape else 9)-len(poly.coef))))
    result = np.stack(rows)
    # Enforce evenness to prevent signed, rounding-only lane coefficients.
    return .5*(result+result[::-1]*(-1)**np.arange(result.shape[1]))


def inputs():
    info = json.loads((DATA/'hippo_coulomb_inputs.json').read_text())
    meta = info['source_hashes']
    cov, ref = info['covariance'], info['reference']
    assert meta['hippo_paper_aligned_c3/inputs/H-21k/covariance.json'] == ref['calibration_covariances_sha256']
    assert cov['source_covariance'] == cov['target_force_covariance']
    assert cov['case'] == 'H-21k' and not cov['heldout_read']
    for key in ['optimize.py', 'refit_window.py', 'profiles.py']:
        src = DATA/'implementation'/'hippo_c5_joint'/(key+'.txt')
        assert hashlib.sha256(src.read_bytes()).hexdigest() == meta['hippo_c5_joint/'+key]
    profile = DATA/'profiles'/'H21-C5-N90-C12.024-Q32-W14.profile'
    assert hashlib.sha256(profile.read_bytes()).hexdigest() == meta['hippo_c5_joint/window_refit/'+profile.name]
    items = {}
    for line in profile.read_text().splitlines():
        key, *values = line.split()
        if key in ('spread','d1','d2','d3','split_cheb','inv_moduli90'):
            assert int(values[0]) == len(values)-1
            items[key] = np.array(values[1:], float)
    return (cov['box_nm'], np.array(cov['source_covariance']),
            np.array(ref['psi_legendre_integral_0_to_1_normalized']), items)


def defect(window, profile=None):
    """Return derivative defect powers for 2,048 phases, using FP32 tables."""
    tables = [np.asarray(window, np.float32)]
    for _ in range(3):
        prev = tables[-1]
        tables.append(prev[:,1:]*np.arange(1, prev.shape[1], dtype=np.float32))
    if profile is not None:
        for arr, key in zip(tables,['spread', 'd1', 'd2', 'd3']):
            # Storage groups the five lanes by polynomial power in reverse order.
            np.testing.assert_array_equal(arr[::-1].T.ravel(), profile[key])
    k = 2*pi*np.arange(N//2+1)/N
    u, w = lg.leggauss(24)
    points = np.arange(-2,3)[:,None]+u/2
    real = np.stack([Polynomial(r)(u/2) for r in tables[0]])
    phi = np.cos(k[:,None]*points.ravel())@(real*w/2).ravel()
    if profile is not None:
        inverse = np.r_[phi,phi[-2:0:-1]]**-2
        np.testing.assert_array_equal(inverse.astype(np.float32),profile['inv_moduli90'])
    t = (np.arange(2048)+0.381966)/2048-.5
    offsets = np.arange(-2,3)[:,None]-t
    exp = np.exp(1j*k[:,None,None]*offsets)
    power = []
    for j, table in enumerate(tables):
        samples = np.stack([Polynomial(r)(-t) for r in table])
        value = np.sum(exp*samples,axis=1)/phi[:,None]
        power.append(np.mean(abs(value-(-1j*k[:,None])**j)**2,axis=1))
    return np.array(power), k[None,:]**(2*np.arange(4)[:,None]), phi.min()


def mode_groups(box):
    """One representative per signed coordinate permutation including all q <= 32."""
    step = 2*pi*R/box
    i,j,k = np.indices((1+int(Q/step),)*3)
    n2 = i*i+j*j+k*k
    keep = (0<n2)&(step**2*n2<=Q**2)&(i<=j)&(j<=k)
    i,j,k,n2 = i[keep],j[keep],k[keep],n2[keep]
    assert max(k)<N//2
    m = np.where(i==k,1,np.where((i==j)|(j==k),3,6))*2**np.count_nonzero([i,j,k],axis=0)
    bins, inverse = np.unique(n2, return_inverse=True)
    count = np.bincount(inverse, weights=m)
    # Omitted q > 32 is a continuum integral to 128.
    x,w = lg.leggauss(192)
    tail = 32+48*(x+1)
    q = np.r_[step*np.sqrt(bins),tail]
    counts = np.r_[count,48*w*4*pi*tail**2/step**3]
    return (i,j,k,m,n2,inverse), q, counts


def aliases(box, c, modes, defect_power, ideal):
    """Accumulate the excess separable derivative power without subtraction."""
    x,y,z,m,n2,inv = modes
    k2 = n2*(2*pi/box)**2
    moment = np.polynomial.polynomial.polyval(k2,c)
    a, d = ideal+defect_power, defect_power
    excess = np.zeros((4,len(k2)))
    for n in range(4):
        for i in range(n+1):
            for j in range(n-i+1):
                k = n-i-j
                scale = comb(n,i)*comb(n-i,j)*(N/box)**(2*n)
                excess[n] += scale*(d[i,x]*a[j,y]*a[k,z] + ideal[i,x]*d[j,y]*a[k,z]
                                    + ideal[i,x]*ideal[j,y]*d[k,z])
    source, target = c@excess[:3], c@excess[1:]
    force = (source*k2*moment+(moment+source)*target)/k2**2
    field = (source*k2+(moment+source)*excess[1])/k2**2
    return np.stack([np.bincount(inv, weights=m*v) for v in [force,field]])


def score():
    box, cov, ref, profile = inputs()
    modes, q, counts = mode_groups(box)
    k2 = (q/R)**2
    a = np.polynomial.polynomial.polyval(k2,cov)
    exact = np.array([a*a,a])*(counts/k2)
    ell = np.arange(0, len(ref), 2)
    bessel = 2*(-1.)**(ell[:,None]//2)*spherical_jn(ell[:,None],q)
    norm = exact[:,q<=18]@(ref[::2]@bessel[:,q<=18])**2
    modes12 = pswf_basis(12.024,count=12)
    wave = modes12[:,::2]@bessel
    constraints = np.vstack([modes12[:,0]]+
                            [lg.legval(1., lg.legder(modes12.T,j)) for j in range(5)])
    base, null, scaled, rhs = _affine(constraints, np.r_[1.,np.zeros(5)])
    deployed = profile['spread'].reshape(-1,5).T[::-1]
    initial = np.pad(polynomial_window(16.), ((0,0),(0,4)))
    assert initial.shape == deployed.shape == (5,15)
    for label, win in [('initial', initial),('stored', deployed)]:
        d, ideal, response = defect(win, profile if label=='stored' else None)
        weights = exact.copy()
        weights[:,q<=Q] = aliases(box, cov, modes, d, ideal)
        weights /= norm[:,None]
        blend = weights.mean(axis=0) if label=='initial' else weights[0]
        transform = np.sqrt(blend)[:,None]*wave.T
        co = base + null@np.linalg.lstsq(transform@null, -transform@base, rcond=None)[0]
        co += np.linalg.lstsq(scaled,rhs-scaled@co,rcond=None)[0]
        assert np.max(abs(scaled@co-rhs)) < 1.e-12
        p = co@modes12
        square = (p[::2]@bessel)**2
        force,field = np.sqrt(weights@square)
        tail = np.sqrt(weights[0,q>Q]@square[q>Q])
        if label=='stored':
            # The runtime Chebyshev expansion approximates this continuous spectrum.
            u = np.linspace(0,1,4097)
            fit = ch.chebval(2*u*u-1, profile['split_cheb'])
            theory = (2*p[::2]*(-1.)**(ell//2))@spherical_jn(ell[:,None],u*Q)
            assert np.max(abs(fit-theory))/2 < 1e-11
        yield dict(window=label, scalar_weights='mean' if label=='initial' else 'force',
                   box_nm=box, represented_modes=int(counts[q<=Q].sum()),
                   norm_force=norm[0], norm_field=norm[1], force_proxy=force,
                   field_proxy=field, force_omission_proxy=tail, deconvolution_min_response=response)


def check():
    results = list(score())
    initial, deployed = results
    archived = json.loads((DATA/'fit_summary.json').read_text())['HIPPO_Coulomb']['candidates']
    record, = [r for r in archived if (r['mesh'],r['window_degree'],r['qcut'])==(90,14,32)]
    np.testing.assert_allclose(initial['force_proxy'], record['baseline_force_proxy'], rtol=1e-8,atol=0)
    for name in ['force_proxy','field_proxy','force_omission_proxy','deconvolution_min_response']:
        np.testing.assert_allclose(deployed[name],record[name],rtol=1e-8,atol=0)
    return results


if __name__ == '__main__':
    for row in check():
        print(row)
