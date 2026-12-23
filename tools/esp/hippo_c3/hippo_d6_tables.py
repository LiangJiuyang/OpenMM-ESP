"""FP64 energy-consistent C3 Hermite and true compact inverse-sixth tables."""
from __future__ import annotations
import hashlib
import math
import numpy as np
from numpy.polynomial import chebyshev as C, polynomial as Q
from scipy.integrate import quad
from .hippo_d6_coefficients import scalar_eval, _quadrature, _exterior_transform


def _array_hash(value):
    return hashlib.sha256(np.asarray(value,dtype="<f8").tobytes()).hexdigest()


def build_hermite(scalar, intervals=4096):
    """Degree7 Hermite in z, constructed without subtracting nearly equal H6.

    Local Taylor coefficients are mapped to the endpoint Hermite problem.
    Higher Taylor terms are tiny, and no value/d1/d2/d3 endpoint subtraction
    is performed at O(1) scale before dividing by interval powers.
    """
    if not isinstance(intervals,int) or intervals < 1:
        raise ValueError("positive integer intervals required")
    z = np.arange(intervals,dtype=np.longdouble)/intervals
    degree = scalar["degree"]
    h = np.asarray(scalar["h6_cheb"],np.longdouble)
    local = np.array([C.chebval(2*z-1,C.chebder(h,d,scl=2.))/
                      (np.longdouble(intervals)**d*math.factorial(d))
                      for d in range(degree+1)],np.longdouble).T
    powers = np.arange(4,8)
    boundary = np.array([[math.prod(range(int(n)-d+1,int(n)+1))
                          for n in powers] for d in range(4)],float)
    allpowers = np.arange(4,degree+1)
    rhs = np.array([[math.prod(range(int(n)-d+1,int(n)+1))
                     for n in allpowers] for d in range(4)],np.longdouble)
    mapping = np.asarray(np.linalg.inv(boundary),np.longdouble)@rhs
    coefficients = np.empty((intervals,8),float)
    coefficients[:,:4] = local[:,:4]
    coefficients[:,4:] = local[:,4:]@mapping.T
    table = dict(intervals=intervals, points=intervals, degree=7,
        coefficients=coefficients.tolist(), storage_dtype="float64",
        coordinate="z=(r/cutoff_nm)^2; local_t=intervals*z-interval",
        layout="interval-major eight ascending local-t coefficients",
        cutoff_nm=scalar["cutoff_nm"], scalar_degree=scalar["degree"],
        construction="local Taylor-to-Hermite map, long-double arithmetic then actual FP64 storage",
        coefficients_sha256=_array_hash(coefficients))
    zcheck = (np.arange(intervals)+.371)/intervals
    errors,peaks=[],[]
    for d in range(4):
        truth=scalar_eval(zcheck,scalar,d)
        peak=float(np.max(abs(truth)))
        peaks.append(peak)
        errors.append(float(np.max(abs(evaluate_hermite(zcheck,table,d)-truth))/peak))
    table["global_comparison"]=dict(relative_errors=errors,derivative_peaks=peaks,
                                   check_points=intervals,passed=max(errors)<=1e-10)
    return table


def evaluate_hermite(z, table, derivative=0):
    """Differentiate the same eight stored coefficients used for energy."""
    if not isinstance(derivative,int) or derivative not in range(4):
        raise ValueError("Hermite derivative must be0..3")
    z=np.asarray(z,float)
    if np.any(~np.isfinite(z)) or np.any(z<0) or np.any(z>1):
        raise ValueError("Hermite z coverage is[0,1]")
    n=table["intervals"]
    position=z*n
    interval=np.minimum(np.floor(position).astype(int),n-1)
    t=position-interval
    co=np.asarray(table["coefficients"],float)
    for _ in range(derivative):
        co=co[:,1:]*np.arange(1,co.shape[1])
    selected=co[interval]
    result=np.zeros_like(z)
    for column in range(selected.shape[-1]-1,-1,-1):
        result=result*t+selected[...,column]
    return result*n**derivative


def join_check(table, derivative_order=3):
    if derivative_order not in range(4):
        raise ValueError("join derivative order must be0..3")
    co=np.asarray(table["coefficients"],float)
    absolute,relative=[],[]
    n=table["intervals"]
    for d in range(derivative_order+1):
        rows=np.array([Q.polyder(row,d) for row in co])
        left=rows[:-1].sum(axis=1)*n**d
        right=rows[1:,0]*n**d
        error=float(np.max(abs(left-right))) if n>1 else 0.
        peak=max(float(np.max(abs(left))),float(np.max(abs(right))),1.) if n>1 else 1.
        absolute.append(error);relative.append(error/peak)
    return dict(join_count=n-1,derivative_order=derivative_order,
        absolute_errors=absolute,relative_errors=relative,
        tolerance=1e-11,passed=bool(max(relative)<=1e-11),
        source="actual stored FP64 interval bank")


def gradient_check(table):
    z=np.linspace(.001,.999,1023)
    eps=1e-5
    numeric=(evaluate_hermite(z-2*eps,table)-8*evaluate_hermite(z-eps,table)
             +8*evaluate_hermite(z+eps,table)-evaluate_hermite(z+2*eps,table))/(12*eps)
    analytic=evaluate_hermite(z,table,1)
    error=float(np.max(abs(numeric-analytic))/np.max(abs(analytic)))
    return dict(relative_error=error,tolerance=1e-8,passed=bool(error<=1e-8),
        finite_difference="fourth-order central difference in z; derivative of same scalar",
        physical_chain_rule="dM6/dr=2r*H6_prime(z)/cutoff_nm^8")


def compact_fourier(q, scalar, cutoff_nm=None, quadrature=256):
    """True 3D radial FT of retained H6 inside and r^-6 outside, in nm^-3."""
    rc=scalar["cutoff_nm"] if cutoff_nm is None else float(cutoff_nm)
    if not math.isfinite(rc) or rc<=0:
        raise ValueError("positive finite cutoff required")
    q=np.asarray(q,float)
    if np.any(~np.isfinite(q)):
        raise ValueError("finite Fourier arguments required")
    x,w=_quadrature(quadrature)
    smooth=scalar_eval(x*x,scalar)
    flat=np.abs(q).ravel()
    result=np.empty(flat.shape)
    for start in range(0,len(flat),1024):
        subset=flat[start:start+1024]
        interior=np.sinc(subset[:,None]*x[None,:]/np.pi)@(w*x*x*smooth)
        result[start:start+1024]=4*np.pi/rc**3*(interior+_exterior_transform(subset))
    return result.reshape(q.shape)


def evaluate_fourier_table(q, table):
    """Mirror the runtime even Catmull-Rom cubic, including the q=0 stencil."""
    q=np.abs(np.asarray(q,float))
    if np.any(~np.isfinite(q)) or np.any(q>table["qmax"]):
        raise ValueError("Fourier table coverage exceeded")
    x=q/table["dq"]
    j=np.floor(x).astype(int)
    f=x-j
    values=np.asarray(table["values"],float)
    p0=values[np.where(j==0,1,j-1)]
    p1,p2,p3=values[j],values[j+1],values[j+2]
    return p1+.5*f*(p2-p0+f*(2*p0-5*p1+4*p2-p3+f*(3*(p1-p2)+p3-p0)))


def build_fourier_table(scalar, nodes=4096, qmax=32., hermite=None):
    if not isinstance(nodes,int) or nodes<4 or not np.isfinite(qmax) or qmax<=0:
        raise ValueError("positive Fourier coverage and at least four nodes required")
    q=np.arange(nodes+4)*qmax/nodes
    values=compact_fourier(q,scalar)
    refined=compact_fourier(q,scalar,quadrature=384)
    table=dict(nodes=nodes,qmax=float(qmax),dq=float(qmax/nodes),values=values.tolist(),
        fourier_zero=float(values[0]),dtype="float64",
        coordinate="q=|k|*cutoff_nm; node_i=i*qmax/nodes",
        padding="indices nodes+1..nodes+3 are actual compact-transform values",
        transform="4*pi/rc^3*(integral0to1 x^2 H6(x^2) sinc(qx) dx + integral1toinf x^-4 sinc(qx) dx)",
        coefficients_sha256=_array_hash(values),
        quadrature_absolute_difference=float(np.max(abs(values-refined))))
    check=(np.arange(nodes)+.371)*qmax/nodes
    truth=compact_fourier(check,scalar,quadrature=384)
    error=float(np.max(abs(evaluate_fourier_table(check,table)-truth))/abs(values[0]))
    table["interpolation_check"]=dict(relative_error=error,tolerance=1e-8,
        normalization="absolute error divided by abs(Fourier zero mode)",
        check_points=nodes,passed=bool(error<=1e-8))
    if hermite is None:
        hermite=build_hermite(scalar)
    x,w=_quadrature(384)
    difference=abs(evaluate_hermite(x*x,hermite)-scalar_eval(x*x,scalar))
    # sinc bound<=1: independent of q, including the entire prepared coverage.
    bound=float(4*np.pi/scalar["cutoff_nm"]**3*np.sum(w*x*x*difference))
    table["hermite_to_global_transform_absolute_bound"]=bound
    table["hermite_to_global_transform_relative_bound"]=bound/abs(values[0])
    table["retained_scalar_convention"]="global H6 transformed; Hermite discrepancy bounded uniformly in q"
    table["self_value"]=scalar["self_value"]
    return table

def compact_fourier_oracle(q,scalar):
    """Independent adaptive radial integral, including oscillatory infinite tail."""
    q=np.abs(np.asarray(q,float))
    answer=np.empty(q.shape)
    rc=scalar["cutoff_nm"]
    for index in np.ndindex(q.shape):
        k=float(q[index])
        interior=quad(lambda x:x*x*float(scalar_eval(x*x,scalar))*
                      np.sinc(k*x/np.pi),0.,1.,epsabs=2e-12,epsrel=2e-13,limit=200)[0]
        exterior=(1/3 if k==0 else quad(lambda x:x**-5,1.,np.inf,
                      weight="sin",wvar=k,epsabs=1e-12,limit=200,limlst=200)[0]/k)
        answer[index]=4*np.pi/rc**3*(interior+exterior)
    return answer


def compact_fourier_derivative(q,scalar,quadrature=384):
    """Derivative with respect to q of the same retained compact scalar FT."""
    q=np.asarray(q,float)
    if np.any(q<0) or np.any(~np.isfinite(q)):
        raise ValueError("nonnegative finite q required")
    x,w=_quadrature(quadrature)
    flat=q.ravel()
    result=np.empty(flat.shape)
    for start in range(0,len(flat),1024):
        k=flat[start:start+1024]
        y=k[:,None]*x[None,:]
        small=abs(y)<.01
        kernel=np.empty_like(y)
        kernel[small]=(-y[small]/3+y[small]**3/30-y[small]**5/840+
                       y[small]**7/45360)*np.broadcast_to(x,y.shape)[small]
        kernel[~small]=(np.cos(y[~small])-np.sinc(y[~small]/np.pi))/np.broadcast_to(k[:,None],y.shape)[~small]
        interior=kernel@(w*x*x*scalar_eval(x*x,scalar))
        tail=np.empty(k.shape)
        smallq=k<.01
        ks=k[smallq]
        # Exact nonanalytic small-q expansion of the inverse-sixth tail.
        tail[smallq]=-ks/3+np.pi*ks**2/16-ks**3/30+ks**5/2520-ks**7/453600
        large=k[~smallq]
        tail[~smallq]=(3*_exterior_transform(large)-np.sinc(large/np.pi))/large
        result[start:start+1024]=4*np.pi/scalar["cutoff_nm"]**3*(interior+tail)
    return result.reshape(q.shape)


def periodic_cell_check(scalar):
    """Independent bare inverse-sixth lattice energy/force and volume check.

    A neutralizing background is never introduced: dispersion Fourier zero
    is retained, scalar self is restored with the attractive positive sign.
    No OpenMM import or production configuration enters this arithmetic.
    """
    box=2.3
    fractions=np.array([[.17,.21,.31],[.62,.55,.43]])
    points=box*fractions
    c6=np.array([1.2,.7])
    direct=[]
    for images in (16,24):
        m=np.arange(-images,images+1)
        lattice=box*np.stack(np.meshgrid(m,m,m,indexing="ij"),axis=-1).reshape(-1,3)
        energy=0.;force=np.zeros((2,3))
        for i in range(2):
            for j in range(2):
                displacement=lattice+points[i]-points[j]
                rsq=np.sum(displacement*displacement,axis=1)
                if i==j:
                    rsq[rsq<1e-20]=np.inf
                energy-=.5*c6[i]*c6[j]*np.sum(rsq**-3)
                force[i]-=6*c6[i]*c6[j]*np.sum(displacement/rsq[:,None]**4,axis=0)
        direct.append(dict(images_each_axis=images,energy=float(energy),forces=force.tolist()))
    reciprocal=[]
    for modes in (24,32):
        m=np.arange(-modes,modes+1)
        lattice=np.stack(np.meshgrid(m,m,m,indexing="ij"),axis=-1).reshape(-1,3)
        shell=(lattice*lattice).sum(axis=1)
        unique,inverse=np.unique(shell,return_inverse=True)
        q=2*np.pi*scalar["cutoff_nm"]/box*np.sqrt(unique)
        transform=compact_fourier(q,scalar,quadrature=384)[inverse]
        k=2*np.pi/box*lattice
        phase=k@points.T
        rho=np.exp(1j*phase)@c6
        density=abs(rho)**2
        self_energy=.5*scalar["self_value"]*np.sum(c6*c6)
        energy=-.5/box**3*np.sum(transform*density)+self_energy
        force=np.array([-c6[i]/box**3*((transform*np.imag(
            np.conj(rho)*np.exp(1j*phase[:,i])))@k) for i in range(2)])
        reciprocal.append(dict(modes_each_axis=modes,energy=float(energy),forces=force.tolist()))
    # This cell has no pairs inside rc; cutoff complement contributes zero.
    minimum_pair=float(np.linalg.norm(points[0]-points[1]))
    if minimum_pair<=scalar["cutoff_nm"]:
        raise RuntimeError("periodic oracle cell unexpectedly entered near complement")
    derivative=compact_fourier_derivative(q,scalar)[inverse]
    volume_analytic=.5/box**4*np.sum((3*transform+q[inverse]*derivative)*density)
    delta=box*1e-5
    energies=[]
    for changed_box in (box-delta,box+delta):
        changed_q=2*np.pi*scalar["cutoff_nm"]/changed_box*np.sqrt(unique)
        changed_transform=compact_fourier(changed_q,scalar,quadrature=384)[inverse]
        energies.append(-.5/changed_box**3*np.sum(changed_transform*density)+self_energy)
    volume_numeric=(energies[1]-energies[0])/(2*delta)
    volume_error=float(abs(volume_numeric-volume_analytic)/max(abs(volume_analytic),1e-30))
    energy_error=abs(reciprocal[-1]["energy"]-direct[-1]["energy"])
    force_error=float(np.max(abs(np.asarray(reciprocal[-1]["forces"])-np.asarray(direct[-1]["forces"]))))
    return dict(box_nm=box,c6=c6.tolist(),fractional_coordinates=fractions.tolist(),
        direct_sums=direct,reciprocal_sums=reciprocal,
        minimum_pair_nm=minimum_pair,near_complement=0.,
        energy_absolute_error=float(energy_error),force_absolute_error=force_error,
        direct_energy_refinement_absolute=float(abs(direct[-1]["energy"]-direct[-2]["energy"])),
        reciprocal_energy_refinement_absolute=float(abs(reciprocal[-1]["energy"]-reciprocal[-2]["energy"])),
        volume_gradient_analytic=float(volume_analytic),volume_gradient_numeric=float(volume_numeric),
        volume_gradient_relative_error=volume_error,
        volume_gradient_convention="dE/d(boxside) at fixed fractional coordinates; includes changing k and nonzero Fourier zero/V; scalar self held fixed",
        fourier_zero_retained=True,self_energy_sign="positive",
        thresholds=dict(energy_absolute=1e-5,force_absolute=5e-6,volume_gradient_relative=1e-7),
        passed=bool(energy_error<1e-5 and force_error<5e-6 and volume_error<1e-7),
        physical_accuracy_established=False,
        limitation="single algebraic CPU cell with finite converging direct/reciprocal sums; no full-System or NPT qualification")


def independent_integral_check(scalar):
    q=np.array([0.,.2,4.,8.,9.,14.471,26.,32.])
    values=compact_fourier(q,scalar)
    independent=compact_fourier_oracle(q,scalar)
    relative=float(np.max(abs(values-independent))/abs(values[0]))
    return dict(q=q.tolist(),compact_values=values.tolist(),
        adaptive_integral_values=independent.tolist(),relative_error=relative,
        tolerance=1e-11,passed=bool(relative<=1e-11),
        independent_method="adaptive interior integral plus oscillatory infinite sine-tail integral",
        normalization="maximum absolute error divided by abs(Fourier zero)",
        physical_accuracy_established=False)
