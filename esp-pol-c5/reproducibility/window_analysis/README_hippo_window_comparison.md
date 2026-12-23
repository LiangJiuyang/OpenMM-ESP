# HIPPO assignment-window comparison (CPU only)

This analysis compares finite-support assignment windows. It changes no OpenMM
source, model, production configuration, recorded measurement, or GPU runtime.
The P=9 functions in this controlled historical analysis include the earlier
tapered implementation and plain source-builder controls. Their spectra and
one-dimensional alias proxies do not measure molecular accuracy or MD cost.
The paper's HIPPO runs use the five-point C5 window on 90^3 (Coulomb) and 42^3
(dispersion) meshes for 21,480 atoms. This P=9 comparison is not a
mesh-selection rule for them.

Run from `esp-pol-c5/` with Python, NumPy and SciPy. The second command also needs pytest:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproducibility/window_analysis/hippo_window_compare.py \
    --output /tmp/esp_window_comparison --check-convergence
python -m pytest -q -p no:cacheprovider reproducibility/window_analysis/test_hippo_window_compare.py
```

The output directory must be fresh. The standalone script sets numerical thread
counts to one before importing NumPy. Normal reproduction uses the retained
31 kB coefficient JSON and does not require the original cluster or OpenMM.
An optional `--source-header /path/to/frozen/HippoEspPswf.h` compiles the small C++
probe in a temporary directory, compares its complete numerical output with the
retained JSON, and removes the executable. The optional probe needs a C++17
compiler; the normal analysis does not. All outputs are CSV/JSON; plots are
made separately by the manuscript figure script.

## Windows and provenance

With zero extension outside [-1,1], the ideal comparison is

    W_q(z) = psi_0(c_w,z) (1-z^2)^q,  |z| <= 1.

All three windows use assignment width P=9 and the common splitting parameter
c_s=14.471 (selected source tolerance 1e-5; cutoff 0.7 nm):

| CSV column | q | c_w | Interpretation |
| --- | ---: | ---: | --- |
| plain_same_cw | 0 | 9*pi/2 | Isolates the taper at unchanged bandwidth |
| archived_q2 | 2 | 9*pi/2 | Ideal archived HIPPO window |
| plain_candidate | 0 | 14.471 | Minimal plain source-builder candidate |
| archived_q2_fitted | 2 | 9*pi/2 | Actual source float coefficients, evaluated in double |
| candidate_q0_fitted | 0 | 14.471 | Candidate builder float coefficients, evaluated in double |

`hippo_window_coefficients.json` retains the Legendre PSWF expansion, direct
source-evaluator values/derivatives, source lambda, actual spread/derivative
coefficients and source inverse-modulus tables for meshes 32, 42 and 81. The
source header SHA256 is
`a25e5613a50d69b3803579a66a5dcd6bdb7aed637583271aa4602605ef33471d`.
Its path and extractor hash are embedded in the JSON. The source functions are
`Prolate0Fun`, `build_esp_coefficients(1e-5,9,q,1.0)` and
`compute_hippo_window_inv_moduli<double>`. The HIPPO host selects q=2 in archived
production. Source lines 2462-2507 select c_w and form the full tapered window;
2510-2592 fit it and differentiate its stored polynomial; 2717-2737 implement
plain/eigenprofile versus tapered/128-point quadrature modulus branches.

The ideal curves integrate the finite Legendre series retained by the original
PSWF evaluator. Its pointwise values agree with the source evaluator and with
SciPy's independently normalized `pro_ang1(0,0,c,z)`, to recorded roundoff.
They are not a separate fitted ansatz. The fitted curves retain piecewise
asymmetry and join discontinuities. They represent the stored float coefficient
function, not an emulation of GPU coordinate quantization, separately rounded
derivative arrays, Horner arithmetic, or its complete force calculation.

## Fourier convention and checks

    B(omega) = integral[-1,1] W(z) exp(-i*omega*z) dz.

The spectrum CSV reports `abs(B(omega)/B(0))`. Window values are `W(z)/W(0)`.
`omega` is dimensionless angular frequency in radians per unit z. Each finite
Legendre series is integrated using

    integral[-1,1] P_l(z) exp(-i*omega*z) dz = 2*(-i)^l*j_l(omega).

Each piecewise polynomial is mapped to its own Legendre series, integrated
with that identity, and shifted with its complex phase. This preserves genuine
Fourier tails; the analysis never sets B to zero beyond c_w. The plain source's
retained-mode eigenprofile shortcut should not be mistaken for a global
compact-window Fourier band limit.

Checks include independent Gauss-Legendre integration, exact zero modes,
source inverse-modulus tables, the source evaluator and SciPy. Parseval compares
finite-frequency integration of |B|^2/pi with the exact polynomial real-space
energy. Tail-energy metrics use their own Nyquist-anchored uniform Simpson
grids: spacing at most 1/64 from Nyquist to 64 and at most 1/16 from 64 to the
recorded upper limit. A calculation at twice these spacings records the
absolute and relative quadrature change. These dedicated grids are separate
from the 0.25-spacing plotting spectrum, whose values are retained unchanged.
The constant-window tail integral is checked against its analytic expression
involving the sine integral Si. Quadrature uses blocks of at most 2049 nodes. The summary retains endpoint derivatives, fitted joins and finite-band
log-envelope slopes. A compact ideal q0 window jumps at its support boundary;
its ultimate amplitude envelope is order omega^-1. Ideal q2 has W=W'=0 but a
jump in W'', giving order omega^-3. This does not specify which has smaller
finite-band leakage. Small float-coefficient joins can dominate the fitted
window's high-frequency tail; no ideal q2 exponent is assigned to that curve.
Finite-frequency leakage estimates omit frequencies above the recorded upper
limit; they are not certified infinite-range error bounds.

## Mesh-refinement proxy

Let h be mesh spacing, K a physical angular wave number (nm^-1),
K_c=c_s/r_c and t=K/K_c in [0,1]. Define

    eta = pi/(h*K_c),
    omega = K*P*h/2 = pi*P*t/(2*eta),
    R(t,eta) = sum[m!=0] |B(omega+pi*P*m)/B(omega)|^2.

`alias_proxy.csv` retains a symmetric finite alias sum, initially m=+/-1..64.
The unweighted proxy is sqrt(integral R dt). A split-weighted proxy is
sqrt(integral G^2 R dt / integral G^2 dt), with
G(t)=psi_0(c_s,t)/psi_0(c_s,0). Additional columns replace G by t*G or t^3*G;
these are generic band emphasis variants, not a model of a particular HIPPO
force or multipole error. A sampled maximum includes the retained-band edge.
The optional fixed doubling check uses 128 aliases and 256 quadrature nodes;
it reports absolute/relative changes rather than certifying an infinite sum.

These are **one-dimensional incoherent/random-phase alias-energy proxies**.
They omit coherent particle phases, three-dimensional angular couplings,
modulus/force-gather interactions, multipoles and polarization feedback. The
optional 1e-4 reference threshold retained in the metadata is a proxy value,
not the separately applied molecular validation target of 1e-4; the figure
does not draw that threshold. No required HIPPO grid is inferred. The fixed-P
window's leakage past its own mesh Nyquist (omega_N=pi*P/2) is independent of
eta because its physical support width scales with h; refinement changes
retained-band alias transfer instead.

The archived ESP Coulomb mesh counts 32/42/81 (H-2k/H-21k/H-171k), versus PME
96/192/384, describe an earlier measurement family. A later plain-P7 series
used Coulomb and dispersion meshes 21/42/81, plus 162 for the million-atom
periodic copy. These are independent molecular measurements; they are not
inferred from the P=9 proxy. Window, order, fit and implementation changes must not be
collapsed into an isolated causal taper benefit. Faster ultimate spectral
decay alone cannot select a production implementation.
