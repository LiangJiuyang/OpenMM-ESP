# Explicit HIPPO Coulomb C3 / inverse-sixth C3 configuration

This opt-in configuration loads the selected Coulomb P7 and dispersion P5 coefficients on two 42³ meshes. It requires periodic ESP on one CUDA device, mixed precision, a 0.7 nm cutoff and Ewald error tolerance 1e-5. Without it, `ESPKernel` uses its plain window for HIPPO. `ESPC5Kernel` has built-in C5 functions and ignores the five environment controls below.

## Configuration before creating a Context

Here `force` is a periodic `HippoNonbondedForce`, or the `HippoEspForce` of the standalone plugin. Use its setters and all five environment controls. The paths may point anywhere readable; no benchmark input, installation prefix or particle count is assumed.

```python
import os
from pathlib import Path

coefficients = Path("tools/esp/hippo_c3/coefficients").resolve()
os.environ.update(
    OPENMM_HIPPO_C3_COEFFICIENTS=str(coefficients / "coulomb-P7.txt"),
    OPENMM_HIPPO_C3_GRID="42",
    OPENMM_HIPPO_C3_NEAR_MODE="table",
    OPENMM_HIPPO_D6_C3_COEFFICIENTS=str(coefficients / "dispersion-P5.txt"),
    OPENMM_HIPPO_D6_C3_EVALUATOR="hermite",
)
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPKernel)
force.setCutoffDistance(0.7)  # nm
force.setEwaldErrorTolerance(1e-5)
force.setESPParameters(7, 42, 42, 42)
force.setDispersionESPParameters(42, 42, 42)
# Create the CUDA Context with {"Precision": "mixed", "DeviceIndex": "0"}.
```

Set the environment variable `OPENMM_HIPPO_REPORT` to print the loaded coefficients, the meshes and the table checks to stderr.

With the standalone wheel, obtain the installed payload directory with:

```python
from importlib.resources import files
coefficients = files("openmmesp") / "hippo_c3_coefficients"
```

After restoring positions and velocities, apply the standard constraint projection
before the first force query or integration step. For the recorded short-MD
protocol, the integrator constraint tolerance is 1e-8:

```python
integrator.setConstraintTolerance(1e-8)
context.applyConstraints(integrator.getConstraintTolerance())
context.applyVelocityConstraints(integrator.getConstraintTolerance())
```

`Context.setPositions` does not enforce constraints. Mixed-precision periodic
molecule wrapping can introduce a small initial geometry deviation even when
the saved State satisfies the constraints. The projection does not change the
force model or the precision.

The controls are process-wide and sampled when a HIPPO Context is created or reinitialized. Keep the same controls and coefficient files for restarts and reinitialization. They are not part of Force serialization. Unset all five controls before creating a HIPPO Context that should use a different configuration. Existing Contexts retain their loaded buffers.

Zero ESP mesh parameters are also accepted: the explicit C3 grid control selects 42³. Nonzero API mesh dimensions must agree with 42³. Partial controls, other orders, meshes, near modes, dispersion evaluators, precision, cutoffs and tolerances are rejected. Both C3 channels must be enabled together. These restrictions describe the supported runtime entrypoint; the modular coefficient and source helpers retain extension points for future qualified configurations.

The dispersion Fourier table covers q = |k| rc < 32. Every force evaluation checks all eight corners of the represented reciprocal FFT cube, including triclinic geometry. A box whose modes exceed coverage is rejected. The fixed mesh and selected window do not guarantee an error tolerance for an arbitrary system or changing volume; compare forces and dipoles against a converged reference for the intended system.

## Meaning of C3 and numerical precision

The retained Coulomb far scalar is M1(r) = h1((r/rc)²)/rc inside the cutoff, matched to 1/r through three derivatives at rc. Its compact near complement is 1/r - M1(r). The assignment window is constructed with vanishing endpoint derivatives through order three. Lane polynomials use the centered coordinate dr - 0.5, with derivatives generated recursively from the stored FP32 base polynomial. Actual rounding and join residuals are reported in the editable coefficient records.

The Coulomb near evaluator uses the existing 4096-point native linear lookups for independently sampled FP32 radial tables bn0–bn5 and exception corrections. Its energy and force tables are interpolated independently. This numerical evaluator is not globally C3 and is not the derivative of one interpolated energy table. Scalar C3 also does not imply that fourth and fifth radial multipole factors vanish at the cutoff.

The inverse-sixth far scalar is M6(r) = H6(z)/rc⁶, z = (r/rc)², inside rc and r⁻⁶ outside. The retained polynomial satisfies H6(1), H6′(1), H6″(1), H6‴(1) = 1, -3, 12, -60. A bank of 4096 degree-seven Hermite intervals shares one stored scalar between near energy and force. The emitted helper evaluates its coefficients and chain rule in FP64, then casts outputs to the kernel real type. The centered dispersion window and inverse moduli use FP32.

In single and mixed precision without `DeterministicForces`, the pair kernels use FP32 cubic polynomials on 128 segments instead of these two evaluators. The polynomials are fitted separately to bn0–bn5, to the inverse-sixth energy and to its derivative at the 4096 points. The evaluators above still compute the exceptions.

The dispersion Fourier table contains the true transform of this retained compact split, including the exterior inverse-sixth tail. FP64 table interpolation covers every represented FFT mode. The nonzero Fourier zero mode is retained. The attractive reciprocal energy restores the positive self correction +½ sum_i c6_i² M6(0). It does not substitute the legacy band-limited dispersion multiplier or introduce a neutralizing background.

No multiplicative taper is used in this configuration.

## Portable artifacts and reproduction

Only the selected Coulomb P7 and dispersion P5 records and counted-text payloads are shipped. The JSON records retain all editable numerical data and the original validated coefficient IDs. Original provenance paths are normalized to logical names; each record stores the original record SHA-256 and the ID convention. Runtime text files remain byte-identical to the validated inputs. `manifest.json` records their SHA-256 digests, invariant loaded-coefficient fingerprints, the digests of the headers and kernels of the validated build and of the present sources, assembled-source digests, and separately identified compiler profiles for generated Coulomb near tables.

Export the exact runtime payloads from the editable records using only Python's standard library:

```sh
python tools/esp/reproduce_hippo_c3.py --output /tmp/hippo-c3-export --verify
```

The portable numerical generators in `tools/esp/hippo_c3/` include the PSWF eigensystem, affine constraints, polynomial fitting, native rounded window derivatives, Hermite construction, true compact Fourier quadrature and independent integral/periodic-cell oracles. The recorded scientific environment is **Python 3.11.11, NumPy 2.2.4 and SciPy 1.15.2**, with one BLAS/OpenMP thread. Refit the pinned PSWF scalar/window source polynomials without candidate reselection:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python tools/esp/reproduce_hippo_c3.py --rebuild-selected --output /tmp/hippo-c3-rebuilt
python tools/esp/test_hippo_c3_reproduction.py
```

In the environment of the original fit, this rebuild reproduced all 21 stored coefficient arrays exactly, including the high radial derivatives, Hermite bank, rounded window derivatives, inverse moduli and Fourier table. Another linear algebra library changes the fifth radial derivative by about 1e-9, which the test allows. Exact JSON-to-text export remains the canonical way to obtain the validated payload bytes. The standalone standard-library tests do not require this scientific stack.

A complete new candidate search is also available:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python tools/esp/reproduce_hippo_c3.py --regenerate --output /tmp/hippo-c3-new-design
```

The dispersion window objective takes an explicit cubic design box length. The selected record retains its complete design input (6.083926681734184 nm); `--design-box-nm` can specify a new design input during a new search. The objective includes both deposition and analytic force-gather axis aliases, with weights proportional to (|k|² + |k + 2πm|²)|Mhat6(k)|² and the Fourier-zero partition contribution. It is a spectral proxy; no coordinates or force-error data enter it. Calibration and heldout geometry in the original record is validation/coverage metadata. A new design needs its own physical qualification. Numerical optimization and independent SciPy oracle screening can vary with the scientific stack; the older system stack is not the recorded reproduction environment. Fresh rebuilds/searches receive their own portable provenance and IDs.

`source_attribution.json` identifies the originating `esp_spread` MATLAB and review sources and the original Python implementation by SHA-256. The portable port changes import paths, provenance lookup and explicit design/coverage metadata; it does not replace the attributed mathematical construction. The runtime load does not access those historical source paths.

## Tests

```sh
python tools/esp/test_hippo_c3_coefficients.py
python tools/esp/test_hippo_plain_coefficients.py
python tools/esp/test_hippo_damping.py
# Standalone branch:
python standalone/tests/test_c3_prepare_sources.py
```

The C3 test compiles the coefficient loaders and the scalar, derivative, window and table functions of the kernels on the CPU. It checks the controls, rejects malformed coefficient files and compares the generated tables with stored fingerprints. These scripts need no GPU and no OpenMM installation.

The Coulomb near-field tables are computed on the host and depend on the compiler. The default `portable` profile uses `-O2 -std=c++17 -ffp-contract=off -fno-fast-math`. Its direct / packed fingerprints with GNU 11.5 and 13.3 are `aa72bc97335ecf03` / `3b5c5c817e57fcc4`. The `validated-host` profile uses GNU 13.3.0 on x86_64 with `-O3 -std=gnu++11 -fPIC -msse2`. It gives the fingerprints of the validated build, `3393ae83739c5453` / `adf3df9dbbab12cc`. With GNU 13.3 the two profiles differ in 23 of 24,600 table entries, by at most 8.9e-16. To select it, set `CXX` to the GNU 13.3.0 compiler and run:

```sh
python tools/esp/test_hippo_c3_coefficients.py --compiler-profile validated-host
```

Other compilers report their own fingerprints.

On an H100 PCIe, the integrated build and the standalone plugin of 12 November 2026 evaluated ten configurations of 21,480 water atoms with these coefficients. Forces and induced dipoles agreed with the research build of the method to 9e-8 (relative RMS). Each build then ran 100 constrained steps of 1 fs. The largest relative constraint error was 3.3e-9.

In the standalone plugin, `HippoEspForce` requires the nonbonded method `PME` and one of the kernels `ESPKernel` and `ESPC5Kernel`. The explicit configuration on this page requires `ESPKernel`.
