# HIPPO P6 ESP presets

The names `H-21k` and `H-171k` select earlier P6 configurations for two water
boxes. The [P5 presets](HIPPO_P5_PRESETS.md) are faster. With `accuracy="high"`
they are also more accurate. Use the P6 presets to repeat earlier calculations.
The installed package contains their coefficients and settings.

```python
# Integrated OpenMM build
from openmm.app import create_hippo_esp_context

# With the independent plugin, use this import instead:
# from openmmesp import create_hippo_esp_context

context = create_hippo_esp_context(
    system, integrator, preset="H-21k", properties={"DeviceIndex": "0"})
```

The factory uses the supplied integrator unchanged. It selects CUDA mixed
precision on one device, configures the System's one periodic HIPPO force, and
returns an `openmm.Context` subclass. `createHippoEspContext` is an alias. The
standalone wrapper converts only stock HIPPO to `HippoEspForce`; it preserves
AMOEBA and other forces. An existing `HippoEspForce` can be used directly, including stock OpenMM
base-Force proxies returned by `System.getForces()` or XML deserialization; the
wrapper casts these without converting or replacing them again.

Check the accuracy of any other system against a converged reference.

| Preset | Characterized particles | Coulomb order / mesh | S6 order / mesh | S6 window c_w | Recorded ms/step |
|---|---:|---|---|---:|---:|
| H-21k | 21,480 | 6 / 42³ | 5 / 42³ | 8 | 3.841926609 |
| H-171k | 171,840 | 6 / 81³ | 6 / 80³ | 9.14819279331136 | 16.1955877386 |

Both use cutoff 0.7 nm, switching distance 0.6 nm, Ewald tolerance 1e-5 and OPT
extrapolation coefficients `[0.042, 0.635, 0.414]`. Coulomb uses c_s = c_w =
14.471, case-specific degree-16 far coefficients, degree-seven H7 near packs,
256 subcells and polynomial orders 8/7/6/5. Both retained scalar splits and
assignment windows have C3 construction with no additional taper. The S6
Hermite evaluator is selected explicitly. The equal L1/shared-memory cache hint
and narrow packed near path are enabled together. Explicit PME/DPME parameters
are reset to zero before the public ESP order/grid setters are applied.

`properties` defaults to `Precision="mixed"`, `UseCpuPme="false"`,
`DeviceIndex="0"` and `HippoDamping="Accurate"`. A caller's single device index, such as `"2"`, and unrelated
CUDA properties are retained. Double/single precision, CPU PME, multiple-device
or empty device selections are rejected before changing the force. A missing,
corrupt or path-escaping coefficient resource is also rejected before mutation.
The System must contain exactly one HIPPO force with periodic PME semantics.

The factory temporarily sets these controls while the C++ kernels initialize:

| Control | Preset value |
|---|---|
| OPENMM_HIPPO_C3_COEFFICIENTS | Installed Coulomb resource |
| OPENMM_HIPPO_C3_GRID | 42 or 81 |
| OPENMM_HIPPO_C3_NEAR_MODE | table |
| OPENMM_HIPPO_D6_C3_COEFFICIENTS | Installed S6 resource |
| OPENMM_HIPPO_D6_C3_EVALUATOR | hermite |
| OPENMM_HIPPO_NEAR_CACHE | equal |
| OPENMM_HIPPO_NEAR_NARROW | 1 |
| OPENMM_HIPPO_DAMPING (plugin only) | Value of `HippoDamping` |

One reentrant lock is shared by the integrated and standalone module imports and
scopes their environment changes. Every previous value, including
absence, is restored on success or exception. The returned Context's
`reinitialize(preserveState=False)` reapplies its own preset under the same lock,
so later reinitialization keeps the selected C3/S6 configuration. Different
preset Contexts retain their own settings. Preset-factory calls can be nested
or serialized across threads; direct Context creation outside this helper does
not participate in that lock and should not run concurrently with the scoped
initialization. Importing the module changes no environment settings or existing
Context. Call the factory again when reconstructing a serialized System; XML
alone does not encode environment-selected coefficient paths. Construction
failure restores the environment but may leave the System's HIPPO force
configured or converted.

## Accuracy and tests

The step times in the table were measured on one NVIDIA H100 PCIe in mixed
precision with rigid water and 1 fs steps. Each run had 5,000 timed steps after
1,000 warm-up steps. The relative RMS errors of the total force were about
1.46e-4 for `H-21k` and 1.79e-4 for `H-171k`. A 100 ps trajectory of `H-21k` at
constant energy had an energy slope of 3.7e-8 kJ/mol/ps per atom.

The integrated build and the standalone plugin of 15 November 2026 each evaluated five
configurations per system and ran 100 steps of 1 fs with a reinitialization of
the Context at step 50. Their forces and induced dipoles agreed with the
research build to 9e-8 (relative RMS).

The packaged `hippo_esp_presets/manifest.json` lists the resource names, SHA-256
hashes, settings and measured errors. The integrated package installs the module
and resources under `openmm.app`. The standalone wheel installs the same module
as `openmmesp.presets` with its files under `openmmesp/hippo_esp_presets`.

This test needs no GPU:

```sh
python tools/esp/test_hippo_presets.py
```

On the plugin branch, a second test checks force discovery, conversion and forces
restored from XML with the official OpenMM 8.5.0 wheel and the installed plugin:

```sh
python standalone/tests/test_hippo_presets_native.py
```
