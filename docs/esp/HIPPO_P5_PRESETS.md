# HIPPO P5 ESP presets

The function `openmmesp.create_hippo_esp_context` creates a CUDA `Context` for periodic HIPPO with C³ ESP. The splitting functions and the spreading windows have three continuous derivatives. Both windows have order five. The function converts the HIPPO force of the `System` and uses the integrator of the caller. The parameters and the coefficient files are the same as in the [integrated build](https://github.com/LiangJiuyang/OpenMM-ESP/blob/main/docs/esp/HIPPO_P5_PRESETS.md).

```python
from openmmesp import create_hippo_esp_context

context = create_hippo_esp_context(system, integrator)
```

## Accuracy settings

The argument `accuracy` accepts two values:

- `"pme"` is the default. It requires the [damping setting](#damping-functions) `Standard`.
- `"high"` uses finer meshes and different coefficients of the splitting functions. Its default damping setting is `Accurate`. It also accepts `Auto`, but not `Standard`.

With `preset="auto"`, the function retains the cutoff, the switching distance, the Ewald error tolerance and the extrapolation coefficients of the force. It selects the meshes from the box, the cutoff and the tolerance. At a tolerance of 10⁻⁵, the following numbers of mesh points per cutoff distance are the minimum before the solver selects a suitable FFT size.

| Accuracy | Electrostatic interactions | Dispersion |
|---|---:|---:|
| `"pme"` | 5.4 | 3.4 |
| `"high"` | 10.2 | 4.8 |

The meshes do not change after the `Context` has been created. If the box vectors become longer by more than about 10%, call `system.setDefaultPeriodicBoxVectors()` with the current box vectors and create a new `Context`.

## Named presets

A named preset selects fixed meshes. It also sets the cutoff to 0.7 nm, the switching distance to 0.6 nm, the tolerance to 10⁻⁵ and the extrapolation coefficients to [0.042, 0.635, 0.414]. Use the named presets to reproduce the benchmarks of these water boxes. The table lists the electrostatic mesh and the dispersion mesh.

| Preset | Atoms | `accuracy="pme"` | `accuracy="high"` |
|---|---:|---:|---:|
| `H-21k-P5` | 21,480 | 48³ / 30³ | 90³ / 42³ |
| `H-171k-P5` | 171,840 | 96³ / 60³ | 180³ / 84³ |
| `H-1375k-periodic-clone-P5` | 1,374,720 | — | 360³ / 168³ |

The first two presets use `accuracy="pme"` by default. The third preset is defined for the exact 2×2×2 replica of the second box and has only the finer meshes. The earlier [P6 presets](HIPPO_P6_PRESETS.md) are available as `H-21k` and `H-171k`.

## Errors

The table gives the largest relative RMS error over ten configurations at a cutoff of 0.7 nm and a tolerance of 10⁻⁵. All runs used mixed precision on an H100 PCIe. The ESP runs used the integrated build and the PME runs the official wheels. The reference is converged PME in double precision. The plugin computes the [same forces](../../standalone/README.md#validation) within the rounding error.

| Water box | Method | Forces | Induced dipoles |
|---|---|---:|---:|
| 21,480 atoms | `accuracy="pme"` | 3.66e-4 | 1.38e-4 |
| 21,480 atoms | `accuracy="high"` | 9.64e-5 | 2.77e-5 |
| 21,480 atoms | PME, OpenMM 8.5.0 | 8.67e-4 | 2.42e-4 |
| 171,840 atoms | `accuracy="pme"` | 3.66e-4 | 1.37e-4 |
| 171,840 atoms | `accuracy="high"` | 9.68e-5 | 2.79e-5 |
| 171,840 atoms | PME, OpenMM 8.5.0 | 8.59e-4 | 2.50e-4 |

Verify the forces of other systems against converged PME. The guide of the integrated build reports [further systems and trajectories](https://github.com/LiangJiuyang/OpenMM-ESP/blob/main/docs/esp/HIPPO_P5_PRESETS.md#c3-at-official-pme-accuracy).

## Damping functions

HIPPO modifies the interactions at short distances with damping functions. In mixed precision, one of three settings selects how they are evaluated.

- `Standard` is the default of the plugin. It uses single-precision expansions for pairs of water atoms at distances from 0.078 to 1.5 nm. It uses double precision for all other pairs.
- `Accurate` uses double precision for all pairs. Its force errors are nearly the same as those of `Standard`. It is considerably slower on GPUs with low double-precision throughput such as the L40S and the RTX PRO 6000 Blackwell.
- `Auto` uses compensated single-precision polynomials for pairs of water atoms at distances from 0.078 to 0.72 nm. This requires a GPU that reports a ratio of single-precision to double-precision throughput of at least 16. It uses double precision in all other cases.

The official CUDA platform does not have a property for this setting. `create_hippo_esp_context` therefore accepts it in the argument `properties` and passes it to the kernels of the plugin:

```python
context = create_hippo_esp_context(
    system, integrator, accuracy="high", properties={"HippoDamping": "Auto"})
```

For a `Context` that is created directly, set the environment variable `OPENMM_HIPPO_DAMPING` to one of the three names before you create it.

## Reuse of a System

The coefficients of a preset belong only to the `Context` that the function returns. They are not part of the `System` or its XML file. Call the function again after you load a `System`. Any other `Context` of the same `System` uses a plain window of order five, which is less accurate. To use such a `System` with `ESPC5Kernel`, restore the automatic meshes with `force.setESPParameters(0, 0, 0, 0)` and `force.setDispersionESPParameters(0, 0, 0)`.
