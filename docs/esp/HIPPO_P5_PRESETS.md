# HIPPO P5 ESP presets

`openmmesp.create_hippo_esp_context` selects the measured P5 configuration
for the two characterized periodic HIPPO water systems. It uses the caller's
integrator. The factory `openmm.app.create_hippo_esp_context` of the integrated
build needs `accuracy="high"` for these configurations.

| Preset | Particles | Coulomb mesh | Dispersion mesh | Selection |
|---|---:|---:|---:|---|
| `H-21k-P5` | 21,480 | 90³ | 42³ | Automatic or explicit |
| `H-171k-P5` | 171,840 | 180³ | 84³ | Automatic or explicit |
| `H-1375k-periodic-clone-P5` | 1,374,720 | 360³ | 168³ | Explicit for the exact 2×2×2 replica |

Both spreading orders are five. Coulomb uses C3 splitting and a piecewise
quartic C3 window with 256 subcells per grid interval. The Coulomb bandwidths
are c_s = 14.471 and c_w = 12.432, with reciprocal cutoff q = 18.
The native near-field lookup is linear on 4,096 intervals and uses the
compact bn1/bn2 pack. Dispersion uses independent C3 splitting and spreading,
a degree-10 spreading polynomial with c_w = 8, seventh-degree Hermite scalar
evaluation, and one thread per z stencil lane. Neither window uses a
multiplicative taper.

All three presets use single-device CUDA mixed precision, a 0.7 nm cutoff,
a 0.6 nm switching distance, Ewald tolerance 1e-5, and OPT coefficients
[0.042, 0.635, 0.414]. The 1e-4 force target describes measured relative RMS
error against a converged reference. The factory identifies benchmark sizes
by particle count and does not evaluate a new system's error.

| System | Largest whole-system force RRMS | Largest induced-dipole RRMS |
|---|---:|---:|
| H-21k | 9.636e-5 | 2.770e-5 |
| H-171k | 9.681e-5 | 2.795e-5 |
| H-171k×8 | 9.932e-5 | 2.896e-5 |

Each maximum uses five held-out configurations. The periodic replica uses the
corresponding tiled reference. The
worst individual replica block has force RRMS 1.017e-4. Exact resources and
their hashes ship in `hippo_esp_presets/manifest.json`. The earlier P6
profiles remain accessible with the explicit names `H-21k` and `H-171k`.

## Complete-MD research benchmarks

Each case used one H100 PCIe, CUDA mixed precision, 1 fs, and one timed
segment of 5,000 steps after 1,000 warm-up steps. Both PME baselines use
Ewald tolerance 1e-5. PME 0.7 nm matches the ESP cutoff. At 1.0 nm the
short-range switch interval also changes.

| Particles | ESP (ms/step) | PME 0.7 nm (ms/step) | PME 1.0 nm (ms/step) | 0.7 nm PME / ESP | 1.0 nm PME / ESP |
|---:|---:|---:|---:|---:|---:|
| 21,480 | 3.771 | 4.497 | 5.194 | 1.19× | 1.38× |
| 171,840 | 15.720 | 26.478 | 27.974 | 1.68× | 1.78× |
| 1,374,720 | 112.881 | 214.325 | 217.471 | 1.90× | 1.93× |

PME and ESP evaluated the damping functions in double precision here. Official
OpenMM 8.5.0 uses single precision for them. At 0.7 nm its PME took 3.123 and
21.180 ms/step for the two smaller boxes, with a force error of 8.7e-4 instead of 5.5e-5.

## Installed-build validation

Both builds of 18 November 2026 ran on one H100 PCIe. Each row uses
five held-out configurations for relative RMS error and one 100-step,
1 fs constrained MD run with state-preserving Context reinitialization
at step 50.

| Build | System | Largest whole-system force RRMS | Largest induced-dipole RRMS |
|---|---|---:|---:|
| Integrated | H-21k | 9.6357e-05 | 2.7703e-05 |
| Integrated | H-171k | 9.6813e-05 | 2.7947e-05 |
| Standalone | H-21k | 9.6358e-05 | 2.7703e-05 |
| Standalone | H-171k | 9.6813e-05 | 2.7947e-05 |

The largest relative constraint residual was 3.45e-9.
The measurements of the periodic replica above use the research executable.
