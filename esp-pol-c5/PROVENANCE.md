# Source provenance and validation limits

## Revisions

The AMOEBA source starts from OpenMM fork revision `a70d0d0fa1bfb108e75131d83f9391655fbf4afb` plus the fourteen recorded AMOEBA files. The HIPPO build uses the corresponding source changes for revision `a91322b8612ef7c295e843d74f64fb18963f382b`, the measured mixed-precision patch and H-21k Hermite sources. The offline distribution omits unrelated historical documentation, tools and CI workflows. It preserves the OpenMM source notices, license files and build system. The original numerical inputs and SHA-256 provenance are in `reproducibility/replay/revisions.json`, `reproducibility/source_data/c5/implementation/` and the per-experiment records. Both revisions are development versions outside the public Git history. The digests identify their files.

The packaged trees are already assembled. Applying the historical patches again will duplicate changes. The original HIPPO base patch missed the two serialization files affected by the change in the NonbondedForce API. The matching upstream diff for those files is included as `patches/hippo-serialization.patch` and applied to the HIPPO variant. The base patch itself is not part of the package because `esp.py sources hippo` assembles the complete HIPPO sources. GPU kernels, the assignment parameters and the measured output vectors are unchanged by this correction.

## CUDA build inputs and installation

The common-platform CMake rules embed fixed-charge data even when the study uses the polarizable AMOEBA plugin. Packaging just the C++ source and headers is insufficient for a CUDA configuration. The following files come directly from the AMOEBA base revision `a70d0d0fa1bfb108e75131d83f9391655fbf4afb`. Their bytes were checked against the original Git objects. SHA-256 values are in `sources.json` and `code-files.json`. The HIPPO base has different build rules and omits these files.

| Path under OpenMM | Git blob |
|---|---|
| `tools/esp/hippo_c3/coefficients/coulomb-P7.txt` | `ada65b543dab5343ec17ad0c103b26d8db52da83` |
| `tools/esp/hippo_c3/coefficients/dispersion-P5.txt` | `0bb4fd5f51e8566e7a4b8a536aed1989484fb37f` |
| `tools/esp/fixed_charge_c2.txt` | `af02e4b6b7b3a3919b74553c84d08227546b82fb` |

The original Python packaging logic could remove an existing OpenMM installation during a build. The regression builds disabled that call in each staged setup file. This distribution also removes the unused removal helpers in both source families. The change is recorded in `patches/python-install.patch`. It does not change SWIG interfaces or numerical kernels. The isolated build command uses a new prefix for libraries, plugins and Python modules. A separate clean build verified this command on the P4 source family. CUDA configuration was also tested for the other four families. No generated binaries are distributed.

## Test changes

- Both trees use the test-only change in `patches/clang-test.patch`. Two zero-vector expressions in an assertion macro use explicit components to avoid an ambiguous parse with Clang.
- In the HIPPO tree, a host interpolation test for the legacy plain window exposed a discrepancy in the order-five mixed derivative (slot 7). The original comparison reported a relative deviation of approximately 1.19919 × 10⁻⁶ against a 10⁻⁶ limit. The deviation divided by the sum of absolute contraction terms was 2.82932 × 10⁻⁹. This is an observed failure of the original relative check.
- `patches/hippo-oracle.patch` separates two checks. It verifies each stored derivative coefficient against successive float rounding, and compares the finite difference to the derivative of the original spread polynomial before coefficient rounding. The absolute check still uses the stored tables. The numerical tolerance constants are unchanged. The relative check now tests a different quantity, so passing it does not establish that the old stored-table relative comparison passed. No production code or paper values were adjusted. To inspect the original test in a disposable generated HIPPO tree, reverse only this patch with `patch -R -p1` from that tree, then rebuild the HIPPO reference test.
- The HIPPO tree leaves out two CUDA tests of the AMOEBA tree. `TestCudaEspPswfTables` compares with reference values of the AMOEBA polynomial fits, and `TestCudaHippoEspDispersion` uses functions that the HIPPO tree does not have.
- `TestCudaHippoNonbondedForce` passes in the AMOEBA tree and fails in the HIPPO tree. It runs ESP without coefficient files. The HIPPO tree then uses a coarse order-five window, and the energy of the water dimer differs from PME by 1.4%. The packaged runs load coefficient files.

## Sanitization and archive boundaries

The single-device record uses one pseudonym for the original hardware UUID. Raw arrays are unchanged. The two archived native harness fragments use a relative include instead of a private filesystem location. One environment variable that they check has a new name, and two messages and a comment have new wording. Host source comments containing a machine path have been normalized. The original and portable SHA-256 pairs appear in `reproducibility/replay/portable_sources.json`. The archived generator is retained, and the source checker uses its portable counterpart for the redacted comment. The workstation-dependent native harness header `measured_objective.hpp` is absent. The portable plugin and Python replay do not depend on that header. The order-seven HIPPO reference and large-system runs have separate historical records. The exact original large-system builder and large-system candidate vectors were unavailable.

The original `validation/protocol/same80.py` and job template are preserved to authenticate the measurements. The portable wrapper uses the archived coordinate slice, checks frame hashes and records the identity of the current installation. The original run is identifiable by its CUDA plugin SHA-256 starting with `c8d12dde9ccf`. No binary equivalence is claimed for later local builds.

## Local validation

The clean extraction test used Python 3.12.9, NumPy 2.2.4, SciPy 1.15.2, Matplotlib 3.10.6 and openpyxl 3.1.5. OpenMM host and Reference tests used Apple Clang and CMake 3.31 on macOS arm64. The smoke suite covers six Reference executables in each main source tree, host translation units in the five variants, archive integrity, the historical cutoff and implementation audits, and a rebuild of the paper. The CPU replay of saved data uses no GPU. Long-term dynamics at 80³ have not been tested. Hardware tests are described below.

## Changes after the measurements

This revision preserves the production numerical kernels, the original fixed-cutoff protocol and the archived measurements. Changes to the installer, embedded coefficient inputs, test comparisons and reporting are described here. The offline sensitivity analysis, replay validators, regression tests and documentation have been updated. The portable replay script `reproducibility/replay/query.py` additionally verifies the active precision, HIPPO cutoff and finite velocities outside the timing interval. No measured timing was replaced. Observed times for another build must be reported separately.

## Rebuilt CUDA experiments

OpenMM 8.5, GCC 13.3.0, CUDA 12.8.0, CMake 3.31.8 and Python 3.11.11 were used on Linux. Three isolated builds used the AMOEBA, P4 and HIPPO sources. The first build exposed missing CMake inputs. After restoring the coefficient files listed above, the CPU build nodes produced all three plugins and bindings. These regression builds used upstream CTest disabled. On the GPU we checked each installation, serialized inputs, a mixed-precision force and energy calculation, then the full molecular comparisons. This is a targeted test of the paper's configurations.

The run took 1470 seconds on one H100 PCIe. The original fixed-cutoff experiment used device-01. Here all three installations ran on device-02. Only the 25 shared inputs enter across-build comparisons in the first experiment. The two batches of ten endpoints are distinct. The second experiment uses another input set, with 25 configurations in common with the first experiment. R2 supplies the five HIPPO references. The two GPU allocations were analysed separately.

These experiments used the original GPU scripts and replay inputs. The companion `ESP-POL-H100-data.zip` includes `validation/h100/provenance.json` with compiler versions, allocation time, plugin identifiers and driver-script digests. All downloaded numerical evidence was verified against the batch checksum list before replacing the hardware identifier and shortening absolute paths to profile files in the HIPPO logs. The data bundle has its own SHA-256 index. Array contents, timings and reported errors are unchanged. The original HIPPO projection script now accepts a second set of forces. Without arguments it reproduces the earlier table. No optimization of PME or model parameters was performed during this test.

## C³ and C⁵ selection

The profile selector uses two existing installations. The AMOEBA build supplies both AMOEBA profiles and the original HIPPO C³ implementation. The HIPPO build supplies the C⁵ implementation for both of its channels. The historic C3 variable names are shared by both formats. The selector checks the scalar and window endpoint orders in the files as well as native diagnostics, active meshes and coefficient fingerprints. The five-point C³ files are the integrated H-21k P5 presets. For AMOEBA the native Coulomb implementation rescales the profile to 0.90 nm. The C⁵ paths use the paper's frozen profiles.

A separate CPU preflight checked all four System XML and profile combinations. The GPU run used a single H100 PCIe for 77 seconds. Each case evaluated five frames, restored the initial state and took ten 1 fs steps. The saved vectors, profile receipts, executable script digests and checksums are in the companion H100 package. The check covered the launcher with the supplied water examples in `--check` mode. Custom systems, restart files on other machines and longer simulations require separate verification. The four short checks do not enter the original throughput estimates.

## Source identity after the launcher cleanup

The C³/C⁵ hardware check used an earlier version of the launcher. The file digests in `validation/h100/provenance.json` identify that version. Later edits to `esp.py` and `esp_pol.py` removed a duplicate manifest scan and took the runtime grid sizes from the selected profile. These edits did not change the native solver sources, coefficient files or CUDA measurement worker. The updated launcher was checked offline against the original four profiles and archived outputs. No new hardware timings were collected.

## Packaged solver sources

The packaged solver sources contain the methods used in the paper. Some code that no packaged run selects was removed after the measurements. The plain HIPPO kernel remains. It runs when no coefficient files are given. The files and functions of the dispersion mesh now have the names used by the integrated solver. Apart from these names, the device programs of the packaged runs are the measured ones.

`reproducibility/replay/portable_sources.json` lists the original and packaged SHA-256 of the files that the source checks in `reproducibility/replay` compare. The build records in the companion data keep the original file names and digests. The scripted edits of the P4 and controls trees were repeated on the packaged AMOEBA tree and reproduce the packaged variants. The Reference and serialization tests pass for both source families. The builds and timings above were made with the original files.

The sine and cosine integrals and the derivative of a Legendre series in `EspDispersionSplit.h` were rewritten for the release. Only the plain HIPPO kernel uses them. The packaged runs read the dispersion tables from their coefficient files.

## Build of the updated timings

The updated timings in the paper used a development version of the fork that is outside the public Git history. It is commit `e16404d9b8646158614826dded8177c4d4c9dbe6` with the following patches.

| Patch | Content | SHA-256 |
|---|---|---|
| `fixes2.patch` | Neighbor list and memory limit of the sorted grid kernels | `7259eed61b3cb8691339cafcf897f42dec52098f471bde55d4585861e2073ada` |
| `c5opt.patch` | AMOEBA profile reader, analytic and spline near fields, an experimental van der Waals path | `295433fbbf0b5fc1cde20bfe33e6c6cc65ca7b15e64eec3db09cea5392796488` |
| `hippo_c5.patch` | HIPPO readers for the C⁵ profiles | `d86d8a3d7aa489698754882f066bc8912e02a2bf5fede8a2a1933cbdc8edcfcf` |

Small edits to the reader admitted the two profiles fitted to the charges and cutoffs up to 1.0 nm. For the scan over seven cutoffs the limit was 1.2 nm. This scan and the comparison of C³ and C⁵ used builds without the HIPPO patch.

The integrated solver contains the first patch and has the kernels of the timed version. It leaves out the code for systems without periodic boundaries, and some files and functions have other names. When it decides whether a block of the neighbor list needs only one periodic copy, it uses the padded cutoff.

`patches/timed-build/amoeba-profiles.patch` restores the AMOEBA profile reader for the integrated solver. It omits the analytic and spline near fields and the van der Waals path, which the timings did not use. `patches/timed-build/hippo-c5-profiles.patch` is `hippo_c5.patch` without changes. The profile `reproducibility/source_data/c5/joint/charge_c3.profile` was fitted with the same objective as `charge.profile` and has a C³ split. The [patch guide](patches/timed-build/README.md) lists the settings and the checks against the timed build.

## Notices

The [ESP-POL license](LICENSE) specifies which guides and which launcher, test, validation and analysis files use [Apache 2.0](LICENSES/Apache-2.0.txt). The file list preserves the original script bytes recorded for the experiments. [NOTICE](NOTICE) identifies upstream sources. [CITATION.cff](CITATION.cff) describes the software.

OpenMM and its dependencies retain their own copyright and license notices. See [Licenses.txt](OpenMM/docs-source/licenses/Licenses.txt), [LGPL.txt](OpenMM/docs-source/licenses/LGPL.txt), [GPL.txt](OpenMM/docs-source/licenses/GPL.txt) and the notices in individual source files. The coefficient files in `OpenMM/tools/esp/hippo_c3/coefficients/` are also under Apache 2.0. The new Apache grant excludes all other OpenMM sources, variants, patches, third-party code, coefficient profiles, archived results, companion data and manuscript materials.
