# ESP-POL for OpenMM 8.5

Run the AMOEBA and HIPPO water examples from *Accelerating polarizable molecular dynamics using fast Ewald summation with prolates*. Both models support **C³** and **C⁵**. These labels describe the smoothness of the scalar split and the assignment window at their boundaries. Both use a five-point window along each axis. The separate `p4` experiment changes the width for induced pairs.

[Check the source files](#quick-start-without-a-gpu) · [Run on CUDA](#select-a-split-on-cuda) · [Reproduce the paper](#reproduce-the-evidence) · [Export sources](#choose-a-source-configuration) · [Build details](#building-the-cuda-extensions) · [Provenance](PROVENANCE.md) · [Citation and licensing](#citation-and-licensing)

## Quick start without a GPU

Run all commands from `esp-pol-c5/` in the Git checkout or the extracted code archive. Use Python 3.11 or later with assertions enabled. These commands use only the standard library and stay offline.

```sh
python3 esp.py verify
python3 esp.py run --model amoeba --smoothness C3 --show
python3 esp.py run --model hippo --smoothness C5 --show
python3 -m unittest discover -s tests -v
```

`verify` checks the indexed sources and reconstructs the fixed-cutoff results from the bundled tables. The `--show` flag displays the installation name, meshes, cutoff, near-field method and coefficient digests without importing OpenMM. Tests that require companion data skip automatically when the archives are absent.

## Select a split on CUDA

The following settings target **21,480-atom periodic water** on one CUDA device in mixed precision. The launcher starts a fresh Python process with the correct plugin. AMOEBA C³, AMOEBA C⁵ and HIPPO C³ share the `amoeba` installation. Only HIPPO C⁵ needs the `hippo` installation.

| Model | `--smoothness` | Coulomb mesh | Dispersion mesh | Cutoff | Near field | Installation |
|---|---|---:|---:|---:|---|---|
| AMOEBA | C3 | 80³ | — | 0.90 nm | Analytic | `amoeba` |
| AMOEBA | C5 | 80³ | — | 0.90 nm | Spline8 | `amoeba` |
| HIPPO | C3 | 90³ | 42³ | 0.70 nm | Tabulated Coulomb, Hermite dispersion | `amoeba` |
| HIPPO | C5 | 90³ | 42³ | 0.70 nm | Hermite for both | `hippo` |

### Build the required plugins

Use the [Linux CUDA toolchain](#building-the-cuda-extensions) and the same Python environment for builds and runs. Give each build a new installation directory. Build only the installations you need.

```sh
python3 esp.py build-cuda amoeba ../../cuda/amoeba --jobs 8
python3 esp.py build-cuda hippo ../../cuda/hippo --jobs 8
```

### Run a water example

For the archived examples, extract `ESP-POL-C5-data.zip` into the **parent** of `esp-pol-c5/`. Check that `data-files.json` is beside `esp.py`. The archive accompanies the paper and is not part of this repository. In an existing GPU allocation, choose one command below. Set `--prefix` to the **parent** of the installation directories. Each output directory must be new.

```sh
python3 esp.py run --model amoeba --smoothness C3 --prefix ../../cuda --steps 10 --output ../../runs/amoeba-C3
python3 esp.py run --model amoeba --smoothness C5 --prefix ../../cuda --steps 10 --output ../../runs/amoeba-C5
python3 esp.py run --model hippo --smoothness C3 --prefix ../../cuda --steps 10 --output ../../runs/hippo-C3
python3 esp.py run --model hippo --smoothness C5 --prefix ../../cuda --steps 10 --output ../../runs/hippo-C5
```

Each example integrates ten 1 fs Verlet steps and saves `state.xml` and `report.json`. The report records the selected profiles, coefficients read back from the plugin, meshes, precision and library digests.

- **Check the archived inputs.** Add `--check` to evaluate five configurations against R8 or R2 before integration. This mode saves `vectors.npz` and `report.json`. With all four checked outputs in a fresh directory, run `python3 -m validation.choices --run-dir ../../runs`.
- **Supply compatible inputs.** Pass `--system System.xml --state State.xml` together. Use periodic PME, the indicated cutoff and mutual polarization for AMOEBA. The launcher checks the atom count and force setup. Validate accuracy independently for any new system.
- **Call from Python.** With the matching installation loaded, import `create_context` from `esp_pol` and call `create_context(system, integrator, model="amoeba", smoothness="C5")`. Use a fresh System and integrator. The helper changes the force in place and restores process-level options after construction. It reapplies those options on reinitialization. Avoid concurrent context creation. Record the selected profile with the simulation because System XML omits the external coefficient files.

### What was checked

A single H100 PCIe ran each of the four choices on five archived configurations and integrated ten 1 fs steps. The table gives whole-system peak relative errors in units of 10⁻⁵. The reference was double-precision 750³ PME (R8) for AMOEBA and R2 for HIPPO. For AMOEBA the force column is the multipole contribution. For HIPPO it is the nonbonded contribution.

| Model | Split | Force | Induced dipoles | Total force | Joint |
|---|---|---:|---:|---:|---:|
| AMOEBA | C3 | 1.078 | 1.146 | 5.371 | 1.146 |
| AMOEBA | C5 | 1.051 | 1.212 | 5.371 | 1.212 |
| HIPPO | C3 | 9.636 | 2.770 | 9.636 | 9.636 |
| HIPPO | C5 | 7.383 | 1.361 | 7.383 | 7.383 |

The joint error is the larger of the force and dipole errors. All four choices met 10⁻⁴ for the three atomic outputs in this check. The C³ and C⁵ profiles also differ in fitted coefficients and near-field evaluation. These short runs check initialization and integration. They cannot establish relative speed or long-term stability.

## Reproduce the evidence

The Git checkout and exported code archive contain the launcher, source files, tests and the tables in `validation/results/`. To reproduce the full analysis, extract the archives that accompany the paper into the locations below. They share a common directory structure.

| Archive | Extract into | Check for this path inside `esp-pol-c5/` |
|---|---|---|
| `ESP-POL-C5-data.zip` | Parent of `esp-pol-c5/` | `data-files.json`, `validation/raw/` |
| `ESP-POL-H100-data.zip` | Parent of `esp-pol-c5/` | `h100-files.json`, `validation/h100/`, `validation/options/` |
| `ESP-POL-LaTeX.zip` | Inside `esp-pol-c5/` | `Article/` for rebuilding the paper and checking its inputs |

The H100 archive also supplies three inputs for the large-water and energy checks. Use an isolated environment for the analysis. The paired verification needs NumPy. The pinned requirements cover the figure workflow as well.

```sh
python3 -m pip install -r requirements.txt
python3 esp.py verify --full
python3 -m validation.rebuilt
python3 -m validation.choices
python3 -m validation.paired
python3 -m unittest discover -s tests -v
python3 reproducibility/replay/test_receipt.py
python3 reproducibility/audit_c5.py
```

The full check validates the code and data manifests, the additional H100 manifest when installed, all nine original raw arrays and the three block-deletion ranges of the original timings. It checks the recorded plugin digest, profile readbacks, configuration hashes and method order, rebuilds five result files in a temporary directory, and independently recomputes 720 relative norms. If Article is present, its five validation inputs must agree byte for byte. Default operations never run MD. The paired input check validates the five screening frames and 20 later configurations without importing OpenMM.

### AMOEBA benchmarks

| AMOEBA system | Atoms | Shared cutoff | PME → ESP mesh | PME (ms/step) | C⁵ ESP (ms/step) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Solvated protein (1EZG) | 34,255 | 0.70 nm | 224³ → 96³ | 17.846 | 3.753 | **4.76×** |
| Water | 171,840 | 0.90 nm | 294³ → 120³ | 79.274 | 17.409 | **4.55×** |

Each run used one NVIDIA H100 PCIe in mixed precision. Speedup is the ratio of mean times per complete MD step over five runs per method, with 5,000 timed steps per run. Both methods used the same cutoff within each row. OpenMM selected the PME grid at an input tolerance of 10⁻⁵. These are the timings in Figs. 2e and 6b of the paper. They used the [updated build](patches/timed-build/README.md), which has the kernels of the integrated solver. The packaged sources below hold the original builds, which are slower. [Timings of the integrated solver](https://github.com/LiangJiuyang/OpenMM-ESP/blob/main/docs/esp/PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp)

**Protein.** The 4.76× comparison uses a 2 fs outer step. Choosing the fastest tested cutoff for each method (0.90 nm for PME and 0.70 nm for ESP) gave **3.09×**. Accuracy was evaluated over the whole solution, including water and ions.

**Water.** This was the largest speedup in the C⁵ water series. Each step was 1 fs. Both methods met the 10⁻⁴ target for whole-system multipole forces and induced dipoles. Both exceeded it for total force.

The file `validation/system_times.csv` of the article lists every run. Use the cases `L1` (protein), `L1-pme0.9` (separate cutoffs) and `A-171k` (water). Divide the mean of `PME_ms` by the mean of `ESP_ms` within each case. The quick-start water profiles target a different box size. See Supplementary Section S7 of the paper for the protocols and accuracy checks.

**Original builds.** The data archives contain the timings of the original builds in `reproducibility/source_data/c5/timing_runs.csv`. Filter this file for `study=timing` and the same cases. It gives 2.92× for the protein, 2.14× with separate cutoffs and 2.64× for the water. The file `timing_metadata.csv` gives the grids, cutoffs and integration steps.

### Validation after recompilation

The H100 archive also holds separate validation runs with rebuilt programs and frozen settings. The paper does not report them.

In the AMOEBA reruns, all joint errors were below 10⁻⁴. With separate cutoffs the 35-frame run used one context per method. Compared with the archived two-context records A and D, each method exceeded the 10⁻⁶ reproducibility limit for all three outputs on frame 26 and for total force alone on frames 27–35. The same pattern occurred in the earlier single-context check. Total-force reproducibility between runs and the error of each run against a double-precision reference are different tests. At H-21k both methods met the atomic force and dipole criteria. Over the whole box of rigid waters, the additional molecular net-force error exceeded 10⁻⁴ in all five ESP frames and none of the five PME frames. The torque passed for both.

## Choose a source configuration

Use a new path for each output. Export a self-contained ZIP or generate individual source trees for CMake.

```sh
python3 esp.py export ../../ESP-POL-C5-code.zip
python3 esp.py sources amoeba ../../openmm-amoeba
python3 esp.py sources hippo ../../openmm-hippo
```

The Git checkout reuses identical files from the surrounding OpenMM source tree. `shared-openmm.txt` identifies these paths. Each shared file must match the pinned digest. The exported ZIP includes all required sources. It has no dependency on the Git checkout and excludes trajectory files, raw reference arrays and local untracked files.

| Name passed to `esp.py sources` | Use |
|---|---|
| `amoeba` | Both AMOEBA profiles, HIPPO C³ and the AMOEBA 1EZG experiment. Native PME remains selectable. |
| `hippo` | HIPPO C⁵ with Hermite interpolation and separate electrostatic and dispersion profiles. |
| `cutoffs` | AMOEBA seven-cutoff experiment, 0.60 to 1.20 nm. |
| `p4` | AMOEBA mixed-width tuning. Four-point assignment is confined to induced pairs. |
| `controls` | The seven implementation paths that the paper compares, including experimental PME variants. |

The updated timings in the paper used a later build, whose kernels are those of the integrated solver. [Two patches and the settings of these timings](patches/timed-build/README.md)

The packaged HIPPO sources keep the measured code. They are meant for the packaged runs in mixed precision with the supplied coefficient files and a cutoff of 0.7 nm. Without the coefficient files ESP uses a coarse order-five window. Well above 0.7 nm the neighbor list can grow in the first evaluation. The polarization field kernels receive its size only when they are created, so the induced dipoles then miss pairs. Use the integrated solver for other settings.

The exported `OpenMM/` holds the complete base implementation for AMOEBA. `variants/` contains just the changed files. `sources.json` lists every copy, omission and replacement. The key host and device code is under `plugins/amoeba/platforms/common/src/` and its `kernels/` directory in a generated tree. Historical C3 filenames and environment names are retained for ABI compatibility. The active C⁵ profile and spline are checked by the runtime readback. The N60 profile name records the fit. The run selects the grid separately.

## Build and check

After generating the two source trees above, use CMake, CTest and a C++17 compiler. The example builds the AMOEBA tree and checks host code in both trees. For the HIPPO Reference tests, replace `openmm-amoeba` and `build-amoeba` with `openmm-hippo` and `build-hippo` throughout the CMake and CTest commands.

```sh
cmake -S ../../openmm-amoeba -B ../../build-amoeba \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DOPENMM_BUILD_AMOEBA_PLUGIN=ON -DOPENMM_BUILD_EXAMPLES=OFF \
  -DOPENMM_BUILD_CUDA_LIB=OFF -DOPENMM_BUILD_COMMON=ON -DOPENMM_BUILD_OPENCL_LIB=OFF \
  -DOPENMM_BUILD_HIP_LIB=OFF -DOPENMM_BUILD_CPU_LIB=OFF \
  -DOPENMM_BUILD_PYTHON_WRAPPERS=OFF -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF
cmake --build ../../build-amoeba --parallel 4 --target \
  TestReferenceAmoebaMultipoleForce TestReferenceHippoNonbondedForce \
  TestReferenceAmoebaExtrapolatedPolarization TestReferenceAmoebaGeneralizedKirkwoodForce \
  TestReferenceAmoebaTorsionTorsionForce TestReferenceAmoebaVdwForce AmoebaCommonKernels
ctest --test-dir ../../build-amoeba --output-on-failure -R '^TestReference(Amoeba|Hippo)'
python3 tests/check_host.py ../../openmm-amoeba ../../openmm-hippo
```

The host check invokes OpenMM's kernel source encoder and a C++17 compiler in syntax-only mode. Reference tests and host checks do not exercise CUDA kernels. See [source provenance and test changes](PROVENANCE.md), including the original HIPPO derivative test discrepancy.

## Building the CUDA extensions

A Linux build host with the CUDA developer toolkit can build the plugins without an allocated GPU. The tested toolchain used GCC 13.3, CUDA 12.8, CMake 3.31, SWIG 4.0, Doxygen 1.13, Python 3.11, NumPy 2.2.4, Cython 3.0.11 and setuptools 76. Use an isolated Python environment with these build dependencies available and the development headers for the chosen interpreter. Configure your module environment before running the commands. Set `CUDA_HOME` to the toolkit root or pass `--cuda-home`. Include the toolkit libraries at runtime. Never add the stubs directory to the runtime library search path.

```sh
python3 esp.py build-cuda amoeba ../../check-amoeba --configure-only
# Optional four-point variant for the independent cutoff comparison
python3 esp.py build-cuda p4 ../../cuda/p4 --jobs 8
```

Each build creates a fresh installation prefix and records shared-library digests in `build-record.json`. The configure-only check leaves no prefix. The builder never uninstalls a Python package or writes into site-packages. Use a separate shell or subshell for each variant. In this example the selected prefix is the AMOEBA build.

```sh
prefix="$(cd ../../cuda/amoeba && pwd)"
export PYTHONPATH="$prefix/python"
export OPENMM_LIB_PATH="$prefix/lib"
export OPENMM_PLUGIN_DIR="$prefix/lib/plugins"
export LD_LIBRARY_PATH="$OPENMM_LIB_PATH:$OPENMM_PLUGIN_DIR:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 -c 'import openmm as mm; print(mm.__file__, mm.__version__)'
```

The installation test loads the bindings and the Reference platform. CUDA runtime compilation and numerical checks must be performed in a matching GPU environment. See [the input provenance](PROVENANCE.md) for the additional coefficient files and packaging patch.

## Rebuild figures and documents

```sh
python3 Article/check_results.py --controls --water
python3 Article/draw_md.py
python3 Article/draw_si.py
python3 Article/build_paper.py
```

`Article/REPRODUCIBILITY.md` has the panel index of the manuscript and the figures that each script draws. The scripts write editable SVG and vector PDF. `draw_md.py` needs the data archives. See `reproducibility/ANALYSIS_NOTES.md` for earlier figure numbering, and `reproducibility/Source_Data.xlsx` in the data archives for the original worksheets. Figure 2a,b uses `validation/results/`. The figure on the rebuilt programs uses `validation/h100/summary.json` of the H100 archive, copied to `Article/validation/h100.json`. LaTeX builds require pdfLaTeX. The code and data archives are sufficient for numerical verification without typesetting.

## Release regression checks

These commands analyze archived data on the CPU. Install the two data archives for the full set. The commands below never submit jobs or start a simulation.

| Command | Inputs and outputs |
|---|---|
| `python3 -m validation.evidence` | Three ratios of mean step times of the original builds with complete blocks omitted in turn, and both subsets of the 35 fixed-cutoff configurations. |
| `python3 -m validation.regression` | Audit the archived five pairs, input hashes, 18 contexts, nine arrays, ten endpoints and whole-system errors before and after timing. Add a directory argument to audit a completed fixed-cutoff replay. |
| `python3 -m validation.paired` | Verify the 25 coordinates preceding a fixed-cutoff replay. |
| `python3 -m validation.finalists` | Check archived control outputs A and D on 35 configurations against the two sets of saved references for each method. |
| `python3 -m validation.hippo` | Check five saved H-21k ESP outputs against R2 and the underlying reference provenance. The original PME vectors were unavailable. |
| `python3 -m validation.choices` | Recompute the four C³/C⁵ rows from vectors and check the calibration file fingerprints, builds and step counts. For a fresh set, use `--run-dir DIR` with `amoeba-C3`, `amoeba-C5`, `hippo-C3` and `hippo-C5` subdirectories created with `--check --steps 10`. |
| `python3 -m validation.rebuilt` | Verify the H100 supplement, reconstruct all ten paired timings and all errors of the rebuilt programs, check both H-21k force projections and compare against the article input if present. |

The frozen comparison at 0.90 nm uses five screening configurations, 20 later configurations and ten new timing endpoints. The variable-cutoff comparison uses five screening configurations, ten earlier validation configurations and 20 later ones. Their reference arrays and settings are different. Report each experiment separately.

## Optional hardware replay

The [replay guide](reproducibility/replay/README.md) describes Linux CUDA builds and the custom Python bindings. Use a separate installation prefix, environment and process for each model. A stock OpenMM wheel lacks the ESP extension. Run the offline checks first. Do not apply the historical patches a second time to a prepared tree. Use the matching `LD_LIBRARY_PATH` and Python environment, with one H100 PCIe visible. Use only a new output path.

Run the following commands inside an existing allocation. Create a new parent directory with `mkdir ../../replay` for the three outputs. All stages must inherit the same `ESP_POL_JOB_END` in absolute Unix seconds from the allocation. The value must leave over 90 seconds and at most one hour. The scheduler must impose the actual wall-time limit. A deadline check cannot interrupt a running CUDA kernel. Preserve a shutdown margin and skip stages that cannot finish in time. No automatic retries are included.

| Generated tree | In the matching environment, with its install prefix in `prefix` |
|---|---|
| `amoeba` | `python3 -m validation.paired --prefix "$prefix" --run-cuda ../../replay/paired` |
| `p4` | `python3 -m validation.finalists --prefix "$prefix" --run-cuda ../../replay/finalists` |
| `hippo` | `python3 -m validation.hippo --prefix "$prefix" --run-cuda ../../replay/hippo` |

Each timing includes 1,000 warm-up steps and 5,000 measured 1 fs steps. The first stage uses the two double-precision references on the same GPU and five timing pairs. The second runs three pairs with the original relative block order, omitting all other candidates. It checks new vectors against saved references at the corresponding cutoff and at 1.20 nm. The third uses two pairs in opposite order in fresh processes. Its archived reference is R2. The first two stages flag relative shifts over 5% from the original throughput ratios for review. Preserve all valid results, even if the ranking changes. This engineering flag does not represent a confidence interval. The HIPPO check has no speed threshold.

Each stage writes `report.json` only after its checks complete. Keep partial logs from a failed stage separate. Once all three stages finish, run `python3 -m validation.rebuilt --run-dir ../../replay --json ../../replay/summary.json` on the CPU. The original article data remain unchanged. This comparison expects the same protocols and source wrappers. The preserved driver in `validation/protocol/` authenticates the original experiment. The supplied batch record describes that earlier environment and does not install the software.

## Citation and licensing

Please cite *ESP-POL for OpenMM* using [CITATION.cff](CITATION.cff) and include the tag or commit used for your calculations.

[LICENSE](LICENSE) identifies the original tools and guides covered by [Apache 2.0](LICENSES/Apache-2.0.txt). OpenMM, its variants and patches retain their component licenses, including MIT and LGPL. See [NOTICE](NOTICE), [OpenMM licenses](OpenMM/docs-source/licenses/Licenses.txt) and [source provenance](PROVENANCE.md#notices).

The exported ZIP includes the source code, verification tables, citation file, notices and license texts. It omits compiled libraries, the manuscript and companion data archives. The Apache grant excludes the manuscript, figures, coefficient profiles and research data.
