# Replaying water and a protein solution

Run from this directory after unpacking the code and data. The default audit and all plots use saved data and require only a CPU. Simulation replay is optional. It needs an OpenMM fork with the reciprocal-kernel bindings, a Linux CUDA build, an NVIDIA GPU with sufficient memory, and a separate Python environment for each build. The source overlays and archived results were checked offline. The seven-cutoff study adds a separate, measured GPU comparison. A portable replay is provided below.

## Prepare the sources

Run these commands from this directory after extracting both code and data.
The package root contains the prepared AMOEBA implementation. The offline
builder adds the appropriate changes for each dedicated experiment. Source
provenance, test corrections and the HIPPO serialization patch are covered
in the top-level README. The historical H21 and Hlarge native harnesses are
archival excerpts. Their external measured_objective.hpp was not archived.
Use query.py with the OpenMM plugin for portable static checks.

```sh
set -eu
K=$(pwd)
D=$(mktemp -d)
python3 ../../esp.py sources amoeba "$D/A"
python3 ../../esp.py sources hippo "$D/H"
python3 check.py --tree "$D/A"
```

## Build and run

The current package supplies an isolated installer. From the code root, use `python3 esp.py build-cuda amoeba /absolute/path/to/new-prefix` or select the hippo model. See the top-level README for prerequisites. Use a new prefix for each model. Return to this replay directory with `MODEL=A` or `MODEL=H`, `prefix` set to the matching installation, and `D` set to the temporary output directory. The following commands launch new measurements only in a CUDA environment. For the smaller locked comparisons, follow the separate hardware regression instructions in the top-level README.

```sh
export PYTHONPATH="$prefix/python"
export OPENMM_LIB_PATH="$prefix/lib"
export OPENMM_PLUGIN_DIR="$prefix/lib/plugins"
export LD_LIBRARY_PATH="$OPENMM_LIB_PATH:$OPENMM_PLUGIN_DIR:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
case "$MODEL" in
  A) keys="Aref A45 A63 A84 A112 A147 A256 A40 A48 A54 A60 A64 A72 A80" ;;
  H) keys="Hpme Hesp" ;;
esac
for key in $keys
do
  python3 query.py "$key" "$D/outputs"
done
python3 check.py --compare "$D/outputs"
```

Each call to query.py checks the selected kernel, the SHA-256 of the input profiles and the actual electrostatic grid from the context before measurement. For HIPPO it also checks the dispersion grid. The AMOEBA ESP plugin must emit one configuration record matching the profile fingerprint, near-table fingerprint, readback flags, cutoff and mesh. The one-process command captures the native diagnostic during context creation, echoes it to standard error and prints a REPLAY_CONFIGURATION record with the SHA-256 of the mapped CUDA plugin and inputs. The HIPPO profile hashes identify the files passed in. The script does not check all internal HIPPO buffers. Save the standard streams with new results.

Use `python3 test_receipt.py` here for offline tests with a saved AMOEBA log and simulated context replies. They do not exercise a CUDA device. The original static and timing records for A80 and A147 are linked by `python3 ../run_linkage.py`.

Aref uses double PME and the baseline solver tolerance. The five coordinates and cells are slices 15–19 of the archived snapshots. All thirteen candidates use mixed precision. A45 through A256 in the first group correspond to the six PME inputs. A40 through A80 in the second group use the ESP profile. The numeric suffix is the grid width. For just the two highlighted comparisons, use Aref A84 A112 A54 A147 A72 A80. The direct induced dipoles come from getInducedDipoles after the total and isolated force queries. This exports new vectors for comparison to the saved per-frame reductions. The original AMOEBA output vectors were temporary. The A-21k archive also includes the 15 box lengths used in calibration. HIPPO coordinates and cells are read from esp.bin. The comparison uses the independent R2 arrays. The replay uses the HIPPO ESP build for both arms, allowing a same-environment check. The archived production PME comparison used its own build and environment.

For a new fixed-volume, 1 fs, complete-step timing with 1,000 warm-up steps and a synchronized 5,000-step measurement, run `python3 query.py Hesp "$D/outputs" --timing` in the H environment, then repeat with Hpme. Use any of the thirteen candidate keys in the A environment. Run each in its own process. These are new checks with a compact Python driver. Timing, launch order and the separate native HIPPO executables of the original study are documented in the recorded inputs. GPU builds, installed versions and device assignment can affect results. The comparison prints differences and never replaces archived data.

## Checking the A-21k ordering in the original five-frame screen

Use `python3 check.py` for the archived comparison. It reports the dominant output, the joint error and the signed difference between A80 and A147 on each frame, labelled archive. The larger of the multipole force and direct dipole relative RMS errors is the joint error. Duplicated or missing archive frame indices fail the test. The two joint errors on a frame must use the same reference.

For optional replay, `python3 check.py --compare "$D/outputs"` with Aref.npz, A80.npz and A147.npz also prints the replay differences and their changes from the saved differences. Use the three outputs of the same replay with the fixed frame order 15–19 in A21/frames.npz. The output arrays use that order and carry no frame identifiers. Do not mix directories, reorder the rows or infer frame identities from a match in shape.

The ordering is reproduced only if J80 minus J147 is strictly negative on every frame. A tie does not pass. The dominant output can change independently. The archive gives dipole errors for both methods on every frame. This check concerns the ordering alone. It does not establish bitwise equality or test timing. Only one archived A80 scalar result per frame is available. The saved error bounds describe reference refinement only.

## Whole-solution test for 1EZG

In the A environment use the same K and D as above. The 0.7 nm System and a one-line difference file reconstruct the two archived Systems. The difference changes the cutoff and XML serialization version. Each branch then selects the reciprocal kernel explicitly. The test checks both System digests, the State and frame input digests and the partition of the 34,255 particle indices. The five saved coordinates and periodic vectors, including the group indices, are in L1/frames.npz. Indices are zero-based.

```sh
for key in L07ref L07PME L07ESP L09ref L09PME L09ESP
do
  python3 query.py "$key" "$D/outputs"
done
python3 check.py --compare "$D/outputs"
```

The solution replay supports static evaluations only. Each cutoff uses its own baseline reference with Ewald tolerance 1e-7 and mutual tolerance 1e-8. Candidate Systems use the production mutual tolerance of 1e-5. The largest double-precision grid for this example is 672 cubed and requires substantial device memory. The comparison reports the whole-solution and group vector norms for each method and changes relative to the archived frame reductions.

## Seven-cutoff A-21k study

The default check is CPU only. It verifies the inputs against the measured run. To confirm both guard edits on a clean copy of the A tree that already passed check.py, use the following commands before compiling. The second command edits only the copy. The old tree must stay unchanged.

```sh
python3 cutoffs.py --tree "$D/A"
cp -R "$D/A" "$D/A7"
python3 cutoffs.py --tree "$D/A7" --apply
```

Build this tree from the code root with `python3 esp.py build-cuda cutoffs /absolute/path/to/a7-prefix`. Set the environment variables above for this prefix. Instead of the loop over example keys, select a replay below. These commands use a CUDA device and create separate results in new directories. The reference for 0.6 nm uses a 672³ grid. Plan for the device memory and running time of the requested stage.

```sh
python3 cutoffs.py --repeat initial --out "$D/recheck-initial"
python3 cutoffs.py --repeat held-out --out "$D/recheck-new"
python3 cutoffs.py --repeat timing --out "$D/recheck-timing"
```

The first two commands recompute the seven double-precision references and the mixed-precision outputs on the five initial or ten validation configurations. Each reports deviations from the stored reductions. The timing option replays the 42 formal measurements in their recorded order, keeping the same 14 selected settings. To examine the original pilot selection, random orders and trajectory generator, see ../source_data/c5/seven/rc7.py. Its batch files and build driver record the original environment. They depend on the preparatory directories at the original site. The portable wrapper above adapts the measurement functions to the distributed XML, frames and profile. It neither submits jobs nor modifies archived data. GPU timings can change on another machine.

## Joint search in A-21k water

Use a clean copy of the original A tree. The second plugin branches from that tree. A7 already contains a different edit to the accepted cutoffs. The default check below and the source edits use the CPU only. The script verifies the hashes of the two new headers, both split profiles and the plugin sources.

```sh
python3 joint_tuning_gpu.py
python3 joint_tuning_gpu.py --tree "$D/A"
cp -R "$D/A" "$D/A4"
python3 joint_tuning_gpu.py --tree "$D/A4" --apply
```

Build this tree from the code root with `python3 esp.py build-cuda p4 /absolute/path/to/a4-prefix`. Set the environment variables above for this prefix. Each optional command below needs the compiled CUDA plugin and its OpenMM Python package. Use a different output directory for each command. The screening calculation includes a double-precision PME grid of 720³.

```sh
python3 joint_tuning_gpu.py --repeat gradients --out "$D/a4-gradients"
python3 joint_tuning_gpu.py --repeat initial --out "$D/a4-screen"
python3 joint_tuning_gpu.py --repeat timing --out "$D/a4-times"
python3 joint_tuning_gpu.py --repeat profile --out "$D/a4-profile"
python3 joint_tuning_gpu.py --repeat holdout --out "$D/a4-check"
python3 joint_tuning_gpu.py --repeat trajectories --out "$D/a4-nve"
```

The first mode checks directional energy derivatives and four-point reciprocity. The initial mode tests the original 64 settings on all 15 configurations. Timing and profiling follow the recorded order of the selected settings, using separate contexts. The holdout mode evaluates both selections on the 20 stored configurations. The trajectories mode uses the initial positions and velocities in the two start files. Numerical differences can accumulate during integration. The distributed coordinates allow a comparison at identical positions independently of this divergence. For the original short timings, selection and randomization see ../source_data/c5/joint/joint.py. That driver records the original batch environment. Use the wrapper here for a portable replay.

## Seven implementations with fixed parameters

Run the following in the replay directory. The offline command checks the implementation records and coordinates. The tree input must already have the six edits from joint_tuning_gpu.py. Use a fresh copy for the two additional edits.

```sh
python3 controls_gpu.py
python3 controls_gpu.py --tree "$D/A4"
cp -R "$D/A4" "$D/A5"
python3 controls_gpu.py --tree "$D/A5" --apply
```

### Static evaluations with one or two contexts

The numerical checks below use the archived results and need no GPU.

```sh
python3 ../context_bounds.py
python3 ../precision_checks.py
python3 ../replay_diagnostics.py
python3 ../replay_devices.py
```

The first script uses the recorded distances to the earlier search output for the original PME path A and the selected four-point ESP path D. The complete vectors from both orders are distributed only for the five-point ESP path C. The second script reconstructs C and checks its digest. The third compares the earlier records for A and D with both split repeats. The files `failed.jsonl`, `failed2.jsonl` and `measurements.jsonl` in `../source_data/c5/controls/` contain the single-context attempt, the first split attempt and the completed split run, in that order.

The fourth script checks all three job identities against the records and compares static errors with the original search. Each job, including the original search, used a different H100 PCIe. Context history and hardware varied together. The same two reference vectors per method and frame were used throughout. Only the completed check contributed timings to Fig. 6.

For optional CUDA replay, build this tree from the code root with `python3 esp.py build-cuda controls /absolute/path/to/a5-prefix`. Set the environment variables above for this prefix. Each mode needs a fresh output directory. Both static modes use the same 35 stored configurations in order and run no integration steps.

```sh
python3 controls_gpu.py --repeat single --out "$D/a5-single"
python3 controls_gpu.py --repeat check --out "$D/a5-check"
```

The single mode calls the archived `attempt1.evaluate` with one context per path. The check mode calls `controls.evaluate`, which creates a fresh context before configuration 16. The wrapper supplies the saved reference arrays directly. It runs the static functions without the cluster-specific setup and timing branches in the archived drivers.

Read `measurements.jsonl` in each output directory. Within each `regression` row, `passes` is the joint accuracy decision at 1e-4. The separate `previous` comparison for A and D uses 1e-6 relative to earlier GPU outputs on configurations 16–35. The combined `ok` also requires the energy derivative check. The original single run passed the joint test but missed the additional comparison for A and D. The portable wrapper has been checked offline. A different GPU installation may give different results.

A `static_replay` row contains `against_split`, the norm of each replayed vector minus the archived split output, divided by the norm of that archived output. For C the single mode also gives `against_single` with the one-context archive as reference. These arrays have 35 rows in input order and columns for multipole force, induced dipoles and total force. Row 26 is array index 25. These comparisons test stored positions, not time integration.

### Timing and profiling

The following optional modes repeat the five timing blocks and profile 32 static configurations after 100 warm-up evaluations, respectively.

```sh
python3 controls_gpu.py --repeat timing --out "$D/a5-timing"
python3 controls_gpu.py --repeat profile --out "$D/a5-profile"
```

These commands require the new library to be loaded. The driver checks the runtime layout reports for each path. None of these modes generates validation trajectories. The cluster submission and build drivers in source_data/c5/controls are records of the original environment. For a portable replay, use the commands above.
