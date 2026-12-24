# Settings of the updated timings

The paper times AMOEBA and HIPPO water with an updated build of the fork. That build read the window and the split from coefficient files. The [integrated solver](https://github.com/LiangJiuyang/OpenMM-ESP/blob/main/docs/esp/INTEGRATED.md) has the same kernels, but it reads coefficient files only for C³ ESP of HIPPO. The two patches here add the missing file readers. With them, commit `b993c20` of the integrated solver runs every ESP setting of the updated timings. Later versions include the C⁵ functions for HIPPO as `HippoNonbondedForce.ESPC5Kernel` and do not need a patch for them.

The patches change the solver in the root of this repository. They have nothing to do with the packaged sources in `esp-pol-c5/OpenMM` and `esp-pol-c5/variants`, which hold the original builds of the paper.

| Patch | What it adds |
|---|---|
| `amoeba-profiles.patch` | AMOEBA reads one of the four profiles below for `ESPKernel`. The built-in `ESPKernel` and `ESPC5Kernel` are unchanged when no profile is set. |
| `hippo-c5-profiles.patch` | The HIPPO file readers accept the C⁵ Coulomb and dispersion profiles. |

## Apply and build

Run these commands in a new directory. The patches apply to the solver sources of commit `b993c20`.

```sh
git clone https://github.com/LiangJiuyang/OpenMM-ESP.git openmm-timed
cd openmm-timed
git checkout b993c20
git apply esp-pol-c5/patches/timed-build/amoeba-profiles.patch
git apply esp-pol-c5/patches/timed-build/hippo-c5-profiles.patch
```

Then follow [Build and test](https://github.com/LiangJiuyang/OpenMM-ESP/blob/main/docs/esp/INTEGRATED.md#build-and-test) from the `cmake` command on. Use a separate Python environment for this build.

## Run AMOEBA

Set two environment variables before you create the `Context`. The solver reads them for every AMOEBA force with `ESPKernel`.

```python
import os
import openmm as mm

profiles = 'esp-pol-c5/reproducibility/source_data/c5'
os.environ['OPENMM_AMOEBA_ESP_C3_COEFFICIENTS'] = f'{profiles}/profiles/A21_C5_C5_P5_N60.profile'
os.environ['OPENMM_AMOEBA_ESP_C3_GRID'] = '60'
# force is the AmoebaMultipoleForce of a periodic system
force.setReciprocalSpaceKernelType(mm.AmoebaMultipoleForce.ESPKernel)
force.setCutoffDistance(0.9)
force.setEwaldErrorTolerance(1e-5)
force.setMutualInducedTargetEpsilon(1e-6)  # in debye: 1e-6 for water, 1e-5 for the protein
```

`C3` in the names of the variables is historical. They accept C³ and C⁵ files. The solver requires mutual polarization, mixed precision, one device, a cutoff from 0.5 to 1.2 nm and an Ewald error tolerance of 1e-5. The mesh is cubic. The solver stops if the mesh is too coarse for the profile or not a legal FFT size. After a successful start it prints one line that begins with `AMOEBA_ESP_C3_CONFIG`. This line gives the profile, its fingerprint, the mesh and the cutoff that are in use.

| Profile, relative to `esp-pol-c5/` | Split | Window | Used for |
|---|---|---|---|
| `reproducibility/source_data/c5/profiles/A21_C5_C5_P5_N60.profile` | C⁵ | C⁵ | All AMOEBA boxes at the working points, the scan of meshes at 0.90 nm, both cutoff scans |
| `reproducibility/source_data/c5/joint/charge.profile` | C⁵ | C⁵ | Both cutoff scans |
| `reproducibility/source_data/c5/joint/charge_c3.profile` | C³ | C⁵ | Comparison of C³ and C⁵ |
| `../wrappers/python/openmm/app/hippo_esp_presets/coulomb-H21-P5.txt` | C³ | C³ | Comparison of C³ and C⁵ |

| System | Atoms | Cutoff (nm) | ESP mesh |
|---|---:|---:|---:|
| Water (A-2k) | 2,685 | 0.90 | 32³ |
| Water (A-21k) | 21,480 | 0.90 | 60³, and 40³ to 80³ in the mesh scan |
| Protein in water (L1) | 34,255 | 0.70 and 0.90 | 96³ and 72³ |
| Water (A-171k) | 171,840 | 0.90 | 120³ |
| Water, eight copies of A-171k | 1,374,720 | 0.90 | 240³ |
| Water, 64 copies of A-171k | 10,997,760 | 0.90 | 480³ |

The cutoff scans used A-21k. The first covers seven cutoffs from 0.60 to 1.20 nm with the two C⁵ profiles. The second covers 0.60 to 0.90 nm with all four profiles. The paper lists the mesh of each selected point.

## Run HIPPO

HIPPO needs a profile for each channel. The cutoff is 0.7 nm, the tolerance is 10⁻⁵ and the precision is mixed.

```python
os.environ['OPENMM_HIPPO_C3_COEFFICIENTS'] = f'{profiles}/profiles/H21-C5-N90-C12.024-Q32-W14.profile'
os.environ['OPENMM_HIPPO_C3_GRID'] = '90'
os.environ['OPENMM_HIPPO_C3_NEAR_MODE'] = 'table'
os.environ['OPENMM_HIPPO_D6_C3_COEFFICIENTS'] = f'{profiles}/profiles/H21-C5-D6-N42-cs11.5-B96.profile'
os.environ['OPENMM_HIPPO_D6_C3_EVALUATOR'] = 'hermite'
# force is the HippoNonbondedForce of a periodic system
force.setReciprocalSpaceKernelType(mm.HippoNonbondedForce.ESPKernel)
force.setESPParameters(5, 0, 0, 0)
force.setEwaldErrorTolerance(1e-5)
```

| Atoms | Coulomb mesh | Coulomb profile | Dispersion mesh | Dispersion profile |
|---:|---:|---|---:|---|
| 21,480 | 90³ | `profiles/H21-C5-N90-C12.024-Q32-W14.profile` | 42³ | `profiles/H21-C5-D6-N42-cs11.5-B96.profile` |
| 171,840 | 180³ | `h171_static/H171-C5-N180-C12.024-Q32-W14.profile` | 84³ | `h171_static/H171-C5-D6-N84-cs11.5-B96.profile` |
| 1,374,720 | 360³ | `h171_static/H1375-C5-N360-C12.024-Q32-W14.profile` | 168³ | `h171_static/H1375-C5-D6-N168-cs11.5-B96.profile` |

The paths are relative to `esp-pol-c5/reproducibility/source_data/c5/`. Set `OPENMM_HIPPO_REPORT` to `1` to print the settings in use. The two lines begin with `HIPPO_C3_CONFIG` and `HIPPO_D6_C3_CONFIG`.

For PME, unset all these variables and select `PMEKernel`. The paper timed PME in the same build.

## Checks against the timed build

The timed build and the patched solver ran on one H100 PCIe in mixed precision. The errors are the largest relative RMS values over five configurations, in units of 10⁻⁵, against double-precision PME at the same cutoff. The first number is the multipole force for AMOEBA and the nonbonded force for HIPPO. The second is the induced dipoles. The step times are means of three runs per build with 3,000 steps each, in alternating order.

| Water, 21,480 atoms | Errors, timed build | Errors, patched solver | Timed build (ms/step) | Patched solver (ms/step) |
|---|---:|---:|---:|---:|
| AMOEBA ESP, `A21_C5_C5_P5_N60.profile`, 0.90 nm, 60³ | 2.10 / 2.35 | 2.10 / 2.35 | 2.829 | 2.826 |
| AMOEBA ESP, `A21_C5_C5_P5_N60.profile`, 0.90 nm, 80³ | 1.07 / 1.21 | 1.07 / 1.21 | 3.166 | 3.148 |
| AMOEBA ESP, `charge.profile`, 0.60 nm, 90³ | 8.00 / 6.56 | 8.00 / 6.56 | 2.759 | 2.763 |
| AMOEBA ESP, `charge_c3.profile`, 0.60 nm, 90³ | 8.04 / 6.19 | 8.04 / 6.19 | — | — |
| AMOEBA ESP, `coulomb-H21-P5.txt`, 0.60 nm, 70³ | 8.51 / 8.27 | 8.51 / 8.27 | 2.081 | 2.083 |
| AMOEBA PME, 0.90 nm, 147³ | 1.07 / 1.30 | 1.07 / 1.30 | 7.587 | 7.588 |
| HIPPO ESP, 0.70 nm, 90³ and 42³ | 7.33 / 1.36 | 7.33 / 1.36 | 1.125 | 1.124 |
| HIPPO PME, 0.70 nm, 192³ and 96³ | 5.43 / 1.52 | 5.43 / 1.52 | 1.952 | 1.952 |

For AMOEBA we also compared the forces and dipoles of the two builds with each other, including the first profile at 1.10 nm with 45³ and at 1.20 nm with 40³. They differed by at most 2.8 × 10⁻⁷. Two runs of the timed build differed by up to 3.1 × 10⁻⁷. The errors of HIPPO with the timed build come from an earlier run.

The other boxes in the tables above were not repeated with the patched solver.

