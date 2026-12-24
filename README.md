<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/esp/images/logo-dark.svg">
    <img src="docs/esp/images/logo-light.svg" alt="OpenMM-ESP: polarizable molecular dynamics on GPUs" width="520">
  </picture>
</p>

<h1 align="center">Fast Ewald summation with prolates for OpenMM</h1>

<p align="center">
  <a href="#performance">Performance</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/esp/INTEGRATED.md">User guide</a> &nbsp;·&nbsp;
  <a href="docs/esp/PERFORMANCE_BENCHMARKS.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

OpenMM-ESP is a fork of OpenMM 8.5 with CUDA solvers for periodic molecular dynamics (MD) simulations. It supports the polarizable force fields **AMOEBA** and **HIPPO** and **fixed-charge** force fields. The solvers use Ewald summation with prolates (ESP). This method uses prolate spheroidal wave functions to split long-range interactions between direct space and a Fourier mesh. At equal cutoff and force accuracy, its electrostatic mesh is much coarser than that of particle mesh Ewald (PME). For 171,840 atoms of AMOEBA water at a cutoff of 0.7&nbsp;nm, PME uses 288³ mesh points. ESP uses 160³ points with `ESPC5Kernel` and 80³ points with `ESPKernel`.

- **Performance.** For AMOEBA, a full MD step is 3.4–8.4× faster with C⁵ ESP and 4.0–12.0× faster with the kernel `ESPKernel` than with the PME of OpenMM 8.5.0. For HIPPO it is 1.9–2.7× faster with C³ ESP. At a [shorter cutoff of 0.55&nbsp;nm](#hippo-at-a-shorter-cutoff) C³ ESP is 2.2–3.2× faster than this PME at 0.7&nbsp;nm. C⁵ ESP matches the force accuracy of this PME for AMOEBA. `ESPKernel` for AMOEBA and C³ ESP for HIPPO have smaller force errors than this PME. For HIPPO the force error of C⁵ ESP is one fifth of that of C³ ESP. C⁵ ESP for HIPPO is 1.6–2.2× faster than the PME of OpenMM 8.5.0 and has one thirteenth of its force error. At a HIPPO force error below 10⁻⁴, C⁵ ESP is 1.4–3.3× faster than the PME of this fork. The superscript is the number of [continuous derivatives](#available-kernels) of the splitting function and the spreading window.
- **System size.** AMOEBA water with 11&nbsp;million atoms was simulated on a single H100&nbsp;PCIe GPU.
- **Interactions.** ESP applies to fixed charges, permanent multipoles, induced dipoles and the r⁻⁶ dispersion of HIPPO and Lennard-Jones PME (LJPME). Triclinic cells are supported.
- **Interface.** ESP is an option of the standard OpenMM force classes. PME remains the default.

## Performance

<p align="center">
  <img src="docs/esp/images/systems.png" alt="Two of the benchmark systems: a solvated protein with 34,255 atoms and a box of water with 171,840 atoms" width="100%">
</p>

All runs used mixed precision on one NVIDIA GPU. The tables give the mean wall time per complete MD step. A step includes all forces and the integration. It is 1&nbsp;fs for water. For the protein it is the 2&nbsp;fs outer step of a multiple time step integrator. The speedup is the time of PME divided by the time of ESP. RTX PRO 6000 denotes the RTX PRO 6000 Blackwell Server Edition.

### Equal accuracy

The table compares ESP with the PME of the official release OpenMM 8.5.0 and with the PME of this fork. The Ewald error tolerance of PME was selected from the measured errors given below the table. Each time is the mean of five runs. The electrostatic cutoff is 0.7&nbsp;nm, the default Ewald cutoff of Tinker. AMOEBA was timed with C⁵ ESP and with `ESPKernel`. HIPPO was timed with C³ ESP and with C⁵ ESP. The C³ runs used the default preset of the function `create_hippo_esp_context`. A preset is a predefined set of ESP parameters. The [quick start](#quick-start) gives the code for each case.

<table>
  <thead>
    <tr><th rowspan="2" align="left">Force<br>field</th><th rowspan="2" align="left">System</th><th rowspan="2" align="left">GPU</th><th colspan="3">Time per step (ms)</th><th colspan="2">Speedup of ESP over</th></tr>
    <tr><th align="right">PME<br>OpenMM<br>8.5.0</th><th align="right">PME<br>this<br>fork</th><th align="right">ESP<br>this<br>fork</th><th align="right">PME<br>OpenMM<br>8.5.0</th><th align="right">PME<br>this<br>fork</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="6">AMOEBA<br>C⁵&nbsp;ESP</td><td rowspan="3">Solvated&nbsp;protein<br>34,255&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">7.02</td><td align="right">5.43</td><td align="right">1.98</td><td align="right"><b>3.5×</b></td><td align="right">2.7×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">13.80</td><td align="right">10.75</td><td align="right">3.80</td><td align="right"><b>3.6×</b></td><td align="right">2.8×</td></tr>
    <tr><td>L40S</td><td align="right">9.90</td><td align="right">8.07</td><td align="right">2.53</td><td align="right"><b>3.9×</b></td><td align="right">3.2×</td></tr>
    <tr><td rowspan="3">Water<br>171,840&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">52.12</td><td align="right">44.84</td><td align="right">9.69</td><td align="right"><b>5.4×</b></td><td align="right">4.6×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">57.92</td><td align="right">47.33</td><td align="right">17.27</td><td align="right"><b>3.4×</b></td><td align="right">2.7×</td></tr>
    <tr><td>L40S</td><td align="right">109.36</td><td align="right">101.93</td><td align="right">13.00</td><td align="right"><b>8.4×</b></td><td align="right">7.8×</td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="6">AMOEBA<br><code>ESPKernel</code></td><td rowspan="3">Solvated&nbsp;protein<br>34,255&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">7.02</td><td align="right">5.43</td><td align="right">1.75</td><td align="right"><b>4.0×</b></td><td align="right">3.1×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">13.80</td><td align="right">10.75</td><td align="right">3.26</td><td align="right"><b>4.2×</b></td><td align="right">3.3×</td></tr>
    <tr><td>L40S</td><td align="right">9.90</td><td align="right">8.07</td><td align="right">2.10</td><td align="right"><b>4.7×</b></td><td align="right">3.8×</td></tr>
    <tr><td rowspan="3">Water<br>171,840&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">52.12</td><td align="right">44.84</td><td align="right">6.60</td><td align="right"><b>7.9×</b></td><td align="right">6.8×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">57.92</td><td align="right">47.33</td><td align="right">12.53</td><td align="right"><b>4.6×</b></td><td align="right">3.8×</td></tr>
    <tr><td>L40S</td><td align="right">109.36</td><td align="right">101.93</td><td align="right">9.08</td><td align="right"><b>12.0×</b></td><td align="right">11.2×</td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="6">HIPPO<br>C³&nbsp;ESP</td><td rowspan="3">Water<br>21,480&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">1.09</td><td align="right">0.69</td><td align="right">0.57</td><td align="right"><b>1.9×</b></td><td align="right">1.2×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">2.39</td><td align="right">1.14</td><td align="right">0.88</td><td align="right"><b>2.7×</b></td><td align="right">1.3×</td></tr>
    <tr><td>L40S</td><td align="right">1.41</td><td align="right">0.85</td><td align="right">0.59</td><td align="right"><b>2.4×</b></td><td align="right">1.5×</td></tr>
    <tr><td rowspan="3">Water<br>171,840&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">5.40</td><td align="right">3.78</td><td align="right">2.49</td><td align="right"><b>2.2×</b></td><td align="right">1.5×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">10.56</td><td align="right">6.42</td><td align="right">4.54</td><td align="right"><b>2.3×</b></td><td align="right">1.4×</td></tr>
    <tr><td>L40S</td><td align="right">7.09</td><td align="right">5.23</td><td align="right">3.25</td><td align="right"><b>2.2×</b></td><td align="right">1.6×</td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="6">HIPPO<br>C⁵&nbsp;ESP</td><td rowspan="3">Water<br>21,480&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">1.09</td><td align="right">0.90</td><td align="right">0.64</td><td align="right">1.7×<sup>a</sup></td><td align="right"><b>1.4×</b></td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">2.39</td><td align="right">1.54</td><td align="right">1.10</td><td align="right">2.2×<sup>a</sup></td><td align="right"><b>1.4×</b></td></tr>
    <tr><td>L40S</td><td align="right">1.41</td><td align="right">1.12</td><td align="right">0.74</td><td align="right">1.9×<sup>a</sup></td><td align="right"><b>1.5×</b></td></tr>
    <tr><td rowspan="3">Water<br>171,840&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">5.40</td><td align="right">6.47</td><td align="right">3.41</td><td align="right">1.6×<sup>a</sup></td><td align="right"><b>1.9×</b></td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">10.56</td><td align="right">10.91</td><td align="right">6.21</td><td align="right">1.7×<sup>a</sup></td><td align="right"><b>1.8×</b></td></tr>
    <tr><td>L40S</td><td align="right">7.09</td><td align="right">14.65</td><td align="right">4.41</td><td align="right">1.6×<sup>a</sup></td><td align="right"><b>3.3×</b></td></tr>
  </tbody>
</table>

<sup>a</sup> The force error of C⁵ ESP is one thirteenth of that of the PME of OpenMM 8.5.0.

The errors in this section are relative root-mean-square (RMS) errors. A relative RMS error is the RMS deviation from the reference divided by the RMS of the reference. Both are taken over all atoms of the system. The reference is converged PME in double precision. For AMOEBA the relative error of the multipole forces is about 4&nbsp;×&nbsp;10⁻⁵ with PME and C⁵ ESP. With `ESPKernel` it is 2.5–2.6&nbsp;×&nbsp;10⁻⁵. In the C³ rows for HIPPO the relative force error is 3.2–3.7&nbsp;×&nbsp;10⁻⁴ in this fork and 9.7–9.8&nbsp;×&nbsp;10⁻⁴ in OpenMM 8.5.0. In the C⁵ rows for HIPPO it is below 10⁻⁴ in this fork. In mixed precision, OpenMM 8.5.0 evaluates the HIPPO damping functions in single precision. The resulting rounding errors keep the HIPPO force error of this release above 8.5&nbsp;×&nbsp;10⁻⁴ at every tested tolerance. This release therefore does not reach the accuracy of C⁵ ESP for HIPPO. For this release the C³ and C⁵ rows for HIPPO list the same runs.

<details>
<summary><b>Tolerances, errors and settings</b></summary>

<br>

The table gives the tolerances and errors of the runs above. Ranges span the two systems of each force field.

<table>
  <thead>
    <tr><th align="left">Force field</th><th align="left">Method</th><th align="right">Ewald error<br>tolerance</th><th align="right">Relative RMS<br>force error</th><th align="right">Relative RMS<br>induced-dipole error</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="4">AMOEBA</td><td>PME, OpenMM 8.5.0</td><td align="right">3&nbsp;×&nbsp;10⁻⁵</td><td align="right">3.85–4.12&nbsp;×&nbsp;10⁻⁵</td><td align="right">4.91–4.97&nbsp;×&nbsp;10⁻⁵</td></tr>
    <tr><td>PME, this fork</td><td align="right">3&nbsp;×&nbsp;10⁻⁵</td><td align="right">3.85–4.12&nbsp;×&nbsp;10⁻⁵</td><td align="right">4.91–4.97&nbsp;×&nbsp;10⁻⁵</td></tr>
    <tr><td>C⁵ ESP</td><td align="right">10⁻⁵</td><td align="right">3.82–4.28&nbsp;×&nbsp;10⁻⁵</td><td align="right">4.15–4.20&nbsp;×&nbsp;10⁻⁵</td></tr>
    <tr><td><code>ESPKernel</code></td><td align="right">10⁻⁵</td><td align="right">2.51–2.62&nbsp;×&nbsp;10⁻⁵</td><td align="right">2.29–2.67&nbsp;×&nbsp;10⁻⁵</td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="5">HIPPO</td><td>PME, OpenMM 8.5.0</td><td align="right">2&nbsp;×&nbsp;10⁻⁴</td><td align="right">9.74–9.83&nbsp;×&nbsp;10⁻⁴</td><td align="right">3.16–3.21&nbsp;×&nbsp;10⁻⁴</td></tr>
    <tr><td>PME, this fork</td><td align="right">1.3–1.5&nbsp;×&nbsp;10⁻⁴</td><td align="right">3.21–3.57&nbsp;×&nbsp;10⁻⁴</td><td align="right">1.39–1.56&nbsp;×&nbsp;10⁻⁴</td></tr>
    <tr><td>C³ ESP, default preset</td><td align="right">10⁻⁵</td><td align="right">3.67&nbsp;×&nbsp;10⁻⁴</td><td align="right">1.37&nbsp;×&nbsp;10⁻⁴</td></tr>
    <tr><td>PME, this fork</td><td align="right">2.8&nbsp;×&nbsp;10⁻⁵</td><td align="right">9.54–9.55&nbsp;×&nbsp;10⁻⁵</td><td align="right">3.43–3.45&nbsp;×&nbsp;10⁻⁵</td></tr>
    <tr><td>C⁵ ESP</td><td align="right">10⁻⁵</td><td align="right">7.38–7.48&nbsp;×&nbsp;10⁻⁵</td><td align="right">1.37–1.43&nbsp;×&nbsp;10⁻⁵</td></tr>
  </tbody>
</table>

The AMOEBA errors refer to the starting configuration. Each HIPPO error is the largest value over five configurations of the smaller system or three of the larger one.

- **Tolerances.** For AMOEBA the tolerances of PME and `ESPKernel` are the largest tested values that keep both errors below 5&nbsp;×&nbsp;10⁻⁵. For HIPPO in OpenMM 8.5.0 the tolerance of PME is the largest tested value with a force error below 10⁻³. For HIPPO in this fork, the comparison with C³ ESP uses the fastest tested PME tolerance with a force error not above that of C³ ESP. The comparison with C⁵ ESP uses a PME tolerance of 2.8&nbsp;×&nbsp;10⁻⁵. The force error of PME is then slightly below 10⁻⁴. The L40S runs used the tolerances determined on the other two GPUs. The errors measured on the L40S agree with the table.
- **Meshes.** OpenMM selected the PME parameters and the ESP meshes automatically. For AMOEBA at a tolerance of 10⁻⁵, `ESPKernel` uses a window that covers seven mesh points along each axis. The window of C⁵ ESP covers five points. The mesh of `ESPKernel` has half as many points along each axis as that of C⁵ ESP.
- **Kernels.** PME and ESP in this fork use the same direct-space kernels apart from the evaluation of the splitting functions. On the RTX PRO 6000 the default HIPPO preset and C⁵ ESP for HIPPO also have a separate kernel for the field of the induced dipoles. ESP also has separate kernels for spreading, interpolation and fast Fourier transforms. In the HIPPO runs of this section, PME and ESP of this fork used the CUDA property `HippoDamping=Standard`.
- **Versions.** OpenMM 8.6.1 has the same AMOEBA and HIPPO kernels as OpenMM 8.5.0.

</details>

The benchmark page lists the individual runs. It also reports timings for [AMOEBA at longer cutoffs](docs/esp/PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp) and for [HIPPO at higher accuracy](docs/esp/PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy).

### HIPPO at a shorter cutoff

A shorter cutoff reduces the number of atom pairs in direct space. In HIPPO the cutoff truncates only repulsion and charge transfer. The table compares C³ ESP at a cutoff of 0.55&nbsp;nm with the PME of OpenMM 8.5.0 at 0.7&nbsp;nm. The PME runs are those of the preceding section. Each ESP time is the mean of three runs.

<table>
  <thead>
    <tr><th rowspan="2" align="left">System</th><th rowspan="2" align="left">GPU</th><th colspan="2">Time per step (ms)</th><th rowspan="2" align="right">Speedup</th></tr>
    <tr><th align="right">PME, OpenMM&nbsp;8.5.0,<br>0.7&nbsp;nm</th><th align="right">C³&nbsp;ESP,<br>0.55&nbsp;nm</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="3">Water<br>21,480&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">1.09</td><td align="right">0.50</td><td align="right"><b>2.2×</b></td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">2.39</td><td align="right">0.74</td><td align="right"><b>3.2×</b></td></tr>
    <tr><td>L40S</td><td align="right">1.41</td><td align="right">0.53</td><td align="right"><b>2.7×</b></td></tr>
    <tr><td rowspan="3">Water<br>171,840&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">5.40</td><td align="right">2.12</td><td align="right"><b>2.6×</b></td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">10.56</td><td align="right">3.60</td><td align="right"><b>2.9×</b></td></tr>
    <tr><td>L40S</td><td align="right">7.09</td><td align="right">2.76</td><td align="right"><b>2.6×</b></td></tr>
  </tbody>
</table>

With ESP the relative error is 7.2&nbsp;×&nbsp;10⁻⁴ for the forces and 2.7&nbsp;×&nbsp;10⁻⁴ for the induced dipoles. Both errors are smaller than those of the PME of OpenMM 8.5.0. The energy error is 8&nbsp;×&nbsp;10⁻⁴&nbsp;kJ/mol per atom with ESP and 1.8–3.6&nbsp;×&nbsp;10⁻⁴&nbsp;kJ/mol per atom with this PME. The ESP meshes were specified explicitly. The [benchmark page](docs/esp/PERFORMANCE_BENCHMARKS.md#hippo-at-a-cutoff-of-055-nm) gives the meshes and the code.

### Large systems at equal tolerance

The table compares PME and C⁵ ESP in the same build of this fork. Both methods used an Ewald error tolerance of 10⁻⁵ and the listed electrostatic cutoff. The systems consist of 8 or 64 periodic copies of the water box with 171,840 atoms. Each time is the mean of five runs for 1,374,720 atoms and of three runs for 10,997,760 atoms. At this tolerance the force error of PME is smaller than that of ESP.

<table>
  <thead>
    <tr><th rowspan="2" align="left">GPU</th><th rowspan="2" align="left">Force<br>field</th><th rowspan="2" align="left">System</th><th rowspan="2" align="right">Cutoff</th><th colspan="2">Time per step (ms)</th><th rowspan="2" align="right">Speedup</th></tr>
    <tr><th align="right">PME</th><th align="right">ESP</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="3">H100&nbsp;PCIe</td><td rowspan="2">AMOEBA</td><td>Water,&nbsp;1,374,720&nbsp;atoms</td><td align="right">0.9&nbsp;nm</td><td align="right">447.3</td><td align="right">145.0</td><td align="right"><b>3.1×</b></td></tr>
    <tr><td>Water,&nbsp;10,997,760&nbsp;atoms</td><td align="right">0.9&nbsp;nm</td><td align="right">4,265.5</td><td align="right">1,324.9</td><td align="right"><b>3.2×</b></td></tr>
    <tr><td>HIPPO</td><td>Water,&nbsp;1,374,720&nbsp;atoms</td><td align="right">0.7&nbsp;nm</td><td align="right">154.2</td><td align="right">55.2</td><td align="right"><b>2.8×</b></td></tr>
  </tbody>
</table>

These timings were measured for the second paper listed under [Citation](#citation). The runs used a development version of this fork ([settings and meshes](esp-pol-c5/patches/timed-build/README.md)). The ESP meshes were specified explicitly for errors below 10⁻⁴ in the electrostatic forces and the induced dipoles. Their spacing is the same as for 171,840 atoms. For HIPPO they are finer than those of the default preset. The benchmark page reports [AMOEBA timings at the same tolerance](docs/esp/PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp) for the smaller systems on all three GPUs.

## Quick start

[Build and install](docs/esp/INTEGRATED.md#build-and-test) the `openmm` Python package of this fork. In the examples, `system` is a periodic `System` that contains the force to be configured. The variable `integrator` is an OpenMM integrator such as `VerletIntegrator(0.001)` with a time step of 1&nbsp;fs. Configure the force before you create the `Context`. After you create it, set the positions with `context.setPositions()`. Then run the simulation with `integrator.step()`.

### AMOEBA

OpenMM includes the force field file `amoeba2018.xml` for AMOEBA systems.

```python
from openmm import AmoebaMultipoleForce, Context, Platform

force = next(f for f in system.getForces() if isinstance(f, AmoebaMultipoleForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setEwaldErrorTolerance(1e-5)
context = Context(system, integrator, Platform.getPlatformByName('CUDA'), {'Precision': 'mixed'})
```

The example selects C⁵ ESP. To use `ESPKernel`, replace `force.ESPC5Kernel` with `force.ESPKernel`. In the [benchmarks above](#equal-accuracy) `ESPKernel` was faster than C⁵ ESP and had smaller errors.

### HIPPO

```python
from openmm import HippoNonbondedForce
from openmm.app import create_hippo_esp_context

force = next(f for f in system.getForces() if isinstance(f, HippoNonbondedForce))
force.setNonbondedMethod(force.PME)
force.setEwaldErrorTolerance(1e-5)
context = create_hippo_esp_context(system, integrator)
```

The function selects C³ ESP and returns a `Context` on the CUDA platform in mixed precision. The default preset selects the meshes automatically and sets the CUDA property `HippoDamping=Standard`. OpenMM does not include a HIPPO force field file. The user guide describes the [presets](docs/esp/INTEGRATED.md#hippo-esp-presets). The same section names a function that creates a HIPPO water system.

C⁵ ESP has a smaller force error than the default preset and requires more time per step. It is selected on the force and also works with `Simulation`:

```python
from openmm import Context, HippoNonbondedForce, Platform

force = next(f for f in system.getForces() if isinstance(f, HippoNonbondedForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setEwaldErrorTolerance(1e-5)
context = Context(system, integrator, Platform.getPlatformByName('CUDA'), {'Precision': 'mixed'})
```

### Fixed charges

Follow the AMOEBA example with `NonbondedForce` and select `ESPKernel` or `ESPC2Kernel`. With the nonbonded method `PME`, ESP evaluates the Coulomb interaction. With `LJPME` it also evaluates the r⁻⁶ dispersion. The user guide describes the [fixed-charge options](docs/esp/INTEGRATED.md#fixed-charge-coulomb-and-lj-dispersion).

### Available kernels

| Force class | ESP kernels | CUDA precision |
|:---|:---|:---|
| `AmoebaMultipoleForce` | `ESPC5Kernel` (C⁵), `ESPKernel` | single, mixed |
| `HippoNonbondedForce` | `ESPC5Kernel` (C⁵), `ESPKernel` (C³ in the presets) | single, mixed, double |
| `NonbondedForce` with `PME` or `LJPME` | `ESPKernel` (C³), `ESPC2Kernel` (C²) | single, mixed, double |

The superscript in C², C³ and C⁵ is the number of continuous derivatives of the splitting function and the spreading window. The splitting function divides each interaction between direct space and the mesh. The spreading window distributes the charges and multipoles onto the mesh. For AMOEBA, `ESPKernel` selects the width of its window from the Ewald error tolerance. By default the solver selects the mesh dimensions. The HIPPO presets require mixed precision. Verify the forces of a new system against converged PME.

## Documentation

| Page | Content |
|:---|:---|
| [User guide](docs/esp/INTEGRATED.md) | Installation, force settings, HIPPO presets and fixed-charge options |
| [Benchmarks](docs/esp/PERFORMANCE_BENCHMARKS.md) | Timings, meshes and errors for AMOEBA, HIPPO and fixed charges |
| [Validation](docs/esp/VALIDATION.md) | Test results and accuracy checks |
| [Paper&nbsp;examples&nbsp;and&nbsp;data](esp-pol-c5/README.md) | Water examples with C³ and C⁵ ESP and checks that do not require a GPU |
| [Standalone plugin](https://github.com/LiangJiuyang/OpenMM-ESP/blob/standalone-esp-plugin/standalone/README.md) | Plugin that adds the ESP solvers of this fork for AMOEBA and HIPPO to the official OpenMM 8.5.0 wheels |

## Citation

Please cite one or both of the following papers. The first introduces ESP. The second extends it to polarizable force fields.

1. Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating molecular dynamics simulations using fast Ewald summation with prolates*. Nature Communications **17**, 6681 (2026). [doi:10.1038/s41467-026-73232-8](https://doi.org/10.1038/s41467-026-73232-8)
2. Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating polarizable molecular dynamics using fast Ewald summation with prolates*. Preprint (2026).

<details>
<summary><b>BibTeX</b></summary>

<br>

```bibtex
@article{Liang2026ESP,
  author  = {Liang, Jiuyang and Lu, Libin and Barnett, Alex and
             Greengard, Leslie and Jiang, Shidong},
  title   = {Accelerating molecular dynamics simulations using fast
             {Ewald} summation with prolates},
  journal = {Nature Communications},
  volume  = {17},
  pages   = {6681},
  year    = {2026},
  doi     = {10.1038/s41467-026-73232-8}
}

@misc{Liang2026Polarizable,
  author = {Liang, Jiuyang and Lu, Libin and Barnett, Alex and
            Greengard, Leslie and Jiang, Shidong},
  title  = {Accelerating polarizable molecular dynamics using fast
            {Ewald} summation with prolates},
  note   = {Preprint},
  year   = {2026}
}
```

</details>

To cite the software, use [CITATION.cff](CITATION.cff) and state the release tag or Git commit that you used.

## License

| Part of the code | License |
|:---|:---|
| GPU code, including the ESP solvers for AMOEBA, HIPPO and fixed charges | LGPL 3.0 or later |
| API, Reference and CPU code of OpenMM | MIT |
| ESP tools listed in [LICENSE](LICENSE) | Apache 2.0 |

[NOTICE](NOTICE) credits the upstream projects.
