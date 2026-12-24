# Standalone AMOEBA and HIPPO ESP for OpenMM

This branch builds the plugin `openmm-esp`. It adds Ewald summation with prolates (ESP) for periodic AMOEBA and HIPPO systems to the official OpenMM 8.5.0 CUDA 12 wheels on Linux x86-64. The plugin uses the ESP solvers of the [integrated build](https://github.com/LiangJiuyang/OpenMM-ESP/tree/main), including C⁵ ESP. The integrated build also contains ESP for fixed charges and faster PME kernels for AMOEBA and HIPPO.

With the plugin, a full MD step of AMOEBA is 3.3–8.2× faster with C⁵ ESP and 3.8–11.9× faster with the kernel `ESPKernel` than with the PME of OpenMM 8.5.0. A step of HIPPO is 1.9–2.7× faster with C³ ESP and 1.6–2.2× faster with C⁵ ESP. C⁵ ESP matches the force accuracy of this PME for AMOEBA. `ESPKernel` for AMOEBA and C³ ESP for HIPPO have smaller force errors than this PME. The force error of C⁵ ESP for HIPPO is one thirteenth of that of this PME. The [guide](standalone/README.md#performance) gives the systems and the timings.

The build requires a C++17 compiler and a CUDA 12 toolkit:

```sh
git clone --branch standalone-esp-plugin https://github.com/LiangJiuyang/OpenMM-ESP.git
cd OpenMM-ESP
python -m pip install "openmm[cuda12]==8.5.0"
python -m pip install .
```

Replace the PME force of the `System` before you create the `Context`:

```python
import openmm
from openmmesp import replace_forces

for force in replace_forces(system, tolerance=1e-5):
    force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
context = openmm.Context(
    system, integrator, openmm.Platform.getPlatformByName("CUDA"),
    {"Precision": "mixed"},
)
```

- [Installation and API guide](standalone/README.md): kernels, settings, timings, validation and citation
- [HIPPO presets](docs/esp/HIPPO_P5_PRESETS.md): meshes, damping settings and errors of the presets with C³ ESP

## OpenMM

This branch contains the OpenMM 8.5 sources that the plugin is built from. For OpenMM itself see https://github.com/openmm/openmm. Portions copyright © 2008-2025 Stanford University and the Authors. See [Licenses.txt](docs-source/licenses/Licenses.txt).
