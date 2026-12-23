# Standalone AMOEBA and HIPPO ESP for OpenMM

This branch builds the `openmm-esp` plugin. It adds fast Ewald summation with prolates (ESP) for periodic AMOEBA and HIPPO systems to the official OpenMM 8.5.0 CUDA 12 wheels on Linux x86-64. The [integrated build](https://github.com/LiangJiuyang/OpenMM-ESP/tree/main) is faster. It also has the C⁵ kernel for AMOEBA and ESP for fixed charges.

Building needs a C++17 compiler and a CUDA 12 toolkit:

```sh
git clone --branch standalone-esp-plugin https://github.com/LiangJiuyang/OpenMM-ESP.git
cd OpenMM-ESP
python -m pip install "openmm[cuda12]==8.5.0"
python -m pip install .
```

Replace the PME force of the `System` before you create the context:

```python
import openmm
from openmmesp import replace_forces

replace_forces(system)
context = openmm.Context(
    system, integrator, openmm.Platform.getPlatformByName("CUDA"),
    {"Precision": "mixed"},
)
```

- [Installation and API guide](standalone/README.md): settings, validation, timings and citation
- [HIPPO P5 presets](docs/esp/HIPPO_P5_PRESETS.md): settings and measured errors for water boxes of 21,480 and 171,840 atoms

## OpenMM

This branch contains the OpenMM 8.5 sources that the plugin is built from. For OpenMM itself see https://github.com/openmm/openmm. Portions copyright © 2008-2025 Stanford University and the Authors. See [Licenses.txt](docs-source/licenses/Licenses.txt).
