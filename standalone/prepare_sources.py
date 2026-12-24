"""Build the external Force classes and CUDA sources from the shared ESP code.

Only ESP sources are staged. The compiler takes OpenMM core and CUDA headers
from the installed stock SDK, never from this source tree.
"""

import argparse
from pathlib import Path
import re


def prepare(root, output):
    amoeba = root / "plugins" / "amoeba"
    api = amoeba / "openmmapi"
    serialization = amoeba / "serialization"
    common = amoeba / "platforms" / "common" / "src"
    cuda = amoeba / "platforms" / "cuda" / "src"
    core = root / "platforms" / "common"
    core_cuda = root / "platforms" / "cuda" / "src"
    include = output / "include"
    src = output / "src"
    models = {
        "AmoebaMultipoleForce": "AmoebaEspForce",
        "HippoNonbondedForce": "HippoEspForce",
    }

    def rename(text):
        for old, new in models.items():
            text = text.replace(old, new)
        text = text.replace("OPENMM_EXPORT_AMOEBA ", "")
        text = text.replace("openmm/amoebaKernels.h", "EspKernels.h")
        text = text.replace("CommonAmoebaKernelSources", "EspKernelSources")
        text = text.replace("CudaAmoebaKernelSources", "EspKernelSources")
        text = re.sub(r"\bCudaKernelSources::", "EspKernelSources::", text)
        text = re.sub(r'^#include "(?:openmm/)?internal/windowsExportAmoeba.h"\n', "", text, flags=re.M)
        if text.startswith("#ifndef "):
            guard = text.splitlines()[0].split()[1]
            text = text.replace(guard, "OPENMM_ESP_GENERATED_" + guard)
        return text

    written = set()

    def write(path, text):
        written.add(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    # Stage the coefficients, their loaders and the other helper classes.
    # Wheels also carry the selected editable records and runtime text payloads.
    for path in sorted(common.glob("*.h")) + sorted(common.glob("*.inc")):
        if path.name != "AmoebaCommonKernels.h":
            write(include / path.name, rename(path.read_text()))

    # The mesh classes are part of the OpenMM library in the integrated build.  Official OpenMM does not have them.
    for name in ("GridBricks", "GridConvolution"):
        write(include / "openmm" / "common" / (name + ".h"), (core / "include/openmm/common" / (name + ".h")).read_text())
        write(src / (name + ".cpp"), (core / "src" / (name + ".cpp")).read_text())
    coefficients = root / "tools" / "esp" / "hippo_c3" / "coefficients"
    for name in ("coulomb-P7.txt", "coulomb-P7.json", "dispersion-P5.txt", "dispersion-P5.json", "manifest.json"):
        write(output / "hippo_c3_coefficients" / name, (coefficients / name).read_text())

    for old, new in models.items():
        for directory, stem, suffix in [
            (api, old, ""),
            (api, old + "Impl", "internal/"),
            (serialization, old + "Proxy", "serialization/"),
        ]:
            renamed = stem.replace(old, new)
            header = (directory / "include" / "openmm" / (suffix + stem + ".h")).read_text()
            if stem == old:
                # The plugin implements periodic ESP only.  The defaults differ from those of OpenMM.
                no_cutoff = "This necessarily means that periodic boundary conditions cannot be used.  This is the default."
                pme = "with all periodic copies of every other particle.\n"
                if header.count(no_cutoff) != 1 or header.count(pme) != 1:
                    raise ValueError(f"Unexpected method description for {old}")
                header = header.replace(no_cutoff, "The plugin does not support it.")
                header = header.replace(pme, pme.rstrip("\n") + "  This is the default.\n")
                header = header.replace("PME kernel.  This is the default.", "PME kernel.  The plugin does not support it.")
            write(include / "openmm" / (suffix + renamed + ".h"), rename(header))
            text = rename((directory / "src" / (stem + ".cpp")).read_text())
            if stem == old:
                defaults = "nonbondedMethod(NoCutoff), reciprocalSpaceKernelType(PMEKernel)"
                if text.count(defaults) != 1:
                    raise ValueError(f"Unexpected constructor for {old}")
                text = text.replace(defaults, "nonbondedMethod(PME), reciprocalSpaceKernelType(ESPKernel)")
            if stem == "AmoebaMultipoleForceProxy":
                text = text.replace("void loadCovalentMap(", "static void loadCovalentMap(")
            write(src / (renamed + ".cpp"), text)

    kernels = (api / "include/openmm/amoebaKernels.h").read_text()
    preamble = kernels.split('#include "OpenMMAmoeba.h"', 1)[0]
    declarations = []
    for old in models:
        match = re.search(r"^class Calc" + old + r"Kernel : public KernelImpl \{.*?^};", kernels, re.M | re.S)
        if match is None:
            raise ValueError(f"Cannot locate kernel declaration for {old}")
        declarations.append(match.group())
    kernel_header = preamble + """#include "OpenMMAmoeba.h"
#include "openmm/AmoebaMultipoleForce.h"
#include "openmm/HippoNonbondedForce.h"
#include "openmm/KernelImpl.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include <set>
#include <string>
#include <vector>

namespace OpenMM {

""" + "\n\n".join(declarations) + "\n\n} // namespace OpenMM\n\n#endif\n"
    write(include / "EspKernels.h", rename(kernel_header))

    # The directory and the file name extension of the kernels in each class of OpenMM
    shader_directories = {
        "CommonAmoebaKernelSources": (common / "kernels", ".cc"),
        "CudaAmoebaKernelSources": (cuda / "kernels", ".cu"),
        "CommonKernelSources": (core / "src" / "kernels", ".cc"),
        "CudaKernelSources": (core_cuda / "kernels", ".cu"),
    }
    shaders = {}
    for path in [
        common / "AmoebaCommonKernels.h",
        common / "AmoebaCommonKernels.cpp",
        common / "HippoCommonKernels.cpp",
        cuda / "AmoebaCudaKernels.h",
        cuda / "AmoebaCudaKernels.cpp",
    ]:
        text = path.read_text()
        for old, name in re.findall(r"\b(\w+KernelSources)::(\w+)", text):
            directory, extension = shader_directories[old]
            shader = directory / (name + extension)
            if shaders.setdefault("corePme" if shader == core / "src/kernels/pme.cc" else name, shader) != shader:
                raise ValueError(f"Two kernels have the name {name}")
        text = rename(text)
        text = re.sub(r'^#include "(?:CommonKernelSources|CudaKernelSources).h"\n', "", text, flags=re.M)
        text = text.replace("CommonKernelSources::pme", "EspKernelSources::corePme")
        if path.name in ("AmoebaCommonKernels.cpp", "HippoCommonKernels.cpp"):
            text = text.replace('#include "AmoebaCommonKernels.h"', '#include "AmoebaCommonKernels.h"\n#include "EspCudaBuffers.h"')
            text = text.replace("cc.clearBuffer(", "clearEspBuffer(cc, ")
            text = text.replace("cc.addAutoclearBuffer(", "addEspAutoclearBuffer(cc, ")
            text = text.replace("ContextDeselector deselector(", "EspContextDeselector deselector(")
            # These functions do not exist in official OpenMM.
            text = text.replace("cc.findFastGridDimension(", "GridConvolution::findFastSize(cc, ")
            text = text.replace("cc.getCacheBlockSize()", "getEspCacheBlockSize(cc)")
            text = text.replace(" && nb.requestInteractionMasks()", "")
            text = re.sub(r" &&\n +nb.requestInteractionMasks\(\)", "", text)
            # The kernels do not use this argument if FIND_PAIRS_IN_ALL_TILES is defined.
            text = text.replace("nb.getInteractionMasks()", "nb.getInteractingAtoms()")
            for name in ("findFastGridDimension", "getCacheBlockSize", "InteractionMasks"):
                if name in text:
                    raise ValueError(f"{path.name} uses {name}, which official OpenMM does not have")
        write((include if path.suffix == ".h" else src) / path.name, text)

    shader_declarations = []
    shader_definitions = []
    for name, shader in sorted(shaders.items()):
        code = shader.read_text()
        if name == "compactTiles":
            code = "#define FIND_PAIRS_IN_ALL_TILES\n" + code
        delimiter = "OPENMMESP_KERNEL"
        if f'){delimiter}"' in code:
            raise ValueError(f"Unexpected raw string delimiter in {shader}")
        shader_declarations.append(f"    static const std::string {name};\n")
        shader_definitions.append(
            f'const std::string OpenMM::EspKernelSources::{name} = R"{delimiter}({code}){delimiter}";\n'
        )
    write(include / "EspKernelSources.h",
          "#pragma once\n#include <string>\n\nnamespace OpenMM {\nstruct EspKernelSources {\n"
          + "".join(shader_declarations) + "};\n}\n")
    write(src / "EspKernelSources.cpp", '#include "EspKernelSources.h"\n\n' + "".join(shader_definitions))

    # Remove the files that an earlier version of the sources staged in this directory.
    for directory in (include, src, output / "hippo_c3_coefficients"):
        for path in directory.rglob("*"):
            if path.is_file() and path not in written:
                path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.output)
