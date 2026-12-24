"""Load installed-shape P5 presets and verify their native evidence on the CPU."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT/"plugins/amoeba/platforms/common/src"
DATA = ROOT/"wrappers/python/openmm/app/hippo_esp_presets"
SHAPES = {"H-21k-P5": (90, 42), "H-171k-P5": (180, 84),
          "H-1375k-periodic-clone-P5": (360, 168)}
SOURCE = r"""
#include "HippoC3Coefficients.h"
#include "HippoD6C3Coefficients.h"
#include <cstdlib>
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    setenv("OPENMM_HIPPO_C3_COEFFICIENTS", argv[1], 1);
    setenv("OPENMM_HIPPO_C3_GRID", argv[2], 1);
    setenv("OPENMM_HIPPO_C3_NEAR_MODE", "table", 1);
    setenv("OPENMM_HIPPO_D6_C3_COEFFICIENTS", argv[3], 1);
    setenv("OPENMM_HIPPO_D6_C3_EVALUATOR", "hermite", 1);
    int owner = 0;
    try {
        auto electrostatics = hippoC3::configure(&owner, 5, .7, true, true, true, true, 1e-5);
        auto dispersion = hippoD6C3::configure(&owner, electrostatics);
        std::vector<float> direct[6], correction[6];
        hippoC3::buildNativeTables(*electrostatics, 4096, direct, correction);
        std::cout << hippoD6C3::coulombEvidence(hippoC3::evidence(*electrostatics,"mixed"), dispersion);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what();
        return 1;
    }
}
"""


def main():
    settings = json.loads((DATA/"manifest.json").read_text())
    manifest = settings["presets"]
    with tempfile.TemporaryDirectory(prefix="hippo-p5-coefficients-") as tmp:
        helper = Path(tmp)/"load_profile.cpp"
        exe = Path(tmp)/"load_profile"
        helper.write_text(SOURCE)
        compiler = shlex.split(os.environ.get("CXX","c++"))
        subprocess.run([*compiler,"-std=c++17","-O2","-ffp-contract=off",
                        "-I"+str(COMMON),str(helper),"-o",str(exe)], check=True, timeout=90)
        paths = {}
        for preset, (grid, d6_grid) in SHAPES.items():
            row = manifest[preset]
            assets = []
            for channel in ("coulomb","dispersion"):
                ref = row[channel]
                full = DATA/ref["file"]
                assert sha256(full.read_bytes()).hexdigest()==ref["sha256"]
                assets.append(str(full))
            paths[preset] = assets
            result = subprocess.run([str(exe),assets[0],str(grid),assets[1]],check=True,
                                    capture_output=True,text=True,timeout=12)
            record = json.loads(result.stdout)
            assert record["electrostatic_grid"]==[grid]*3
            assert record["dispersion_grid"]==[d6_grid]*3
            assert record["P_charge"]==record["P_disp"]==5
            assert record["near_mode"]=="table"
            assert record["spread_order"]==5 and record["subcells_per_unit"]==256
            assert record["reciprocal_q_cut"]==18 and record["c_s"]==14.471
            assert record["fourier_policy"]=="bandlimited_at_independent_reciprocal_q_cut_over_rc"
        for name, row in settings["pme_accuracy"].items():
            charge, disp = (DATA/row[channel]["file"] for channel in ("coulomb","dispersion"))
            for path, channel in ((charge, "coulomb"), (disp, "dispersion")):
                assert sha256(path.read_bytes()).hexdigest() == row[channel]["sha256"]
            g = row["coulomb_mesh"]
            result = subprocess.run([str(exe),str(charge),str(g),str(disp)], check=True, capture_output=True, text=True, timeout=12)
            record = json.loads(result.stdout)
            assert record["electrostatic_grid"] == [g]*3 and record["dispersion_grid"] == [row["dispersion_mesh"]]*3
            assert record["reciprocal_q_cut"] == row["reciprocal_q_cut"] and record["c_s"] == row["coulomb_c_s"]
            crossed = subprocess.run([str(exe),str(charge),str(g),paths[name][1]], capture_output=True, text=True, timeout=12)
            assert crossed.returncode != 0 and "unsupported paired C3" in crossed.stderr
        invalid = subprocess.run([str(exe),paths["H-171k-P5"][0],"180",paths["H-21k-P5"][1]],
                                 capture_output=True,text=True,timeout=12)
        assert invalid.returncode!=0 and "unsupported paired C3" in invalid.stderr
    print("High and PME accuracy mesh pairs, resource hashes and incompatible pairings checked")


if __name__=="__main__":
    main()
