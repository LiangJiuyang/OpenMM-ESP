"""Compare the CUDA plugin with the integrated ESP solvers on identical inputs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import openmm as mm
from openmm import app, unit as u

from fixtures import GROUP, POSITIONS, amoeba_dimer, hippo_dimer


def water_box():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "esp"))
    import amoeba_large_mutual

    return amoeba_large_mutual.water_box(2)


def large_amoeba():
    topology, positions = water_box()
    system = app.ForceField("amoeba2018.xml").createSystem(
        topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9,
        polarization="mutual", rigidWater=False, mutualInducedTargetEpsilon=1e-8,
        ewaldErrorTolerance=1e-5,
    )
    for index in reversed(range(system.getNumForces())):
        if not isinstance(system.getForce(index), mm.AmoebaMultipoleForce):
            system.removeForce(index)
    force = system.getForce(0)
    force.setMutualInducedMaxIterations(200)
    force.setForceGroup(GROUP)
    return system, force, positions


def large_hippo():
    topology, positions = water_box()
    system, force = hippo_dimer(molecules=len(positions)//3)
    system.setDefaultPeriodicBoxVectors(*topology.getPeriodicBoxVectors())
    force.setEwaldErrorTolerance(1e-5)
    return system, force, positions


# The precision and the kernel type of every case
CASES = {
    "amoeba-direct": ("mixed", "ESPKernel"),
    "amoeba-mutual-single": ("single", "ESPKernel"),
    "amoeba-extrapolated": ("mixed", "ESPKernel"),
    "amoeba-direct-c5": ("single", "ESPC5Kernel"),
    "amoeba-large-mutual": ("mixed", "ESPKernel"),
    "amoeba-large-mutual-c5": ("mixed", "ESPC5Kernel"),
    "hippo-periodic": ("mixed", "ESPKernel"),
    "hippo-periodic-double": ("double", "ESPKernel"),
    "hippo-large": ("mixed", "ESPKernel"),
    "hippo-large-c5": ("mixed", "ESPC5Kernel"),
    "hippo-large-c5-single": ("single", "ESPC5Kernel"),
}


def make_case(name):
    if name.startswith("amoeba-large"):
        return large_amoeba()
    if name.startswith("hippo-large"):
        return large_hippo()
    if name.startswith("amoeba-"):
        polarization = name.split("-")[1]
        system, force = amoeba_dimer(polarization)
    else:
        system, force = hippo_dimer()
    return system, force, POSITIONS


def dipoles_in_md_units(force, context):
    dipoles = force.getInducedDipoles(context)
    if isinstance(dipoles, u.Quantity):
        dipoles = dipoles.value_in_unit(u.elementary_charge*u.nanometer)
    return np.asarray(dipoles, dtype=float)


def sample(system, force, positions, precision, *, esp):
    integrator = mm.VerletIntegrator(0.0001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CUDA"),
                         {"Precision": precision, "DeviceIndex": "0", "UseCpuPme": "false"})
    frames = [positions]
    if len(positions) == len(POSITIONS):
        moved = positions.copy()
        moved[3:] += [0.004, 0.003, -0.002]
        frames.append(moved)
    energies, forces, dipoles = [], [], []
    for frame in frames:
        context.setPositions(frame*u.nanometer)
        if esp:
            # Exercise the dipole getter before a State has refreshed the cached geometry.
            dipoles.append(dipoles_in_md_units(force, context))
        state = context.getState(getEnergy=True, getForces=True, groups={GROUP})
        energies.append(state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        forces.append(state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer))
        if not esp:
            dipoles.append(dipoles_in_md_units(force, context))
    if esp and len(positions) == len(POSITIONS):
        integrator.step(1)
        assert np.isfinite(context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    values = {"energy": np.asarray(energies), "forces": np.asarray(forces), "dipoles": np.asarray(dipoles)}
    assert all(np.isfinite(value).all() for value in values.values())
    return values


def check_long_cutoff():
    """With a long cutoff the first evaluation enlarges the neighbor list, and the dipoles must include all of it."""
    from openmmesp import replace_forces

    positions = np.concatenate([POSITIONS + [0.55*x, 0.33*y, 0.33*z]
                                for z in range(8) for y in range(8) for x in range(5)])
    dipoles = []
    for cutoff in (0.7, 1.25):
        system, force = hippo_dimer(molecules=len(positions)//3)
        system.setDefaultPeriodicBoxVectors(mm.Vec3(2.75, 0, 0), mm.Vec3(0, 2.64, 0), mm.Vec3(0, 0, 2.64))
        force.setCutoffDistance(cutoff)
        force.setSwitchingDistance(cutoff-0.1)
        force.setEwaldErrorTolerance(1e-5)
        force, = replace_forces(system)
        context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                             {"Precision": "mixed", "DeviceIndex": "0", "UseCpuPme": "false"})
        context.setPositions(positions*u.nanometer)
        context.getState(getForces=True)
        dipoles.append(dipoles_in_md_units(force, context))
    difference = float(np.linalg.norm(dipoles[1]-dipoles[0])/np.linalg.norm(dipoles[0]))
    print(json.dumps({"case": "hippo-long-cutoff", "particles": len(positions), "dipole_difference": difference}), flush=True)
    assert difference < 1e-3, difference


def errors(actual, reference):
    result = {}
    for key in actual:
        a, b = actual[key], reference[key]
        assert a.shape == b.shape, (key, a.shape, b.shape)
        result[key] = float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-12))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save-integrated", type=Path, help="Run with the integrated ESP build")
    group.add_argument("--compare-to", type=Path, help="Run with the standalone plugin on the official wheels")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--output", type=Path, help="Write plugin comparison metrics as JSON")
    args = parser.parse_args()
    selected = args.case or list(CASES)
    reference = None
    if args.compare_to:
        from openmmesp import replace_forces
        from openmm.version import openmm_library_path

        mappings = Path("/proc/self/maps").read_text()
        lib = Path(openmm_library_path)
        for library in ("libOpenMM.so", "libOpenMMAmoeba.so",
                        "plugins/libOpenMMCUDA.so", "plugins/libOpenMMAmoebaCUDA.so"):
            assert str((lib / library).resolve()) in mappings, library
        reference = np.load(args.compare_to, allow_pickle=False)

    arrays, rows = {}, []
    try:
        for name in selected:
            precision, kernel = CASES[name]
            system, force, positions = make_case(name)
            if args.compare_to:
                force, = replace_forces(system)
            force.setReciprocalSpaceKernelType(getattr(force, kernel))
            actual = sample(system, force, positions, precision, esp=True)
            if reference is None:
                arrays.update({f"{name}__{key}": value for key, value in actual.items()})
                print(f"Integrated ESP recorded for {name}", flush=True)
                continue
            row = {
                "case": name, "particles": len(positions), "precision": precision, "kernel": kernel,
                "relative_to_integrated": errors(actual, {key: reference[f"{name}__{key}"] for key in actual}),
            }
            if name.startswith(("amoeba-large", "hippo-")):
                stock_system, stock_force, stock_positions = make_case(name)
                # A mesh of the large HIPPO system for 1e-7 exceeds the 2 GiB that official OpenMM can clear.
                stock_force.setEwaldErrorTolerance(1e-6 if name.startswith("hippo-large") else 1e-7)
                # The reference is double-precision stock PME.  Stock HIPPO in mixed precision differs from its own
                # double-precision result by about 1.8e-3 in force on this fixture (cancellation in the damping
                # terms).  The ESP forces promote those terms and no longer share that error, so a comparison in
                # matching precision would measure the stock rounding error instead of the ESP error.
                stock = sample(stock_system, stock_force, stock_positions, "double", esp=False)
                row["stock_reference_precision"] = "double"
                row["relative_to_stock"] = errors(actual, stock)
                if precision != "double" and name.startswith("hippo-periodic"):
                    stock_same = sample(stock_system, stock_force, stock_positions, precision, esp=False)
                    row["stock_" + precision + "_relative_to_double"] = errors(stock_same, stock)
            print(json.dumps(row), flush=True)
            assert max(row["relative_to_integrated"].values()) < 5e-6, row
            if "relative_to_stock" in row:
                assert row["relative_to_stock"]["forces"] < 1e-3, row
            rows.append(row)
    finally:
        if reference is not None:
            reference.close()
    if args.compare_to and not args.case:
        check_long_cutoff()
    if args.save_integrated:
        np.savez(args.save_integrated, **arrays)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
