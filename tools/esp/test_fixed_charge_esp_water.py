"""Compare CUDA C2 and C3 ESP and converged LJPME for bundled fixed-charge TIP3P water."""
import argparse
from importlib.resources import files

import numpy as np
import openmm as mm
from openmm import app, unit


def main(order=7):
    pdb = app.PDBFile(str(files("openmm.app") / "data" / "tip3p.pdb"))
    ff = app.ForceField("tip3p.xml")
    platform = mm.Platform.getPlatformByName("CUDA")
    system = ff.createSystem(pdb.topology, nonbondedMethod=app.LJPME,
                             nonbondedCutoff=0.9*unit.nanometer, constraints=app.HBonds)
    force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    properties = {"Precision": "mixed"}
    c2_size, c3_size = (24, 27) if order == 5 else (16, 18)
    # Evaluate both automatic meshes and the cross-profile controls at the same coordinates.
    cases = [(force.PMEKernel, 0, None),
             (force.ESPC2Kernel, 0, c2_size), (force.ESPKernel, 0, c3_size),
             (force.ESPC2Kernel, c3_size, c3_size), (force.ESPKernel, c2_size, c2_size)]
    for kernel, requested, expected_size in cases:
        force.setReciprocalSpaceKernelType(kernel)
        force.setESPParameters(7 if kernel == force.PMEKernel else order, requested, requested, requested)
        force.setEwaldErrorTolerance(1e-7 if kernel == force.PMEKernel else 1e-5)
        # A restart from XML must reproduce the reciprocal algorithm.
        restored = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
        integrator = mm.VerletIntegrator(0.001*unit.picoseconds)
        context = mm.Context(restored, integrator, platform, properties)
        context.setPositions(pdb.positions)
        context.applyConstraints(1e-8)
        state = context.getState(getForces=True, getEnergy=True)
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole/unit.nanometer)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        if kernel == force.PMEKernel:
            f_ref, e_ref = forces, energy
        else:
            restored_force = next(f for f in restored.getForces() if isinstance(f, mm.NonbondedForce))
            charge_grid = tuple(restored_force.getPMEParametersInContext(context)[1:])
            lj_grid = tuple(restored_force.getLJPMEParametersInContext(context)[1:])
            expected_grid = (expected_size,)*3
            assert charge_grid == lj_grid == expected_grid, (charge_grid, lj_grid, expected_grid)
            relative = np.linalg.norm(forces-f_ref)/np.linalg.norm(f_ref)
            delta_per_atom = (energy-e_ref)/system.getNumParticles()
            name = "C2" if kernel == force.ESPC2Kernel else "C3"
            print(f"{name} P{order}, grid {charge_grid}, {system.getNumParticles()} atoms, force relative RMS {relative:.6g}, "
                  f"energy difference {delta_per_atom:.6g} kJ/mol/atom", flush=True)
            assert relative < 1e-3 and abs(delta_per_atom) < 0.002
            context.setVelocitiesToTemperature(300*unit.kelvin, 2026)
            context.applyVelocityConstraints(1e-8)
            integrator.step(100)
            final = context.getState(getEnergy=True, getForces=True)
            assert np.isfinite(final.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
            assert np.isfinite(final.getForces(asNumpy=True).value_in_unit(
                unit.kilojoules_per_mole/unit.nanometer)).all()
        del context, integrator


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, choices=(5, 7), default=7, help="mesh assignment order")
    main(parser.parse_args().order)
