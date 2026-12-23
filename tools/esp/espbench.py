#!/usr/bin/env python3
"""Accuracy and timing harness for AMOEBA/HIPPO electrostatics: PME vs ESP.

Works with either the integrated ESP build (``--impl integrated``: the stock
force classes with ``setReciprocalSpaceKernelType(ESPKernel)``) or the stock
OpenMM 8.5.0 wheels plus the standalone ``openmmesp`` plugin (``--impl plugin``).

Systems are tiled copies of OpenMM's 2,685-atom ``tip3p.pdb`` water box
(tiles 1/2/4 -> 2,685 / 21,480 / 171,840 atoms):
  * AMOEBA: ``amoeba2018.xml``, Mutual polarization, flexible water.
  * HIPPO: the water parameters of ``TestHippoNonbondedForce.h`` plus harmonic
    O-H bonds and H-O-H angles (HIPPO's nonbonded force contains every
    nonbonded term: electrostatics, polarization, dispersion, repulsion, CT).

Subcommands (each prints one JSON object per line):
  snapshots  short PME MD to generate decorrelated configurations
  reference  converged double-precision PME forces/energies/dipoles
  accuracy   errors of (method, cutoff, tolerance) configurations
  timing     steady-state ms/step (``--what elec``: the electrostatic force
             alone; ``--what full``: the complete system, i.e. MD throughput)

Typical protocol:
  espbench.py snapshots --model amoeba --tiles 1 --output snap.npz
  espbench.py reference --model amoeba --tiles 1 --cutoff 1.2 --tol 1e-7 --snapshots snap.npz --output ref.npz
  espbench.py accuracy  --model amoeba --tiles 1 --cutoffs 0.7,0.9 --tols 1e-3,1e-4 --snapshots snap.npz --reference ref.npz
  espbench.py timing    --model amoeba --tiles 2 --cutoffs 0.7 --tols 3e-4 --method esp --snapshots snap21k.npz

Notes:
  * Stock OpenMM's HIPPO has a rounding error near 1e-3 relative in its mixed-precision forces (cancellation in
    the damping terms).  This code evaluates those terms in double precision and does not.  To compare the
    cutoff and mesh error of two methods, measure HIPPO errors with --precision double.
  * With the stock wheels, HIPPO references should use a cutoff of at most 1.0 nm: the CUDA HIPPO kernels of
    OpenMM 8.5.0 give wrong energies for cutoffs above about 1.07 nm.
  * Double-precision references for the 171,840-atom boxes use PME meshes above 2 GiB (672^3, 800^3).
    Stock OpenMM 8.5.0 never clears such arrays and returns wrong results, so compute them with this build.
  * ForceField.createSystem() for AMOEBA takes minutes at 171,840 atoms, so the base System is built
    once and cached as XML in --data.
"""

import argparse
import atexit
import itertools
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit as u

ELEC_GROUP = 1
HIPPO_SWITCH_WIDTH = 0.1  # nm; switching distance = cutoff - width (repulsion/CT)


# ----------------------------------------------------------------------------
# Systems
# ----------------------------------------------------------------------------

def water_box(tiles):
    pdb = app.PDBFile(str(Path(app.__file__).parent / "data/tip3p.pdb"))
    base = np.asarray(pdb.positions.value_in_unit(u.nanometer))
    box = np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    positions = np.concatenate([base + np.asarray(shift) @ box
                                for shift in itertools.product(range(tiles), repeat=3)])
    topology = app.Topology()
    chain = topology.addChain()
    for _ in range(len(positions) // 3):
        residue = topology.addResidue("HOH", chain)
        oxygen = topology.addAtom("O", app.element.oxygen, residue)
        topology.addBond(oxygen, topology.addAtom("H1", app.element.hydrogen, residue))
        topology.addBond(oxygen, topology.addAtom("H2", app.element.hydrogen, residue))
    vectors = tuple(mm.Vec3(*row) for row in box * tiles)
    topology.setPeriodicBoxVectors(vectors * u.nanometer)
    return topology, positions, vectors


def amoeba_system(tiles, cutoff, tol, *, vdw_cutoff, epsilon, polarization="mutual"):
    topology, positions, _ = water_box(tiles)
    system = app.ForceField("amoeba2018.xml").createSystem(
        topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.nanometer,
        vdwCutoff=vdw_cutoff * u.nanometer, polarization=polarization,
        mutualInducedTargetEpsilon=epsilon, ewaldErrorTolerance=tol, rigidWater=False)
    force = next(f for f in system.getForces() if isinstance(f, mm.AmoebaMultipoleForce))
    force.setMutualInducedMaxIterations(500)
    return system, positions, force


def hippo_system(tiles, cutoff, tol):
    _, positions, vectors = water_box(tiles)
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*vectors)
    hippo = mm.HippoNonbondedForce()
    hippo.setNonbondedMethod(mm.HippoNonbondedForce.PME)
    hippo.setCutoffDistance(cutoff)
    hippo.setSwitchingDistance(cutoff - HIPPO_SWITCH_WIDTH)
    hippo.setEwaldErrorTolerance(tol)
    hippo.setExtrapolationCoefficients([0.042, 0.635, 0.414])
    bonds = mm.HarmonicBondForce()
    angles = mm.HarmonicAngleForce()
    bohr = 0.52917720859
    ds, qs = 0.1 * bohr, 0.01 * bohr * bohr / 3.0
    c6s, ps = np.sqrt(4.184) * 0.001, np.sqrt(4.184 * 0.1)
    for mol in range(len(positions) // 3):
        o, h1, h2 = 3 * mol, 3 * mol + 1, 3 * mol + 2
        for mass in (15.995, 1.008, 1.008):
            system.addParticle(mass)
        hippo.addParticle(-0.38280, [0, 0, ds * 0.05477],
                          [qs * 0.69866, 0, 0, 0, qs * -0.60471, 0, 0, 0, qs * -0.09395],
                          6.0, 47.075, 4.184 * 1326.0, 400.0, c6s * 18.7737, ps * 2.7104, -2.4233,
                          43.097, 0.000795, mm.HippoNonbondedForce.Bisector, h1, h2, -1)
        for other in (h2, h1):
            hippo.addParticle(0.19140, [0, 0, ds * -0.20097],
                              [qs * 0.03881, 0, 0, 0, qs * 0.02214, 0, 0, 0, qs * -0.06095],
                              1.0, 47.909, 0.0, 35.582, c6s * 4.5670, ps * 2.0037, -0.8086,
                              46.450, 0.000341, mm.HippoNonbondedForce.ZThenX, o, other, -1)
        hippo.addException(o, h1, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0)
        hippo.addException(o, h2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0)
        hippo.addException(h1, h2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        bonds.addBond(o, h1, 0.09572, 4.43e5)
        bonds.addBond(o, h2, 0.09572, 4.43e5)
        angles.addAngle(h1, o, h2, np.deg2rad(108.5), 285.0)
    system.addForce(hippo)
    system.addForce(bonds)
    system.addForce(angles)
    return system, positions, hippo


DATA = Path("espbench-data")  # replaced by --data
_systems = {}


def _elec_force(system):
    for f in system.getForces():
        if isinstance(f, (mm.AmoebaMultipoleForce, mm.HippoNonbondedForce)):
            return f
    try:  # plugin forces come back from System.getForces() as plain Force proxies
        import openmmesp
        for f in system.getForces():
            for cls in (openmmesp.AmoebaEspForce, openmmesp.HippoEspForce):
                if cls.isinstance(f):
                    return cls.cast(f)
    except ImportError:
        pass
    raise ValueError("no electrostatic force")


def system_name(args, what):
    """Names everything that is fixed in a cached base System; the key of the in-process and the XML cache.

    build() sets the electrostatic cutoff, tolerance and induced-dipole epsilon for every configuration, so they
    are not part of the name.  The AMOEBA van der Waals cutoff is: the complete ("full") System keeps the
    AmoebaVdwForce that createSystem() built with --vdw-cutoff."""
    name = f"{args.model}_t{args.tiles}_{args.polarization}_{what}"
    if args.model == "amoeba" and what == "full":
        # repr keeps distinct cutoffs distinct in both the in-memory and XML caches.
        name += f"_vdw{args.vdw_cutoff!r}"
    return name


def check_vdw_cutoff(system, args, source):
    """A complete AMOEBA System must have the requested van der Waals cutoff (guards against stale cache files)."""
    for f in system.getForces():
        if isinstance(f, mm.AmoebaVdwForce):
            cutoff = f.getCutoffDistance()
            if isinstance(cutoff, u.Quantity):
                cutoff = cutoff.value_in_unit(u.nanometer)
            if cutoff != args.vdw_cutoff:
                raise ValueError(f"{source} has a van der Waals cutoff of {cutoff!r} nm, not the requested "
                                 f"{args.vdw_cutoff!r} nm")


def base_system(args, what):
    """The stock (PME) System for this model/size, built once and cached as XML.

    ForceField.createSystem for AMOEBA takes minutes at 171k atoms, so every
    configuration reuses one System and only changes the force settings."""
    key = system_name(args, what)
    if key in _systems:
        return _systems[key]
    xml = DATA / f"system_{key}.xml"
    if xml.exists():
        system = mm.XmlSerializer.deserialize(xml.read_text())
    else:
        if args.model == "amoeba":
            system, _, _ = amoeba_system(args.tiles, 0.9, 1e-4, vdw_cutoff=args.vdw_cutoff,
                                         epsilon=1e-5, polarization=args.polarization)
        else:
            system, _, _ = hippo_system(args.tiles, 0.9, 1e-4)
        if what == "elec":
            keep = type(_elec_force(system))
            for i in reversed(range(system.getNumForces())):
                if not isinstance(system.getForce(i), keep):
                    system.removeForce(i)
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = xml.with_suffix(".tmp")
        tmp.write_text(mm.XmlSerializer.serialize(system))
        tmp.rename(xml)
    if args.model == "amoeba" and what == "full":
        check_vdw_cutoff(system, args, str(xml))
    for f in system.getForces():
        f.setForceGroup(0)
    _elec_force(system).setForceGroup(ELEC_GROUP)
    _systems[key] = system
    return system


def build(args, method, cutoff, tol, *, what, epsilon=None):
    """Return (system, electrostatic force) configured for one configuration."""
    epsilon = args.epsilon if epsilon is None else epsilon
    system = base_system(args, what)
    if method == "esp" and args.impl == "plugin":
        key = "plugin-esp_" + system_name(args, what)
        if key not in _systems:
            from openmmesp import replace_forces
            esp_system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
            force, = replace_forces(esp_system)
            force.setForceGroup(ELEC_GROUP)
            _systems[key] = esp_system
        system = _systems[key]
    force = _elec_force(system)
    force.setCutoffDistance(cutoff)
    force.setEwaldErrorTolerance(tol)
    if args.model == "hippo":
        force.setSwitchingDistance(cutoff - HIPPO_SWITCH_WIDTH)
    else:
        force.setMutualInducedTargetEpsilon(epsilon)
        force.setMutualInducedMaxIterations(500)
    if hasattr(force, "setReciprocalSpaceKernelType") and args.impl == "integrated":
        kernel = {"pme": "PMEKernel", "esp": "ESPKernel", "esp-c5": "ESPC5Kernel"}[method]
        if not hasattr(force, kernel):
            raise RuntimeError(f"{type(force).__name__} has no {kernel} in this OpenMM build")
        force.setReciprocalSpaceKernelType(getattr(force, kernel))
    elif method == "esp-c5":
        raise RuntimeError("only the integrated build has the C5 kernel")
    elif method == "esp" and args.impl == "integrated":
        raise RuntimeError("this OpenMM build has no ESP kernel; use --impl plugin")
    return system, force


_temp_directory = None


def temp_directory():
    """A temporary directory used only by this process, removed at exit.

    Stock OpenMM names temporary PTX files by Context address and thread id only, so concurrent processes that
    share a directory can load each other's kernels (this happens without address-space randomization).  The
    standalone plugin runs on the stock CUDA library, so every Context of the harness gets this directory."""
    global _temp_directory
    if _temp_directory is None:
        _temp_directory = tempfile.mkdtemp(prefix="espbench-")
        atexit.register(shutil.rmtree, _temp_directory, ignore_errors=True)
    return _temp_directory


def make_context(system, precision, dt=0.001, integrator=None):
    """Create the CUDA Context of every subcommand; returns (context, integrator)."""
    if integrator is None:
        integrator = mm.VerletIntegrator(dt)
    platform = mm.Platform.getPlatformByName("CUDA")
    context = mm.Context(system, integrator, platform,
                         {"Precision": precision, "DeviceIndex": "0", "UseCpuPme": "false",
                          "TempDirectory": temp_directory()})
    return context, integrator


def induced_dipoles(force, context):
    dipoles = force.getInducedDipoles(context)
    if isinstance(dipoles, u.Quantity):
        dipoles = dipoles.value_in_unit(u.elementary_charge * u.nanometer)
    return np.asarray([[d[0], d[1], d[2]] for d in dipoles], dtype=float)


def evaluate(context, force, positions):
    context.setPositions(positions * u.nanometer)
    state = context.getState(getEnergy=True, getForces=True, groups={ELEC_GROUP})
    energy = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    return energy, np.asarray(forces), induced_dipoles(force, context)


def grid_info(force, context):
    try:
        params = force.getPMEParametersInContext(context)
        return [float(params[0])] + [int(v) for v in params[1:]]
    except Exception as error:  # some builds throw
        return str(error)


# ----------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------

def cmd_snapshots(args):
    """Equilibrate briefly with PME and store configurations spaced in time."""
    system, _ = build(args, "pme", args.cutoff, 1e-4, what="full")
    _, positions, _ = water_box(args.tiles)
    context, integrator = make_context(system, "mixed", integrator=mm.LangevinMiddleIntegrator(
        300 * u.kelvin, 1 / u.picosecond, 0.5 * u.femtosecond))
    context.setPositions(positions * u.nanometer)
    mm.LocalEnergyMinimizer.minimize(context, 10.0, 200)
    context.setVelocitiesToTemperature(300 * u.kelvin, 1)
    frames = []
    integrator.step(args.equilibration_steps)
    for _ in range(args.count):
        integrator.step(args.spacing_steps)
        state = context.getState(getPositions=True, enforcePeriodicBox=True)
        frames.append(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    np.savez_compressed(args.output, positions=np.asarray(frames))
    print(json.dumps({"snapshots": str(args.output), "count": len(frames), "atoms": len(positions)}))


def cmd_reference(args):
    frames = np.load(args.snapshots)["positions"]
    system, force = build(args, "pme", args.cutoff, args.tol, what="elec", epsilon=args.ref_epsilon)
    context, _ = make_context(system, "double")
    energies, forces, dipoles = [], [], []
    for frame in frames:
        e, f, d = evaluate(context, force, frame)
        energies.append(e)
        forces.append(f)
        dipoles.append(d)
    np.savez_compressed(args.output, energy=np.asarray(energies), forces=np.asarray(forces),
                        dipoles=np.asarray(dipoles))
    print(json.dumps({"reference": str(args.output), "grid": grid_info(force, context),
                      "cutoff": args.cutoff, "tol": args.tol, "epsilon": args.ref_epsilon}))


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def cmd_accuracy(args):
    frames = np.load(args.snapshots)["positions"]
    ref = np.load(args.reference)
    for method, cutoff, tol in configs(args):
        row = {"model": args.model, "impl": args.impl, "tiles": args.tiles, "method": method,
               "cutoff": cutoff, "tol": tol, "precision": args.precision, "epsilon": args.epsilon}
        try:
            t0 = time.perf_counter()
            system, force = build(args, method, cutoff, tol, what="elec")
            context, _ = make_context(system, args.precision)
            ferr, eerr, derr = [], [], []
            for i, frame in enumerate(frames):
                e, f, d = evaluate(context, force, frame)
                ferr.append(rel(f, ref["forces"][i]))
                eerr.append(abs(e - ref["energy"][i]) / abs(ref["energy"][i]))
                derr.append(rel(d, ref["dipoles"][i]))
            row.update(force_rel=max(ferr), energy_rel=max(eerr), dipole_rel=max(derr),
                       grid=grid_info(force, context), seconds=time.perf_counter() - t0)
        except Exception as error:
            row["error"] = str(error)
        print(json.dumps(row), flush=True)


def cmd_timing(args):
    frames = np.load(args.snapshots)["positions"] if args.snapshots else None
    for method, cutoff, tol in configs(args):
        row = {"model": args.model, "impl": args.impl, "tiles": args.tiles, "method": method,
               "cutoff": cutoff, "tol": tol, "precision": args.precision, "what": args.what,
               "epsilon": args.epsilon}
        try:
            system, force = build(args, method, cutoff, tol, what=args.what)
            dt = 0.001 if args.what == "full" else 1e-6
            t0 = time.perf_counter()
            context, integrator = make_context(system, args.precision, dt)
            start = frames[0] if frames is not None else water_box(args.tiles)[1]
            context.setPositions(start * u.nanometer)
            if args.what == "full":
                context.setVelocitiesToTemperature(300 * u.kelvin, 1)
            context.getState(getForces=True)
            row["context_seconds"] = time.perf_counter() - t0
            if args.prewarm:
                row["prewarm"] = True
                print(json.dumps(row), flush=True)
                continue
            integrator.step(args.warmup)
            context.getState(getPositions=True)
            # Size blocks to about args.block_seconds each.
            t0 = time.perf_counter()
            integrator.step(10)
            context.getState(getPositions=True)
            per_step = (time.perf_counter() - t0) / 10
            steps = max(10, int(args.block_seconds / max(per_step, 1e-6)))
            blocks = []
            for _ in range(args.blocks):
                t0 = time.perf_counter()
                integrator.step(steps)
                context.getState(getPositions=True)
                blocks.append(1e3 * (time.perf_counter() - t0) / steps)
            med = statistics.median(blocks)
            row.update(mad=statistics.median(abs(b - med) for b in blocks), blocks=blocks,
                       steps_per_block=steps, grid=grid_info(force, context), atoms=system.getNumParticles())
            # The run counts only if it completed and still has a finite energy.  A failed run keeps its blocks for
            # diagnosis but gets no ms_per_step, so it can never be selected as a working point.
            state = context.getState(getEnergy=True)
            row["finite"] = bool(np.isfinite(state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)))
            if row["finite"]:
                row["ms_per_step"] = med
        except Exception as error:
            row["error"] = str(error)
            row["finite"] = False
        print(json.dumps(row), flush=True)


def configs(args):
    if args.configs:
        result = []
        for line in open(args.configs):
            if line.strip():
                m, c, t = line.split()[:3]
                result.append((m, float(c), float(t)))
        return result
    methods = args.method
    cutoffs = [float(c) for c in args.cutoffs.split(",")]
    tols = [float(t) for t in args.tols.split(",")]
    return list(itertools.product(methods, cutoffs, tols))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["snapshots", "reference", "accuracy", "timing"])
    p.add_argument("--model", choices=["amoeba", "hippo"], required=True)
    p.add_argument("--impl", choices=["integrated", "plugin"], default="integrated")
    p.add_argument("--tiles", type=int, default=1)
    p.add_argument("--precision", default="mixed")
    p.add_argument("--polarization", default="mutual")
    p.add_argument("--epsilon", type=float, default=1e-5, help="AMOEBA mutual induced target epsilon")
    p.add_argument("--ref-epsilon", type=float, default=1e-8)
    p.add_argument("--vdw-cutoff", type=float, default=0.9)
    p.add_argument("--method", action="append", choices=["pme", "esp", "esp-c5"],
                   help="esp is ESPKernel, esp-c5 is ESPC5Kernel (AMOEBA in the integrated build)")
    p.add_argument("--cutoff", type=float, default=0.9)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--cutoffs", default="0.9")
    p.add_argument("--tols", default="1e-4")
    p.add_argument("--configs", type=Path, help="file of '<method> <cutoff> <tol>' lines (instead of the product)")
    p.add_argument("--snapshots", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--equilibration-steps", type=int, default=2000)
    p.add_argument("--spacing-steps", type=int, default=1000)
    p.add_argument("--what", choices=["elec", "full"], default="elec")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--blocks", type=int, default=7)
    p.add_argument("--block-seconds", type=float, default=1.0)
    p.add_argument("--prewarm", action="store_true", help="only build the Context (compiles and caches its kernels)")
    p.add_argument("--data", type=Path, default=Path("espbench-data"), help="directory for cached System XML files")
    args = p.parse_args()
    global DATA
    DATA = args.data
    if not args.method:
        args.method = ["pme", "esp"]
    {"snapshots": cmd_snapshots, "reference": cmd_reference,
     "accuracy": cmd_accuracy, "timing": cmd_timing}[args.command](args)


if __name__ == "__main__":
    main()
