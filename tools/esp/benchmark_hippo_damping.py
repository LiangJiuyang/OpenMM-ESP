#!/usr/bin/env python3
"""Time a periodic HIPPO water solver with the original benchmark XML and optional held-out binary.

Run stock using the official OpenMM 8.5.0 CUDA installation and accurate, auto, or pme
using the integrated build, on the same idle GPU. Redirect stdout to a JSON
file. The optional held-out file is binary and little-endian: the magic bytes
HIPPOAD1, four uint32 (1, number of atoms, number of frames, 1), then for each
frame a uint32 index, ten float64 (one unused value and the nine box vector
components in nm) and four float64 arrays of shape (atoms, 3): positions in nm,
reference forces in kJ/mol/nm, one unused array and induced dipoles in e nm.
"""
import argparse
import hashlib
import json
import statistics
import struct
import time
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_frames(context, force, filename, atoms, energy_file=None):
    errors = []
    energy_errors = []
    reference = None
    if energy_file is not None:
        entries = json.loads(energy_file.read_text())
        if isinstance(entries, dict):
            entries = entries["heldout"]
        reference = {row["frame"]: row["energy"] for row in entries}
        if len(reference) != len(entries):
            raise ValueError("duplicate potential energy frame")

    with filename.open('rb') as stream:
        if stream.read(8) != b'HIPPOAD1':
            raise ValueError('unrecognized reference format')
        version, size, count, kind = struct.unpack('<4I', stream.read(16))
        if (version, size, kind) != (1, atoms, 1):
            raise ValueError('reference version or atom count mismatch')
        for _ in range(count):
            frame, _, *box = struct.unpack('<I10d', stream.read(84))
            values = [np.frombuffer(stream.read(24*atoms), dtype='<f8').reshape(atoms, 3) for _ in range(4)]
            context.setPeriodicBoxVectors(*(mm.Vec3(*v) for v in np.reshape(box, (3, 3))))
            context.setPositions(values[0])
            state = context.getState(getForces=True, getEnergy=reference is not None)
            if reference is not None:
                energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)/atoms
                energy_errors.append(abs(energy-reference.pop(frame)))
            f = state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole/unit.nanometer)
            dip = force.getInducedDipoles(context)
            dip = np.asarray(dip.value_in_unit(unit.elementary_charge*unit.nanometer) if hasattr(dip, 'value_in_unit') else dip)
            errors.append([float(np.linalg.norm(a-b)/np.linalg.norm(b)) for a, b in ((f, values[1]), (dip, values[3]))])
    result = {'force_RRMS': [v[0] for v in errors], 'dipole_RRMS': [v[1] for v in errors]}
    if reference is not None:
        if reference:
            raise ValueError("energy reference contains frames absent from the binary")
        result['absolute_potential_error_kJ_mol_atom'] = energy_errors
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['stock', 'accurate', 'auto', 'pme'], required=True)
    p.add_argument('--system', type=Path, required=True)
    p.add_argument('--state', type=Path, required=True)
    p.add_argument('--heldout', type=Path,
                   help='binary file of frames with double-precision forces and dipoles (check_frames shows the format)')
    p.add_argument('--energy-reference', type=Path,
                   help='JSON rows containing frame and double-reference energy in kJ/mol per atom, in a list or in heldout')
    p.add_argument('--export-native', type=Path, help='using the fork, save stock-compatible native XML and exit')
    p.add_argument('--warm', type=int, default=250)
    p.add_argument('--rounds', type=int, default=8)
    p.add_argument('--steps', type=int, default=120)
    args = p.parse_args()
    if args.energy_reference and not args.heldout:
        p.error("--energy-reference requires --heldout")
    if min(args.rounds, args.steps) <= 0 or args.warm < 0:
        p.error('rounds and steps must be positive, warm must be nonnegative')
    system = mm.XmlSerializer.deserialize(args.system.read_text())
    state = mm.XmlSerializer.deserialize(args.state.read_text())
    atoms = system.getNumParticles()
    if atoms not in (21480, 171840):
        p.error('use the 21,480- or 171,840-atom water fixture')
    for i in reversed(range(system.getNumForces())):
        if 'Barostat' in system.getForce(i).getName():
            system.removeForce(i)
    hippo, = [f for f in system.getForces() if isinstance(f, mm.HippoNonbondedForce)]
    if hippo.getNonbondedMethod() != hippo.PME:
        p.error('the benchmark requires periodic HIPPO')
    hippo.setCutoffDistance(0.7)
    hippo.setSwitchingDistance(0.6)
    hippo.setEwaldErrorTolerance(1e-5)
    hippo.setExtrapolationCoefficients([.042, .635, .414])
    hippo.setPMEParameters(0, 0, 0, 0)
    hippo.setDPMEParameters(0, 0, 0, 0)
    system.setDefaultPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    if args.export_native:
        hippo.setReciprocalSpaceKernelType(hippo.PMEKernel)
        hippo.setESPParameters(0, 0, 0, 0)
        hippo.setDispersionESPParameters(0, 0, 0)
        args.export_native.write_text(mm.XmlSerializer.serialize(system))
        return
    integrator = mm.VerletIntegrator(.001)
    integrator.setConstraintTolerance(1e-8)
    platform = mm.Platform.getPlatformByName('CUDA')
    props = {'Precision': 'mixed', 'DeviceIndex': '0', 'UseCpuPme': 'false'}
    if args.mode == 'stock':
        if hasattr(hippo, 'ESPKernel'):
            p.error('stock mode requires the official OpenMM CUDA installation')
        context = mm.Context(system, integrator, platform, props)
    else:
        accuracy = 'pme' if args.mode == 'pme' else 'high'
        if accuracy == 'high':
            props['HippoDamping'] = args.mode.capitalize()
        context = app.create_hippo_esp_context(system, integrator, properties=props, accuracy=accuracy)
        assert platform.getPropertyValue(context, 'HippoDamping') == props.get('HippoDamping', 'Standard')
    errors = check_frames(context, hippo, args.heldout, atoms, args.energy_reference) if args.heldout else None
    context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    context.setPositions(state.getPositions())
    context.setVelocities(state.getVelocities())
    context.applyConstraints(1e-8)
    context.applyVelocityConstraints(1e-8)
    integrator.step(args.warm)
    context.getState(getPositions=True)
    times = []
    for _ in range(args.rounds):
        t = time.perf_counter()
        integrator.step(args.steps)
        context.getState(getPositions=True)
        times.append(1000*(time.perf_counter()-t)/args.steps)
    inputs = {'system': args.system, 'state': args.state, 'heldout': args.heldout, 'energy_reference': args.energy_reference}
    print(json.dumps(dict(mode=args.mode, openmm=mm.version.full_version,
            gpu=platform.getPropertyValue(context, 'DeviceName'), rounds_ms=times,
            median_ms=statistics.median(times), errors=errors,
            input_sha256={name: file_digest(path) for name, path in inputs.items() if path is not None}),
            allow_nan=False))


if __name__ == '__main__':
    main()
