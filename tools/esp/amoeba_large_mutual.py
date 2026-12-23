#!/usr/bin/env python3
"""Check all AMOEBA Mutual ESP atom batches against converged double PME."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import openmm as mm
from openmm import app,unit as u


def water_box(tiles):
    pdb=app.PDBFile(str(Path(app.__file__).parent/'data/tip3p.pdb'))
    base=np.asarray(pdb.positions.value_in_unit(u.nanometer))
    box=np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    positions=np.concatenate([base+np.asarray(shift)@box for shift in itertools.product(range(tiles),repeat=3)])
    topology=app.Topology();chain=topology.addChain()
    for i in range(len(positions)//3):
        residue=topology.addResidue('HOH',chain)
        oxygen=topology.addAtom('O',app.element.oxygen,residue)
        h1=topology.addAtom('H1',app.element.hydrogen,residue)
        h2=topology.addAtom('H2',app.element.hydrogen,residue)
        topology.addBond(oxygen,h1);topology.addBond(oxygen,h2)
    topology.setPeriodicBoxVectors(tuple(mm.Vec3(*row)*u.nanometer for row in box*tiles))
    return topology,positions


def evaluate(topology,positions,esp,precision):
    system=app.ForceField('amoeba2018.xml').createSystem(topology,nonbondedMethod=app.PME,
        nonbondedCutoff=.9*u.nanometer,polarization='mutual',rigidWater=False,
        mutualInducedTargetEpsilon=1e-8,ewaldErrorTolerance=1e-5 if esp else 1e-7)
    for i in reversed(range(system.getNumForces())):
        if not isinstance(system.getForce(i),mm.AmoebaMultipoleForce):system.removeForce(i)
    force=system.getForce(0);force.setMutualInducedMaxIterations(200)
    force.setReciprocalSpaceKernelType(force.ESPKernel if esp else force.PMEKernel)
    integrator=mm.VerletIntegrator(.001*u.picosecond)
    context=mm.Context(system,integrator,mm.Platform.getPlatformByName('CUDA'),{'Precision':precision,'DeviceIndex':'0','UseCpuPme':'false'})
    context.setPositions(positions*u.nanometer)
    state=context.getState(getEnergy=True,getForces=True)
    energy=state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    forces=np.asarray(state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer))
    assert np.isfinite(energy) and np.isfinite(forces).all()
    return float(energy),forces


def run(tiles,precision):
    topology,positions=water_box(tiles)
    assert len(positions)>8192,'Use a system large enough to exceed a capped CUDA grid.'
    reference_energy,reference_force=evaluate(topology,positions,False,'double')
    energy,force=evaluate(topology,positions,True,precision)
    rel_e=abs(energy-reference_energy)/max(abs(reference_energy),1.0)
    rel_f=float(np.linalg.norm(force-reference_force)/np.linalg.norm(reference_force))
    return dict(status='passed' if rel_e<1e-4 and rel_f<5e-4 else 'failed',
        atoms=len(positions),precision=precision,polarization='mutual',esp_tolerance=1e-5,
        reference='double PME, tolerance 1e-7, mutual induced epsilon 1e-8',
        relative_energy_error=rel_e,relative_rms_force_error=rel_f,
        energy_limit=1e-4,force_limit=5e-4)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tiles',type=int,default=2)
    p.add_argument('--precision',choices=('single','mixed'),default='mixed')
    p.add_argument('--output',type=Path);p.add_argument('--record-only',action='store_true')
    a=p.parse_args();result=run(a.tiles,a.precision)
    text=json.dumps(result,indent=2)+'\n';print(text,flush=True)
    if a.output:a.output.write_text(text)
    if not a.record_only:assert result['status']=='passed',result
