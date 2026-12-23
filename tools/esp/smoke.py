#!/usr/bin/env python3
"""Exercise AMOEBA/HIPPO PME and ESP Contexts together in one CUDA process."""
import argparse
import json
import numpy as np
import openmm as mm
from openmm import unit as u


def make_system(model, esp):
    system=mm.System()
    force=mm.AmoebaMultipoleForce() if model=='amoeba' else mm.HippoNonbondedForce()
    for charge in (0.2,-0.2):
        system.addParticle(1.0)
        if model=='amoeba':
            force.addMultipole(charge,[0.0]*3,[0.0]*9,force.NoAxisType,-1,-1,-1,0.0,0.0,0.0)
        else:
            force.addParticle(charge,[0.0]*3,[0.0]*9,0.0,40.0,0.0,40.0,0.0,0.0,0.0,40.0,0.0,force.NoAxisType,-1,-1,-1)
    force.setNonbondedMethod(force.PME)
    force.setReciprocalSpaceKernelType(force.ESPKernel if esp else force.PMEKernel)
    force.setCutoffDistance(0.7*u.nanometer)
    force.setEwaldErrorTolerance(1e-5)
    if model=='hippo':force.setSwitchingDistance(0.6*u.nanometer)
    else:force.setPolarizationType(force.Direct)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(2,0,0),mm.Vec3(0,2,0),mm.Vec3(0,0,2))
    system.addForce(force)
    clone=mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    assert clone.getForce(0).getReciprocalSpaceKernelType()==force.getReciprocalSpaceKernelType()
    return system


def evaluate(context):
    state=context.getState(getForces=True,getEnergy=True)
    force=np.asarray(state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer))
    energy=state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert np.isfinite(force).all() and np.isfinite(energy)
    return force,float(energy)


def run(precision):
    platform=mm.Platform.getPlatformByName('CUDA')
    positions=[mm.Vec3(.17,.23,.29),mm.Vec3(.51,.47,.43)]*u.nanometer
    keep=[];measurements={};rows=[]
    for model in ('amoeba','hippo'):
        for esp in (False,True):
            system=make_system(model,esp)
            integrator=mm.VerletIntegrator(.001*u.picosecond)
            context=mm.Context(system,integrator,platform,{'Precision':precision,'DeviceIndex':'0','UseCpuPme':'false'})
            context.setPositions(positions)
            key=model+('_esp' if esp else '_pme')
            measurements[key]=evaluate(context)
            keep.append((key,system,integrator,context))
    # Revisit the first model after all four Contexts have been initialized.
    for key,system,integrator,context in keep:
        force,energy=evaluate(context);old,old_energy=measurements[key]
        assert np.linalg.norm(force-old)/np.linalg.norm(old)<1e-5
        assert abs(energy-old_energy)/max(abs(old_energy),1.0)<1e-5
    for model in ('amoeba','hippo'):
        reference=measurements[model+'_pme'][0];force=measurements[model+'_esp'][0]
        error=float(np.linalg.norm(force-reference)/np.linalg.norm(reference))
        assert error<1e-3,(model,error)
        rows.append(dict(model=model,relative_rms_esp_vs_pme=error))
    print(json.dumps(dict(status='passed',precision=precision,simultaneous_contexts=len(keep),results=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--precision',choices=('single','mixed'),default='mixed')
    run(p.parse_args().precision)
