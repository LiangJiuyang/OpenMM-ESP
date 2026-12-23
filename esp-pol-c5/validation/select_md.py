"""Private worker for esp.py run. Load just one OpenMM installation in this process."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile

from esp import ROOT, sha256, checked
from esp_pol import preset, create_context
from .verify import require

DATA = ROOT/'reproducibility'
H = DATA/'source_data/c5/h21_static'
A = DATA/'replay/A21'
FINGER = 'loaded_file_fingerprint'


def fingerprint(path):
    x = 14695981039346656037
    for v in path.read_bytes():
        x = ((x ^ v)*1099511628211) & 0xffffffffffffffff
    return f'fnv1a64:{x:016x}'


@contextlib.contextmanager
def diagnostics():
    # Native diagnostics use stderr. This runs only in the isolated worker.
    lines=[]
    sys.stderr.flush()
    with tempfile.TemporaryFile() as log:
        saved=os.dup(2)
        try:
            os.dup2(log.fileno(),2)
            yield lines
        finally:
            os.dup2(saved,2)
            os.close(saved)
            log.seek(0)
            for line in log.read().decode(errors='replace').splitlines():
                if line.startswith(('AMOEBA_ESP_C3_CONFIG ', 'HIPPO_C3_CONFIG ',
                                    'HIPPO_D6_C3_CONFIG ', 'HIPPO_C5_SCALAR_TABLE ',
                                    'HIPPO_C3_SUBCELL_BUFFERS ')):
                    lines.append(line)
                elif not line.startswith('HIPPO_'):
                    print(line, file=sys.stderr)


def validate(spec,lines):
    tags = (['AMOEBA_ESP_C3_CONFIG'] if spec['model']=='amoeba'
            else ['HIPPO_C3_CONFIG','HIPPO_D6_C3_CONFIG'])
    result=[]
    for i,(tag,profile) in enumerate(zip(tags,spec['profiles'],strict=True)):
        matches=[json.loads(line.split(' ',1)[1]) for line in lines if line.startswith(tag+' ')]
        require(len(matches)==1,'Expected one '+tag+' configuration record')
        row=matches[0]
        order=int(spec['smoothness'][-1])
        expected={'scalar_smoothness':order,'window_endpoint_order':order,
                  'electrostatic_grid':[spec['meshes'][0]]*3, 'P_charge':5,
                  FINGER:fingerprint(profile)}
        if spec['model']=='hippo':
            expected.update(dispersion_grid=[42]*3,P_disp=5)
        else:
            expected.update(readback_exact=True)
        if i:
            expected['evaluator']='hermite'
        else:
            expected['near_mode']=spec['near']
        for name,value in expected.items():
            require(row.get(name)==value,
                    f'{tag} mismatch in {name}: got {row.get(name)}, expected {value}')
        result.append(dict(expected,profile=profile.name,sha256=sha256(profile)))
    for line in lines:
        if line.startswith(('HIPPO_C5_SCALAR_TABLE ','HIPPO_C3_SUBCELL_BUFFERS ')):
            require(json.loads(line.split(' ',1)[1])['readback_exact'] is True,
                    'HIPPO device readback failed')
    return result


def samples(model):
    """Return only five held-out inputs, plus matching double-precision references."""
    import numpy as np
    if model=='amoeba':
        from .protocol.analyze import digest
        with np.load(A/'frames.npz',allow_pickle=False) as frames:
            xyz,box,t = (frames[k] for k in ('positions_nm','box_vectors_nm','times_ps'))
        with np.load(ROOT/'validation/raw/before-R8.npz',allow_pickle=False) as ref:
            require([digest(b,x) for b,x in zip(box,xyz,strict=True)]==list(ref['digests'][:5]),
                    'R8 frames disagree')
            vectors=ref['vectors'][:5]
    else:
        # Reuse the archived binary reader, preserving its exact frame ordering.
        sys.path.insert(0,str(DATA/'replay'))
        from query import hippo_frames
        box,xyz,t=hippo_frames()
        with np.load(H/'R2.npz',allow_pickle=False) as ref:
            require(list(ref['source_indices'])==list(range(15,20)), 'R2 frame IDs disagree')
            vectors=np.stack([ref[k] for k in ('affected_force','induced_dipoles','total_force')],axis=1)
    require(vectors.shape==(5,3,21480,3) and xyz.shape==(5,21480,3),'Unexpected frame shape')
    return xyz,box,t,vectors


def run(prefix,model,order,steps,out,extra):
    import numpy as np
    import openmm as mm
    from openmm import unit as u
    from .paired import loaded_libraries
    from .regression import PLUGIN
    from .protocol.analyze import relative
    spec=preset(model,order)
    require(Path(mm.__file__).resolve().is_relative_to((prefix/'python').resolve()),
            'Incorrect OpenMM Python package')
    lib=(prefix/'lib').resolve()
    libraries=loaded_libraries(lib,(lib/'plugins'/PLUGIN).resolve())
    require(mm.__version__.split('.')[:2]==['8','5'],'Expected OpenMM 8.5')
    check=extra==['check']
    a=model=='amoeba'
    folder=A if a else H
    if len(extra)==2:
        xml,state=map(Path,extra)
    else:
        index=json.loads((ROOT/'data-files.json').read_text())
        def data(name):
            rel=str((folder/name).relative_to(ROOT))
            return checked(ROOT,rel,index[rel])
        xml,state=data('system.xml'),data('state.xml')
        if check:
            for f in (['frames.npz'] if a else ['esp.bin','R2.npz']):
                data(f)
            if a:
                ref='validation/raw/before-R8.npz'
                checked(ROOT,ref,index[ref])
    out.mkdir(parents=True,exist_ok=False)
    system=mm.XmlSerializer.deserialize(xml.read_text())
    initial=mm.XmlSerializer.deserialize(state.read_text())
    require(len(initial.getPositions())==system.getNumParticles()==21480,'Wrong starting state')
    cls=mm.AmoebaMultipoleForce if a else mm.HippoNonbondedForce
    force,=[f for f in system.getForces() if isinstance(f,cls)]
    if check:
        group=max(set(range(31))-{f.getForceGroup() for f in system.getForces()})
        force.setForceGroup(group)
    integrator=mm.VerletIntegrator(1*u.femtosecond)
    integrator.setConstraintTolerance(1.e-8)
    with diagnostics() as lines:
        context=create_context(system,integrator,model=model,smoothness=order)
        context.setState(initial)
    receipt=validate(spec,lines)
    report=dict(model=model,smoothness=order,build=spec['build'],profiles=receipt,steps=steps,
                step_fs=1,platform='CUDA',precision='mixed',libraries=libraries,
                system_sha256=sha256(xml),state_sha256=sha256(state))
    if check:
        xyz,boxes,times,reference=samples(model)
        measured=[]
        for x,box,time in zip(xyz,boxes,times,strict=True):
            context.setPeriodicBoxVectors(*(mm.Vec3(*row)*u.nanometer for row in box))
            context.setPositions(x*u.nanometer)
            context.setTime(float(time)*u.picosecond)
            total,part=[context.getState(getForces=True,getEnergy=True,groups=g).getForces(
                asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer) for g in (-1,{group})]
            measured.append(np.asarray([part,np.asarray(force.getInducedDipoles(context),float),total]))
        v=np.stack(measured)
        err=relative(v,reference)
        require(np.isfinite(err).all(),'Nonfinite static results')
        report.update(reference='R8' if a else 'R2', frames=5,
                      errors=err.tolist(),channels=['force','dipole','total','joint'],
                      peaks=dict(zip(['force','dipole','total','joint'],err.max(axis=0).tolist())),
                      all_under_target=bool((err<=1e-4).all()))
        np.savez_compressed(out/'vectors.npz',vectors=v)
        report['vectors_sha256']=sha256(out/'vectors.npz')
        context.setState(initial)
    context.applyConstraints(1e-8)
    context.applyVelocityConstraints(1e-8)
    start=context.getStepCount()
    integrator.step(steps)
    end=context.getState(getPositions=True,getVelocities=True,getEnergy=True)
    require(context.getStepCount()==start+steps,'Unexpected step count')
    for value in (end.getPotentialEnergy(), end.getKineticEnergy()):
        require(np.isfinite(value.value_in_unit(u.kilojoule_per_mole)), 'Nonfinite endpoint energy')
    require(np.isfinite(end.getPositions(asNumpy=True).value_in_unit(u.nanometer)).all() and
            np.isfinite(end.getVelocities(asNumpy=True).value_in_unit(u.nanometer/u.picosecond)).all(),
            'Nonfinite endpoint vectors')
    require(loaded_libraries(lib,(lib/'plugins'/PLUGIN).resolve())==libraries,'Plugin changed')
    report['potential_kJ_mol']=end.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    if not check:
        (out/'state.xml').write_text(mm.XmlSerializer.serialize(end))
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(model,order,steps,'steps',report.get('peaks',{}),flush=True)


if __name__=='__main__':
    prefix,model,order,steps,out,*extra=sys.argv[1:]
    run(Path(prefix),model,order,int(steps),Path(out),extra)

