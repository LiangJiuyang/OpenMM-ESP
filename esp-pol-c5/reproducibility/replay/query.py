"""Optional GPU replay for A-21k, H-21k and 1EZG. Each call uses a fresh process.
No GPU work is performed by check.py or the figure scripts."""
from pathlib import Path
import argparse,os,time
import numpy as np
from receipt import messages, profiles, receipt
from check import D,HERE,verify,solution_system,water_settings
PARAM={'Aref':('PME',1e-7,'double',441),**water_settings(),
       'Hesp':('ESP',1e-5,'mixed',90),'Hpme':('PME',1e-5,'mixed',192)}
for pair,nr,npme,ne in [('07',672,224,96),('09',525,175,72)]:
    PARAM['L'+pair+'ref']=('PME',1e-7,'double',nr)
    PARAM['L'+pair+'PME']=('PME',1e-5,'mixed',npme)
    PARAM['L'+pair+'ESP']=('ESP',1e-5,'mixed',ne)
def hippo_frames():
    dtype=np.dtype([('frame','<u4'),('time','<f8'),('box','<f8',(3,3)),('positions','<f8',(21480,3)),
                    *((k,'<f8',(21480,3)) for k in ['total_force','affected_force','induced_dipoles'])])
    rows=np.fromfile(D/'h21_static/esp.bin',dtype=dtype,count=5,offset=24)
    assert list(rows['frame'])==list(range(15,20))
    return rows['box'],rows['positions'],rows['time']
def parameters(key):
    for k in list(os.environ):
        if k.startswith(('OPENMM_AMOEBA_ESP_','OPENMM_AMOEBA_BUFFERED147_','OPENMM_ESP_','OPENMM_HIPPO_','HIPPO_C5_MULTIPOLE_DIAGNOSTIC')):
            del os.environ[k]
    checked=profiles()
    def profile(pattern):return str(checked[pattern])
    if key.startswith(('A','L')) and PARAM[key][0]=='ESP':
        os.environ.update(OPENMM_AMOEBA_ESP_C3_COEFFICIENTS=profile('A21*'),OPENMM_AMOEBA_ESP_C3_GRID=str(PARAM[key][3]),
            OPENMM_AMOEBA_ESP_COULOMB_ANALYTIC='1',OPENMM_AMOEBA_ESP_COULOMB_SPLINE8='1')
    if key=='Hesp':
        os.environ.update(HIPPO_C5_MULTIPOLE_DIAGNOSTIC='1',OPENMM_HIPPO_C3_COEFFICIENTS=profile('H21*C12*'),
            OPENMM_HIPPO_C3_GRID='90',OPENMM_HIPPO_PLAIN_ORDER='5',OPENMM_HIPPO_C3_NEAR_MODE='c5-hermite',
            OPENMM_HIPPO_PLAIN_GRID_SCALE='1',OPENMM_HIPPO_PLAIN_COULOMB_GRID_SCALE='1',
            OPENMM_HIPPO_PLAIN_DISPERSION_GRID_SCALE='1',OPENMM_HIPPO_D6_C3_COEFFICIENTS=profile('H21*D6*'),
            OPENMM_HIPPO_D6_C3_EVALUATOR='hermite',OPENMM_HIPPO_D6_SPREAD_MODE='z-lanes',
            OPENMM_HIPPO_NEAR_CACHE='equal',OPENMM_HIPPO_NEAR_NARROW='0',OPENMM_HIPPO_MEASURED_AD_UPDATES='0')
def run(key,out,timing):
    verify()
    parameters(key)
    import openmm as mm
    from openmm import unit
    m,tol,precision,n=PARAM[key]
    a=key.startswith(('A','L'))
    L=key.startswith('L')
    if L and timing:raise ValueError('The 1EZG example covers static outputs only')
    natoms=34255 if L else 21480
    folder=HERE/'L1' if L else HERE/'A21' if a else D/'h21_static'
    xml=solution_system(key[1:3]) if L else (folder/'system.xml').read_text()
    system=mm.XmlSerializer.deserialize(xml)
    state=mm.XmlSerializer.deserialize((folder/'state.xml').read_text())
    assert system.getNumParticles()==natoms
    force,=[f for f in system.getForces() if type(f).__name__==('AmoebaMultipoleForce' if a else 'HippoNonbondedForce')]
    if a:
        force.setAEwald(0);force.setPmeGridDimensions((0,0,0))
        if key.endswith('ref'):
            force.setPolarizationType(force.Mutual)
            force.setMutualInducedMaxIterations(200)
            force.setMutualInducedTargetEpsilon(1e-8)
    else:
        force.setPMEParameters(0,0,0,0);force.setDPMEParameters(0,0,0,0)
    force.setEwaldErrorTolerance(tol)
    force.setReciprocalSpaceKernelType(force.PMEKernel if m=='PME' else force.ESPKernel)
    if not timing:
        groups={f.getForceGroup() for f in system.getForces()}
        for f in system.getForces():
            if hasattr(f,'getReciprocalSpaceForceGroup'):groups.add(f.getReciprocalSpaceForceGroup())
        g=max(set(range(32))-groups)
        force.setForceGroup(g)
    integrator=mm.VerletIntegrator(1*unit.femtosecond)
    if timing:integrator.setConstraintTolerance(1e-8)
    with messages() as rows:
        context=mm.Context(system,integrator,mm.Platform.getPlatformByName('CUDA'),{'Precision':precision})
        context.setState(state)
    receipt(key,m,n,force,context,rows)
    assert context.getPlatform().getPropertyValue(context,'Precision')==precision
    if key.startswith('H'):
        assert abs(force.getCutoffDistance().value_in_unit(unit.nanometer)-0.70)<1e-10
    if timing:
        context.applyConstraints(1e-8);context.applyVelocityConstraints(1e-8)
        integrator.step(1000)
        warm=context.getState(getVelocities=True)
        t=time.perf_counter()
        integrator.step(5000)
        end=context.getState(getVelocities=True)
        ms=(time.perf_counter()-t)/5
        assert np.isfinite(ms) and ms>0
        for snapshot in (warm,end):
            vel=snapshot.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)
            assert np.isfinite(vel).all()
        print('New complete-step timing (ms)',ms)
        return
    if a:
        with np.load(folder/'frames.npz',allow_pickle=False) as ar:
            boxes,positions,times=(ar[k] for k in ['box_vectors_nm','positions_nm','times_ps'])
    else:boxes,positions,times=hippo_frames()
    values={k:[] for k in ['total_force','affected_force','induced_dipoles']}
    for box,pos,t in zip(boxes,positions,times):
        context.setPeriodicBoxVectors(*(mm.Vec3(*row)*unit.nanometer for row in box))
        context.setPositions(pos*unit.nanometer);context.setTime(float(t)*unit.picosecond)
        for name,mask in [('total_force',-1),('affected_force',{g})]:
            frame=context.getState(getForces=True,getEnergy=True,groups=mask)
            values[name].append(frame.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))
        values['induced_dipoles'].append(np.asarray(force.getInducedDipoles(context),dtype=float))
    assert all(np.shape(x)==(5,natoms,3) and np.all(np.isfinite(x)) for x in values.values())
    out.mkdir(parents=True,exist_ok=True)
    with (out/(key+'.npz')).open('xb') as f:np.savez_compressed(f,**values)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=PARAM);p.add_argument('out',type=Path)
    p.add_argument('--timing',action='store_true')
    a=p.parse_args();run(a.key,a.out,a.timing)
