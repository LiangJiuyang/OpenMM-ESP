"""A-21k fixed-input validation. One allocation, one physical device, one process.
Use --check for a CPU input and API preflight only. No long trajectories."""
from pathlib import Path
import os,sys,hashlib,json,time,subprocess,random,uuid,ctypes,gc,tempfile,contextlib
import numpy as np
import openmm as mm
from openmm import unit as u
HERE=Path(__file__).resolve().parent
C5=Path(os.environ.get('ESP_C5_ROOT',HERE.parent)).resolve()
ROOT=C5.parent
XML=ROOT/'results/MD_7421179/prepared/A-21k'
HOLD=C5/'a21_joint_p4_20261220/job-7749315/holdout.npz'
PROF=ROOT/'amoeba_c5_validation/coulomb/joint_c5/A21_C5_C5_P5_N60.profile'
PLUG=C5/'amoeba_install/lib/plugins/libOpenMMAmoebaCUDA.so'
PROOF=dict(P_charge=5,scalar_smoothness=5,window_endpoint_order=5,window_degree=7,subcells=16,
    electrostatic_grid=[80]*3,cutoff_nm=.9,q_cut=18,c_s=14.471,c_w=12.432,near_mode='spline8',
    table_points=1024,spline_fingerprint='fnv1a64:170ac6751d191e33',readback_exact=True,
    loaded_file_fingerprint='fnv1a64:fe7f1fb2ad13991a',
    coefficient_id='A21-C5-Cs14.471-Cw12.432-P5-N60-q18-C5Window')
EXPECT={XML/'system.xml':'bad22259376ee8676c2b8adc72dcfecd3fd616d007e0f68503f2daef788715b6',
 XML/'state.xml':'42a9b6aec941b855520523db8c8f43834abbe1afa1242d2013ce27de626c3447',
 XML/'snapshots.npz':'59507b825359b97c8cbc5809d183372166e2f02cbdad2eb49a71356218c7e647',
 HOLD:'3691306afcaddc938a0553a578e6c1811006eb658de617aec7e38e5ec1d2c3b9',
 PROF:'a2ce1832c5bdbf0244a55bf2342c156d7576e78d6c3b39be2cb415c4e42c43c5',
 PLUG:'c8d12dde9ccf562a1e89cf20c854f8c07d6fc460782597f97eef8507ab1acc2c'}
SPECS={'PME':(1e-5,1e-6,'mixed',147),'ESP':(1e-5,1e-6,'mixed',80),
       'R7':(1e-7,1e-8,'double',441),'R8':(1e-8,1e-9,'double',None)}
SEED=837211
ORDER=['PME','ESP','PME','ESP','PME']
random.Random(SEED).shuffle(ORDER)
N=21480
FUNIT=u.kilojoule_per_mole/u.nanometer
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def sig(*arr):
    h=hashlib.sha256()
    for a in arr:h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
    return h.hexdigest()
def point(q,x,b,t):
    return (q,x,b,float(t),sig(b,x))
def inputs():
    assert __debug__ and mm.__version__.startswith('8.5')
    for p,v in EXPECT.items():assert sha(p)==v,p.name
    frames=[]
    with np.load(XML/'snapshots.npz') as a:
        x,b,t=[a[k][15:20] for k in ('positions_nm','box_vectors_nm','times_ps')]
        assert sig(x)=='0cb65c1fd3c93a5575e60649a4c36ebe9e4af298c73282f280f499489bc97be2'
        assert sig(b)=='ad224395d73beab632ad1bed198b4b38a4fb5aa0eb113b97fd55b601d7b2610d'
        assert sig(t)=='b566aaef85490ecc5f16d4fd900a6483201cfbd23a69ff05530a260f52195832'
        frames.extend(point(f'screen-{i+15}',*z) for i,z in enumerate(zip(x,b,t)))
    with np.load(HOLD) as a:
        x,b,t,m,s=[a[k] for k in ('positions_nm','box_vectors_nm','times_ps','methods','seeds')]
        frames.extend(point(f'later-{m[i]}-{s[i]}-{int(t[i])}',*z) for i,z in enumerate(zip(x,b,t)))
    assert len(frames)==len({r[-1] for r in frames})==25
    return frames
def source(key):
    tol,eps,prec,ng=SPECS[key]
    s=mm.XmlSerializer.deserialize((XML/'system.xml').read_text())
    assert s.getNumParticles()==N and all(f.getForceGroup()==0 for f in s.getForces())
    f,=[z for z in s.getForces() if isinstance(z,mm.AmoebaMultipoleForce)]
    v,=[z for z in s.getForces() if isinstance(z,mm.AmoebaVdwForce)]
    assert abs(v.getCutoffDistance().value_in_unit(u.nanometer)-1.2)<1e-10 and v.getUseDispersionCorrection()
    assert f.getNonbondedMethod()==f.PME and f.getPolarizationType()==f.Mutual
    assert abs(f.getCutoffDistance().value_in_unit(u.nanometer)-.9)<1.e-10
    f.setAEwald(0)
    f.setPmeGridDimensions((0,0,0))
    f.setReciprocalSpaceKernelType(f.ESPKernel if key=='ESP' else f.PMEKernel)
    f.setEwaldErrorTolerance(tol)
    # Isolate the multipole output for post-step reads. Verlet integrates ALL groups.
    f.setForceGroup(1)
    if key.startswith('R'):
        f.setMutualInducedMaxIterations(200)
        f.setMutualInducedTargetEpsilon(eps)
    assert abs(f.getMutualInducedTargetEpsilon()-eps)<1e-15
    assert f.getMutualInducedMaxIterations()==(200 if key.startswith('R') else 60)
    it=mm.VerletIntegrator(1*u.femtosecond)
    it.setConstraintTolerance(1e-8)
    assert (it.getIntegrationForceGroups() & 3)==3
    return s,f,it
def remaining(minimum=90):
    if time.time()+minimum>=STOP:raise TimeoutError('Insufficient time left in the approved allocation')
def log(event,**r):
    row=dict(event=event,sec=round(time.monotonic()-START,3),**r)
    with (OUT/'records.jsonl').open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
    print(row['sec'],event,r.get('tag',''),r.get('ms',''),flush=True)
def device():
    lib=ctypes.CDLL('libcuda.so.1')
    n=ctypes.c_int()
    assert lib.cuInit(0)==0 and lib.cuDeviceGetCount(ctypes.byref(n))==0 and n.value==1
    dev=ctypes.c_int()
    assert lib.cuDeviceGet(ctypes.byref(dev),0)==0
    buf=ctypes.create_string_buffer(16)
    assert lib.cuDeviceGetUuid(ctypes.byref(buf),dev)==0
    gpu='GPU-'+str(uuid.UUID(bytes=buf.raw))
    desc=subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader,nounits'],text=True).strip()
    assert 'H100 PCIe' in desc and gpu in desc,desc
    return desc
def libraries():
    paths={Path(t.split()[-1]).resolve() for t in Path('/proc/self/maps').read_text().splitlines()
           if '/libOpenMM' in t and '.so' in t}
    assert PLUG.resolve() in paths and all((C5/'amoeba_install/lib').resolve() in p.parents for p in paths)
    return {p.name:sha(p) for p in sorted(paths)}
@contextlib.contextmanager
def capture():
    records=[]
    with tempfile.TemporaryFile() as tmp:
        saved=os.dup(2)
        try:
            os.dup2(tmp.fileno(),2)
            yield records
        finally:
            os.dup2(saved,2)
            os.close(saved)
            tmp.seek(0)
            for line in tmp.read().decode(errors='replace').splitlines():
                if line.startswith('AMOEBA_ESP_C3_CONFIG '):records.append(json.loads(line.split(' ',1)[1]))
                else:print(line,file=sys.stderr)
def new(key,tag):
    remaining()
    for k in list(os.environ):
        if k.startswith(('OPENMM_AMOEBA_ESP_','OPENMM_AMOEBA_BUFFERED147_','OPENMM_ESP_','OPENMM_HIPPO_')):del os.environ[k]
    if key=='ESP':
        os.environ.update(OPENMM_AMOEBA_ESP_C3_COEFFICIENTS=str(PROF),OPENMM_AMOEBA_ESP_C3_GRID='80',
           OPENMM_AMOEBA_ESP_COULOMB_ANALYTIC='1',OPENMM_AMOEBA_ESP_COULOMB_SPLINE8='1')
    s,f,it=source(key)
    tol,eps,prec,ng=SPECS[key]
    with capture() as logs:
        c=mm.Context(s,it,mm.Platform.getPlatformByName('CUDA'),{'Precision':prec})
        c.setState(STATE)
        c.setTime(0.)
        c.setStepCount(0)
    if key=='ESP':
        assert logs and all(all(v.get(k)==w for k,w in PROOF.items()) for v in logs),logs
    else:assert not logs
    a,x,y,z=f.getPMEParametersInContext(c)
    assert x==y==z and (x==ng if ng else x>441),(key,x,y,z)
    assert (key=='ESP')==(f.getReciprocalSpaceKernelType()==f.ESPKernel)
    assert c.getPlatform().getPropertyValue(c,'Precision')==prec
    libs=libraries()
    assert libs[PLUG.name]==EXPECT[PLUG]
    if 'previous' in new.__dict__:assert libs==new.previous
    else:
        new.previous=libs
        log('libraries',sha256=libs)
    log('context',tag=tag,key=key,n=int(x),alpha=float(a),spatial=tol,solver=eps,precision=prec,
        force_group=f.getForceGroup(),integration_mask=it.getIntegrationForceGroups(),proof=PROOF if logs else None)
    return s,f,it,c
def observe(f,c):
    total,multi=[c.getState(getForces=True,getEnergy=True,groups=i).getForces(asNumpy=True).value_in_unit(FUNIT) for i in [-1,2]]
    ans=np.asarray([multi,np.asarray(f.getInducedDipoles(c),dtype=float),total],dtype=np.float64)
    assert ans.shape==(3,N,3) and np.isfinite(ans).all()
    return ans
def write_npz(name,**data):
    fp=OUT/(name+'.npz')
    with fp.open('xb') as f:np.savez_compressed(f,**data)
    log('archive',tag=name,sha256=sha(fp))
def static(key,frames,phase):
    tag=phase+'-'+key
    s,f,it,c=new(key,tag)
    result=[]
    for j,(id_,x,b,t,digest) in enumerate(frames):
        remaining()
        c.setPeriodicBoxVectors(*(mm.Vec3(*v)*u.nanometer for v in b))
        c.setPositions(x*u.nanometer)
        c.setTime(t*u.picosecond)
        result.append(observe(f,c))
        if j in (0,4,len(frames)-1):log('evaluated',tag=tag,frames=j+1)
    del c,it,f,s
    gc.collect()
    write_npz(tag,ids=[z[0] for z in frames],digests=[z[4] for z in frames],vectors=np.array(result))
def timed(method,block,num):
    remaining(160)
    tag=f'pair{block}-{method}'
    s,f,it,c=new(method,tag)
    c.applyConstraints(1e-8)
    c.applyVelocityConstraints(1e-8)
    init=c.getState(getEnergy=True,getPositions=True,getVelocities=True)
    ini=sig(init.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer),
            init.getPositions(asNumpy=True).value_in_unit(u.nanometer),
            init.getVelocities(asNumpy=True).value_in_unit(u.nanometer/u.picosecond))
    it.step(1000)
    warm=c.getState(getEnergy=True)
    start=time.perf_counter()
    it.step(5000)
    final=c.getState(getEnergy=True)
    seconds=time.perf_counter()-start
    assert c.getStepCount()==6000 and np.isfinite([z.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) for z in [init,warm,final]]).all()
    end=c.getState(getPositions=True,getVelocities=True)
    x=end.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    v=end.getVelocities(asNumpy=True).value_in_unit(u.nanometer/u.picosecond)
    b=end.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    t=end.getTime().value_in_unit(u.picosecond)
    assert abs(t-6)<1e-6 and np.isfinite(v).all()
    row=point(tag,x,b,t)
    y=observe(f,c)
    del c,it,f,s
    gc.collect()
    log('timing',tag=tag,block=block,order=num,method=method,seconds=seconds,ms=seconds/5,
        warmup=1000,steps=5000,origin=ini,endpoint=row[-1],time_ps=t)
    return row,v,y
def run():
    global STATE,START,OUT,STOP
    START=time.monotonic()
    frames=inputs()
    STATE=mm.XmlSerializer.deserialize((XML/'state.xml').read_text())
    if sys.argv[1:]==['--check']:
        for k in SPECS:source(k)
        print('CPU preflight passed',len(frames),ORDER,mm.__version__,flush=True)
        return
    assert sys.argv[1:]==['--run'] and os.getenv('SLURM_RESTART_COUNT','0')=='0'
    STOP=int(os.environ['ESP_POL_JOB_END'])
    assert 0 < STOP-time.time() <= 4801
    OUT=HERE/('job-'+os.environ['SLURM_JOB_ID'])
    OUT.mkdir()
    gpu=device()
    log('begin',device=gpu,job=os.environ['SLURM_JOB_ID'],version=mm.__version__,seed=SEED,order=ORDER,
        sources={p.name:sha(p) for p in [*EXPECT,Path(__file__),HERE/'run.sbatch']},
        channels=['multipole_force_kJ_per_mol_nm','induced_dipole_e_nm','total_force_kJ_per_mol_nm'],
        pretest=len(frames),threshold=1e-4,secondary=1.3e-5)
    for key in ('PME','ESP','R7','R8'):static(key,frames,'before')
    remaining(max(850,int(1.55*(time.monotonic()-START)+775)))
    end=[]
    for block,first in enumerate(ORDER,1):
        for num,m in enumerate((first,'ESP' if first=='PME' else 'PME'),1):
            row,v,y=timed(m,block,num)
            end.append((row,v,y))
            if row[4] not in {r[4] for r in frames}:frames.append(row)
    write_npz('endpoints',ids=[r[0] for r,v,y in end],digests=[r[4] for r,v,y in end],
              positions_nm=[r[1] for r,v,y in end],box_vectors_nm=[r[2] for r,v,y in end],
              times_ps=[r[3] for r,v,y in end],velocities_nm_ps=[v for r,v,y in end],vectors=[y for r,v,y in end])
    for key in ('ESP','PME','R7','R8'):static(key,frames,'after')
    assert device()==gpu and libraries()==new.previous
    log('complete',device=gpu,unique=len(frames),timed=10)
if __name__=='__main__':run()

