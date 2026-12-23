"""AMOEBA C5. Equal-budget seven-cutoff scan. Run only in the approved single-GPU job."""
from pathlib import Path
from functools import lru_cache
import gc,hashlib,json,math,os,random,subprocess,sys,tempfile,time
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREP=ROOT/'results/MD_7421179/prepared'
A,L='A-21k','L1'
inputs={A:('bad22259376ee8676c2b8adc72dcfecd3fd616d007e0f68503f2daef788715b6','42a9b6aec941b855520523db8c8f43834abbe1afa1242d2013ce27de626c3447','0cb65c1fd3c93a5575e6','ad224395d73beab632ad'),
 L:('3e1735219606c365c1e8742a365fb1be5fcc83212653d0464b61284f1553745a','c6dcf33cd951b15b64f77f1c6ed56866106fc9e2ff0748e8c0c69216cfcc047e','cd6be307da07f2dd1163','917564b94ae3c47d8055')}
GRIDS={
6:([60,72,75,81,84,90,96,108],[126,144,150,168]),
7:([50,63,64,70,72,75,81,90],[108,125,128,144]),
8:([45,54,56,60,63,70,72,81],[96,108,112,126]),
9:([40,48,50,54,56,60,64,72],[84,96,100,112]),
10:([36,42,45,49,50,54,56,64],[75,84,90,100]),
11:([32,40,42,45,48,49,54,60],[70,80,81,90]),
12:([30,36,40,42,45,48,49,54],[63,72,75,84])}
BETA=[2.918423065872431,3.117878444670699]
METHODS=('ESP','PME')
FIELDS=('multipole','dipoles','total')
KEYS=[(m,r,n,j) for r,g in GRIDS.items() for i,m in enumerate(METHODS) for n in g[i] for j in range(i+1)]
assert len(KEYS)==len(set(KEYS))==112
rng=random.Random(20261220)
START=time.time()
def checktime(extra=0):
    if time.time()+extra+75>=int(os.environ['ESP_POL_JOB_END']):
        log('limit',reserve=extra)
        raise SystemExit(4)
def digest(b):return hashlib.sha256(b).hexdigest()
def log(kind,**row):
    line=json.dumps(dict(kind=kind,elapsed_s=round(time.time()-START,3),**row),allow_nan=False,separators=(',',':'))
    with (OUT/'measurements.jsonl').open('a') as f:f.write(line+'\n')
    print(kind,row.get('k',row.get('stage','')),row.get('ms',''),row.get('ok',''),round(time.time()-START,1),flush=True)
def order(a):
    a=list(a)
    rng.shuffle(a)
    return a
@lru_cache(None)
def load(case):
    p=PREP/case
    system,state=[(p/(u+'.xml')).read_bytes() for u in ('system','state')]
    assert (digest(system),digest(state))==inputs[case][:2]
    with np.load(p/'snapshots.npz') as f:
        co,box,t=[np.array(f[k][15:20]) for k in ('positions_nm','box_vectors_nm','times_ps')]
    assert (digest(co.tobytes())[:20],digest(box.tobytes())[:20])==inputs[case][2:]
    return system.decode(),state.decode(),(co,box,t)
def setup(k,static,case=A):
    m,r,n,j=k
    ref=m=='ref'
    rc=r/10.
    s,st,_=load(case)
    sysmm=mm.XmlSerializer.deserialize(s)
    state=mm.XmlSerializer.deserialize(st)
    f,=[z for z in sysmm.getForces() if isinstance(z,mm.AmoebaMultipoleForce)]
    assert f.getNonbondedMethod()==f.PME and f.getPolarizationType()==f.Mutual
    assert abs(float(f.getMutualInducedTargetEpsilon())-(1e-6 if case==A else 1e-5))<1e-12
    f.setCutoffDistance(rc*unit.nanometer)
    f.setAEwald(0.)
    f.setPmeGridDimensions((0,0,0))
    f.setReciprocalSpaceKernelType(f.ESPKernel if m=='ESP' else f.PMEKernel)
    f.setEwaldErrorTolerance(1e-7 if ref else 1e-5)
    if ref:
        f.setMutualInducedMaxIterations(200)
        f.setMutualInducedTargetEpsilon(1e-8)
    elif m=='PME':
        f.setAEwald(BETA[j]/rc)
        f.setPmeGridDimensions((n,n,n))
    if static:
        used={z.getForceGroup() for z in sysmm.getForces()}
        for z in sysmm.getForces():
            if hasattr(z,'getReciprocalSpaceForceGroup'):used.add(z.getReciprocalSpaceForceGroup())
        g=max(set(range(32))-used)
        f.setForceGroup(g)
    for key in list(os.environ):
        if key.startswith(proto.ENV_KEYS):del os.environ[key]
    if m=='ESP':
        os.environ.update(proto.c5_env(A))
        os.environ['OPENMM_AMOEBA_ESP_C3_GRID']=str(n)
    it=mm.VerletIntegrator(.001*unit.picoseconds)
    if not static:it.setConstraintTolerance(1e-8)
    prec='double' if ref else 'mixed'
    with tempfile.TemporaryFile() as tmp:
        save=os.dup(2)
        try:
            os.dup2(tmp.fileno(),2)
            ctx=mm.Context(sysmm,it,mm.Platform.getPlatformByName('CUDA'),{'Precision':prec})
        finally:
            os.dup2(save,2)
            os.close(save)
            tmp.seek(0)
            evidence=tmp.read().decode(errors='replace').splitlines()
            for ln in evidence:
                if not ln.startswith(proto.CONFIG_TAG):print(ln,file=sys.stderr)
    if m=='ESP':
        want={**proof,'cutoff_nm':rc,'electrostatic_grid':[n]*3}
        conf=[json.loads(ln[len(proto.CONFIG_TAG):]) for ln in evidence if ln.startswith(proto.CONFIG_TAG)]
        assert len(conf)>0 and all(all(v.get(key)==value for key,value in want.items()) for v in conf),conf
    ctx.setState(state)
    ctx.setStepCount(0)
    ctx.setTime(0.)
    al,x,y,z=f.getPMEParametersInContext(ctx)
    al=float(al)
    assert x==y==z and (ref or x==n),(k,x,y,z)
    if not ref:
        assert abs(al-(0 if m=='ESP' else BETA[j]/rc))<1e-8,(k,al)
    dist=f.getCutoffDistance()
    dist=float(dist.value_in_unit(unit.nanometer) if hasattr(dist,'value_in_unit') else dist)
    assert abs(dist-rc)<1e-10
    meta=dict(N=int(x),alpha=al,solver=float(f.getMutualInducedTargetEpsilon()),precision=prec,
        cutoff_nm=dist,verified_c5=(m=='ESP'))
    if not static:
        ctx.applyConstraints(1e-8)
        ctx.applyVelocityConstraints(1e-8)
        energy=ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        assert math.isfinite(energy)
    return sysmm,f,it,ctx,meta
def measure(k,frames,case=A):
    checktime()
    s,f,it,c,meta=setup(k,True,case)
    mask=1<<f.getForceGroup()
    if mask>=2**31:mask-=2**32
    co,boxes,ts=frames
    rows=[]
    for x,box,t in zip(co,boxes,ts):
        c.setPeriodicBoxVectors(*(mm.Vec3(*row)*unit.nanometer for row in box))
        c.setPositions(x*unit.nanometer)
        c.setTime(float(t)*unit.picosecond)
        total,multi=[c.getState(getForces=True,getEnergy=True,groups=g).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer) for g in (-1,mask)]
        dip=np.asarray(f.getInducedDipoles(c),dtype=float)
        rows.append(np.array([multi,dip,total]))
    a=np.array(rows)
    assert a.shape==(len(ts),3,s.getNumParticles(),3) and np.all(np.isfinite(a))
    return a,meta
def errors(v,ref):
    norm=lambda x:np.sqrt(np.sum(x*x,axis=(2,3)))
    err=norm(v-ref)/norm(ref)
    assert np.isfinite(err).all()
    return err
def refs(frames,stage):
    values={}
    for r in [12,9,7,6,8,10,11]:
        x,meta=measure(('ref',r,0,0),frames)
        values[r]=x
        log('reference',stage=stage,k=r,meta=meta,vs_common=errors(x,values[12]).tolist(),sha256=digest(x.tobytes()))
        gc.collect()
    return values
def screen(k,frames,base,stage):
    x,meta=measure(k,frames)
    a=errors(x,base[k[1]])
    b=errors(x,base[12])
    ok=bool(np.max(a[:,:2])<=1e-4)
    cross=ok and bool(np.max(b[:,:2])<=1e-4)
    log('screen',stage=stage,k=k,meta=meta,within=a.tolist(),common=b.tolist(),ok=ok,cross=cross,
        total_within=bool(a.max()<=1e-4),total_cross=bool(max(a.max(),b.max())<=1e-4))
    return ok,cross
def speed(k,stage,block,index):
    quick=stage=='pilot'
    checktime(20 if quick else 50)
    s,f,it,c,meta=setup(k,False)
    warm,steps=(500,1000) if quick else (1000,5000)
    it.step(warm)
    warm_state=c.getState(getEnergy=True)
    start=time.perf_counter()
    it.step(steps)
    final=c.getState(getEnergy=True)
    ms=1000*(time.perf_counter()-start)/steps
    assert c.getStepCount()==warm+steps
    for reading in [warm_state,final]:
        for v in [reading.getPotentialEnergy(),reading.getKineticEnergy()]:
            assert math.isfinite(v.value_in_unit(unit.kilojoule_per_mole))
    log('timing',stage=stage,block=block,index=index,k=k,meta=meta,warmup=warm,steps=steps,ms=ms)
    return ms
def mapping(which):
    plugin=Path(os.environ['OPENMM_PLUGIN_DIR'])/'libOpenMMAmoebaCUDA.so'
    cfg=HERE/'build.json' if which=='new' else HERE.parent/'amoeba_build.json'
    expected=json.loads(cfg.read_text())['libraries'][str(plugin)]
    assert expected==digest(plugin.read_bytes())
    assert str(plugin.resolve()) in Path('/proc/self/maps').read_text()
    return expected
def regression(which):
    lib=mapping(which)
    for case,k in [(A,('ESP',9,60,0)),(L,('ESP',7,96,0))]:
        y,meta=measure(k,load(case)[2],case)
        p=Path(os.environ['TMPDIR'])/('old-'+case+'.npy')
        if which=='old':
            np.save(p,y)
            log('baseline',k=k,case=case,lib=lib,meta=meta)
        else:
            changes=errors(y,np.load(p))
            # Mixed precision reductions may vary. This bound is 1% of the screening target.
            log('regression',k=k,case=case,lib=lib,meta=meta,delta=changes.tolist())
            if changes.max()>1e-6:raise ValueError(('Regression mismatch',case,changes))
        gc.collect()
def generate(seed):
    # The same, fixed generator for both seeds. No winning setting enters the trajectory.
    k=('PME',9,112,1)
    s,f,it,c,meta=setup(k,False)
    c.setVelocitiesToTemperature(300*unit.kelvin,seed)
    c.applyVelocityConstraints(1e-8)
    xyz=[];box=[];ts=[];energies=[]
    for _ in range(5):
        checktime(145)
        it.step(20000)
        fr=c.getState(getPositions=True,getEnergy=True)
        t=fr.getTime().value_in_unit(unit.picosecond)
        xyz.append(fr.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        box.append(fr.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
        ts.append(t)
        energies.append(float((fr.getPotentialEnergy()+fr.getKineticEnergy()).value_in_unit(unit.kilojoule_per_mole)))
        assert np.isfinite(energies[-1]) and np.all(np.isfinite(xyz[-1]))
        log('trajectory',k=k,meta=meta,seed=seed,time_ps=t,energy=energies[-1])
    return np.asarray(xyz),np.asarray(box),np.asarray(ts)
def run():
    assert int(os.environ.get('SLURM_RESTART_COUNT',0))==0
    log('plan',fields=FIELDS,beta=BETA,grids=GRIDS,script=digest(Path(__file__).read_bytes()),
        inputs=inputs,readback=proof,job=os.environ['SLURM_JOB_ID'],version=mm.__version__)
    regression('new')
    frames=load(A)[2]
    train=refs(frames,'initial')
    checks={}
    for k in order(KEYS):
        checks[k]=screen(k,frames,train,'initial')
        gc.collect()
    del train
    shortlist=order(k for k in KEYS if checks[k][0])
    log('eligible',settings=shortlist,n=len(shortlist))
    trials={}
    for j,k in enumerate(shortlist):
        trials[k]=speed(k,'pilot',0,j)
        gc.collect()
    chosen=[]
    for r in GRIDS:
        for m in METHODS:
            eligible=[k for k in shortlist if k[:2]==(m,r)]
            if eligible:
                chosen.append(min(eligible,key=lambda k:trials[k]))
    log('finalists',settings=chosen,passed_common=[k for k in chosen if checks[k][1]])
    assert len(chosen)<=14
    times={k:[] for k in chosen}
    for i in range(3):
        for j,k in enumerate(order(chosen)):
            times[k].append(speed(k,'full',i,j))
            gc.collect()
    cross={}
    for m in METHODS:
        candidates=[k for k in chosen if k[0]==m and checks[k][1]]
        if candidates:cross[m]=min(candidates,key=lambda k:np.mean(times[k]))
    log('frozen',settings=chosen,cross=cross,timings=[(k,times[k]) for k in chosen])
    if not chosen:
        log('stop',stage='No eligible candidates')
        return
    frames=tuple(np.concatenate(x) for x in zip(generate(498612),generate(730219)))
    target=OUT/'holdout.npz'
    with target.open('xb') as f:np.savez_compressed(f,positions_nm=frames[0],box_vectors_nm=frames[1],times_ps=frames[2],seeds=np.repeat([498612,730219],5))
    log('holdout',sha256=digest(target.read_bytes()))
    valid=refs(frames,'holdout')
    results={}
    for k in order(chosen):
        results[k]=screen(k,frames,valid,'holdout')
        gc.collect()
    log('complete',frozen=cross,checks=[(k,results[k]) for k in chosen])
if __name__=='__main__':
    import openmm as mm
    from openmm import unit
    from esp_pol_c5 import amoeba as proto
    proof=proto.expected_proof(A)
    if sys.argv[1]=='check':
        assert (HERE/'install/lib/plugins/libOpenMMAmoebaCUDA.so').is_file()
        for case in inputs:
            s,st,frames=load(case)
            sysmm=mm.XmlSerializer.deserialize(s)
            assert sysmm.getNumParticles()==frames[0].shape[1]
            f,=[z for z in sysmm.getForces() if isinstance(z,mm.AmoebaMultipoleForce)]
            assert f.getNonbondedMethod()==f.PME and f.getPolarizationType()==f.Mutual
            print(case,'target',f.getMutualInducedTargetEpsilon())
            f.setCutoffDistance(.6*unit.nanometer)
            f.setAEwald(BETA[0]/.6)
            f.setPmeGridDimensions((126,126,126))
            print(f.getCutoffDistance(),f.getAEwald(),f.getPmeGridDimensions())
        print('ready',mapping('new'),len(KEYS),proof)
    else:
        OUT=HERE/('job-'+os.environ['SLURM_JOB_ID'])
        if sys.argv[1]=='old':regression('old')
        elif sys.argv[1]=='go':run()
        else:raise ValueError(sys.argv[1])
