"""AMOEBA C5. Joint mesh, scalar, assignment and cutoff search. Cutoffs in hundredths of a nm. Run only in the approved single-GPU job."""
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
GRIDS={55:([96,108],[108,112,120,126]),60:([90,96],[96,100,108,126]),
       70:([72,81],[84,90,96,108]),80:([60,70],[72,75,84,96])}
BETA=[3.117878444670699,3.22]
# ESP index j = 2*(charge objective) + (four-point induced pair).
METHODS=('ESP','PME')
FIELDS=('multipole','dipoles','total')
KEYS=[(m,r,n,j) for r,g in GRIDS.items() for i,m in enumerate(METHODS) for n in g[i] for j in range(2 if i else 4)]
assert len(KEYS)==len(set(KEYS))==64
PRIOR=[('ESP',60,90,0),('PME',70,108,0)]
SEEDS=[837291,164703]
rng=random.Random(20261221)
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
    rc=r/100.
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
        if j>=2:os.environ['OPENMM_AMOEBA_ESP_C3_COEFFICIENTS']=str(HERE/'charge.profile')
        if j%2:os.environ['OPENMM_AMOEBA_ESP_MIX4']='1'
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
        if sys.argv[1]!='old':
            want.update(P_induced_pair=5-j%2,P_cross=5,P4_readback=bool(j%2))
            if j>=2:
                want.update(coefficient_path=str(HERE/'charge.profile'),coefficient_id='A21ChargeFitC5',
                    spline_fingerprint=json.loads((HERE/'charge.json').read_text())['table_fingerprint'],
                    loaded_file_fingerprint=proto.fingerprint(HERE/'charge.profile'))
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
    if m=='ESP':
        meta.update(assignment=5-j%2,fit='charge' if j>=2 else 'rank',proofs=len(conf),
             profile=want['loaded_file_fingerprint'],table=want['spline_fingerprint'])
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
def refs(frames,stage,radii):
    values={}
    for r in [120]+sorted(set(radii)) :
        x,meta=measure(('ref',r,0,0),frames)
        values[r]=x
        log('reference',stage=stage,k=r,meta=meta,vs_common=errors(x,values[120]).tolist(),sha256=digest(x.tobytes()))
        gc.collect()
    return values
def screen(k,frames,base,stage):
    x,meta=measure(k,frames)
    if stage=='holdout':
        t=OUT/('outputs-'+k[0]+'.npz')
        np.savez_compressed(t,mixed=x,same=base[k[1]],common=base[120])
        log('vectors',k=k,sha256=digest(t.read_bytes()))
    a=errors(x,base[k[1]])
    b=errors(x,base[120])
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
    for case,k in [(A,('ESP',90,60,0)),(L,('ESP',70,96,0))]:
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
ORACLE=[(('ESP', 60, 96, 0), [7.58958829208988e-05, 6.156372131929411e-05]), (('ESP', 60, 96, 1), [7.405950870253775e-05, 8.495079293733903e-05]), (('ESP', 60, 90, 2), [7.942644586285743e-05, 6.555153920390846e-05]), (('ESP', 60, 90, 3), [7.705501192174262e-05, 9.514940765006223e-05])]

def prepare():
    previous=HERE.parent/'a21_scan_rc7_20261220'/'job-7747718'/'holdout.npz'
    assert digest(previous.read_bytes())=='f872b2c329d8123cfa2982b80643094096317a5db04bd17d3ea37ad2631fa5e5'
    with np.load(previous) as h:
        assert h['seeds'].tolist()==[498612]*5+[730219]*5
        extra=tuple(h[n] for n in ['positions_nm','box_vectors_nm','times_ps'])
    return tuple(np.concatenate(a) for a in zip(load(A)[2],extra))

from contextlib import contextmanager
@contextmanager
def capture(fd):
    import ctypes
    lines=[]
    libc=ctypes.CDLL(None)
    with tempfile.TemporaryFile() as tmp:
        libc.fflush(None)
        save=os.dup(fd)
        try:
            os.dup2(tmp.fileno(),fd)
            yield lines
        finally:
            libc.fflush(None)
            os.dup2(save,fd)
            os.close(save)
            tmp.seek(0)
            lines.extend(tmp.read().decode(errors='replace').splitlines())

def gradient(k):
    # Derivative of the complete multipole potential. Re-solve both
    # polarization channels at each displacement, with constraints off.
    os.environ['JOINT_TEST4']='1'
    try:s,f,it,c,meta=setup(k,True)
    finally:os.environ.pop('JOINT_TEST4')
    mask=1<<f.getForceGroup()
    if mask>=2**31:mask-=2**32
    co,boxes,ts=load(A)[2]
    x=co[0]
    c.setPeriodicBoxVectors(*(mm.Vec3(*row)*unit.nanometer for row in boxes[0]))
    c.setPositions(x*unit.nanometer)
    with capture(2) as lines:
        st=c.getState(getEnergy=True,getForces=True,groups=mask)
    checks=[[float(a) for a in line.split()[1:]] for line in lines if line.startswith('JOINT_RECIP ')]
    for line in lines:
        if not line.startswith('JOINT_RECIP '):print(line,file=sys.stderr)
    if k[-1]%2:assert len(checks)>=1 and max(x[2] for x in checks)<2.e-6,checks
    F=st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    direction=F/np.sqrt(np.mean(F**2))
    slope=-np.sum(F*direction)
    rows=[]
    for h in (.0002,.0001,.00005):
        E=[]
        for sign in (1,-1):
            c.setPositions((x+sign*h*direction)*unit.nanometer)
            E.append(c.getState(getEnergy=True,groups=mask).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        estimate=(E[0]-E[1])/(2*h)
        rows.append([h,*E,estimate,abs(estimate/slope-1)])
    log('gradient',k=k,meta=meta,reciprocity=checks,slope=slope,rows=rows)
    assert np.isfinite(rows).all() and max(r[-1] for r in rows)<5e-4,rows

def selfcheck():
    regression('new')
    for k in [('ESP',60,96,0),('ESP',60,96,1),('ESP',60,90,2),('ESP',60,90,3)]:
        gradient(k)
        gc.collect()
    # Independent CPU calculations at the first A-21k frame, common reference.
    frames=tuple(t[:1] for t in load(A)[2])
    ref,_=measure(('ref',120,0,0),frames)
    for k,target in ORACLE:
        x,meta=measure(tuple(k),frames)
        err=errors(x,ref)[0,:2]
        log('oracle',k=k,meta=meta,expected=target,observed=err.tolist())
        assert np.max(np.abs(err-target))<1.e-6,(err,target)
    log('ready',stage='selfcheck')

def profile(k):
    checktime(25)
    os.environ['JOINT_PROFILE']='1'
    try:
        with capture(1) as lines:
            s,f,it,c,meta=setup(k,False)
            it.step(140)
            c.getState(getEnergy=True)
    finally:os.environ.pop('JOINT_PROFILE')
    fields={}
    for line in lines:
        if line.startswith('amoeba_pme_profile_'):
            name,v=line[len('amoeba_pme_profile_'):].split('=',1)
            if name.endswith('_ms') or name=='iterative_calls':
                fields.setdefault(name,[]).append(float(v))
    assert 'fixed_fft_ms' in fields and 'iterative_calls' in fields and all(len(v)==32 for v in fields.values()),[(n,len(v)) for n,v in fields.items()]
    keep=['total_direct_ms','fixed_spread_ms','initial_induced_spread_kernel_ms','iterative_recip_spread_kernel_ms',
         'fixed_fft_ms','initial_induced_fft_ms','iterative_recip_fft_ms','fixed_recip_target_ifft_ms',
         'initial_induced_target_ifft_ms','iterative_recip_target_ifft_ms','fixed_recip_target_recover_ms',
         'initial_induced_target_recover_ms','iterative_recip_target_recover_ms','iterative_calls',
         'iterative_diis_ms','cache_ms','iterative_recip_bin_build_ms','total_measured_ms','total_reciprocal_ms',
         'iterative_recip_convolution_ms','initial_induced_convolution_ms','fixed_recip_convolution_ms']
    log('profile',k=k,meta=meta,records={n:fields[n] for n in keep})

def generate(k,seed,start,initial_v):
    s,f,it,c,meta=setup(k,False)
    x,B=start
    c.setPeriodicBoxVectors(*(mm.Vec3(*row)*unit.nanometer for row in B))
    c.setPositions(x*unit.nanometer)
    c.applyConstraints(1e-8)
    vs=unit.nanometer/unit.picosecond
    if initial_v is None:
        c.setVelocitiesToTemperature(300*unit.kelvin,seed)
        c.applyVelocityConstraints(1e-8)
    else:c.setVelocities(initial_v*vs)
    state=c.getState(getPositions=True,getVelocities=True)
    v=state.getVelocities(asNumpy=True).value_in_unit(vs)
    origin=state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    log('initial',k=k,seed=seed,x=digest(origin.tobytes()),v=digest(v.tobytes()))
    xyz=[];box=[];ts=[];energies=[]
    for i in range(101):
        if i:
            checktime(10)
            it.step(1000)
        save=(i>0 and i%20==0)
        fr=c.getState(getPositions=save,getEnergy=True)
        t=fr.getTime().value_in_unit(unit.picosecond)
        assert abs(t-i)<1.e-6 and c.getStepCount()==i*1000
        energies.append(float((fr.getPotentialEnergy()+fr.getKineticEnergy()).value_in_unit(unit.kilojoule_per_mole)))
        assert np.isfinite(energies[-1])
        if save:
            xyz.append(fr.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
            box.append(fr.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
            ts.append(t)
            assert np.all(np.isfinite(xyz[-1]))
            log('trajectory',k=k,meta=meta,seed=seed,time_ps=t,energy=energies[-1])
    log('nve',k=k,seed=seed,energies=energies)
    return (np.asarray(xyz),np.asarray(box),np.asarray(ts)),origin,v

def select(shortlist,trials):
    chosen=[]
    def take(k):
        if k in shortlist and k not in chosen and len(chosen)<12:chosen.append(k)
    for r in GRIDS:
        for m in METHODS:
            candidates=[k for k in shortlist if k[:2]==(m,r)]
            if candidates:take(min(candidates,key=trials.get))
    for k in PRIOR:take(k)
    # Match P at identical grid, cutoff and fit. Prioritize the fastest
    # eligible ESP finalists, then the fastest remaining complete pairs.
    def mate(k):return (*k[:3],k[3]^1)
    for k in sorted([k for k in chosen if k[0]=='ESP'],key=trials.get):take(mate(k))
    for k in sorted([k for k in shortlist if k[0]=='ESP' and mate(k) in shortlist],key=trials.get):
        if len(chosen)<=10 and k not in chosen and mate(k) not in chosen:
            take(k);take(mate(k))
    return chosen

def run():
    assert int(os.environ.get('SLURM_RESTART_COUNT',0))==0
    log('plan',fields=FIELDS,beta=BETA,grids=GRIDS,script=digest(Path(__file__).read_bytes()),seeds=SEEDS,
        inputs=inputs,job=os.environ['SLURM_JOB_ID'],version=mm.__version__,limit=int(os.environ['ESP_POL_JOB_END']))
    selfcheck()
    frames=prepare()
    train=refs(frames,'initial',GRIDS)
    checks={}
    for k in order(KEYS):
        checks[k]=screen(k,frames,train,'initial')
        gc.collect()
    del train
    shortlist=order(k for k in KEYS if checks[k][1])
    log('eligible',settings=shortlist,n=len(shortlist))
    trials={}
    for j,k in enumerate(shortlist):
        trials[k]=speed(k,'pilot',0,j)
        gc.collect()
    chosen=select(shortlist,trials)
    log('finalists',settings=chosen)
    assert 2<=len(chosen)<=12 and len(set(k[0] for k in chosen))==2
    times={k:[] for k in chosen}
    for i in range(3):
        for j,k in enumerate(order(chosen)):
            times[k].append(speed(k,'full',i,j))
            gc.collect()
    cross={m:min([k for k in chosen if k[0]==m],key=lambda k:np.mean(times[k])) for m in METHODS}
    log('frozen',settings=chosen,cross=cross,timings=[(k,times[k]) for k in chosen])
    for k in order(chosen):
        try:profile(k)
        except Exception as exc:log('profile_error',k=k,reason=str(exc)[:600])
        gc.collect()
    generated=[];methods=[];seeds=[]
    for seed,index in zip(SEEDS,[9,14]):
        initial=None
        for m in order(METHODS):
            out,x,v=generate(cross[m],seed,(frames[0][index],frames[1][index]),initial)
            if initial is None:
                initial=v
                x0=x
                np.savez_compressed(OUT/('start-%d.npz'%seed),x=x,v=v,box=frames[1][index])
            else:
                assert np.max(abs(v-initial))<1.e-7 and np.max(abs(x-x0))<1.e-7
                log('paired',seed=seed,dx=float(np.max(abs(x-x0))),dv=float(np.max(abs(v-initial))))
            generated.append(out)
            methods.extend([m]*5);seeds.extend([seed]*5)
            np.savez_compressed(OUT/'holdout.npz',positions_nm=np.concatenate([a[0] for a in generated]),
                box_vectors_nm=np.concatenate([a[1] for a in generated]),times_ps=np.concatenate([a[2] for a in generated]),
                seeds=seeds,methods=methods)
            gc.collect()
    frames=tuple(np.concatenate(a) for a in zip(*generated))
    log('holdout',sha256=digest((OUT/'holdout.npz').read_bytes()))
    valid=refs(frames,'holdout',[k[1] for k in cross.values()])
    results=[(k,screen(k,frames,valid,'holdout')) for k in cross.values()]
    log('complete',frozen=cross,checks=results)
if __name__=='__main__':
    import openmm as mm
    from openmm import unit
    from esp_pol_c5 import amoeba as proto
    proof=proto.expected_proof(A)
    OUT=HERE/('job-'+os.environ['SLURM_JOB_ID'])
    if sys.argv[1]=='old':regression('old')
    elif sys.argv[1]=='go':run()
    else:raise ValueError(sys.argv[1])
