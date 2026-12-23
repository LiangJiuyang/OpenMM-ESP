"""Paired A-21k implementation controls. Single device, no new trajectories.
Use the verified joint module, an independent installation and archived frames.
"""
import random,os,sys,json,math,time,gc,traceback
from pathlib import Path
import numpy as np
import joint as J
from joint import log,checktime,digest
SETTINGS={i:('PME',70,84,0) if i in 'ABG' else ('ESP',60,90,3 if i in 'DE' else 2) for i in 'ABCDEFG'}
PAIRS=['AD','BD','GD','BC','GF','FD','AB','BG','CF','CE','ED']
SEED=20261222
def plan():
    r=random.Random(SEED)
    def shuffled():
        a=list(SETTINGS)
        r.shuffle(a)
        return a
    test=shuffled()
    blocks=[]
    # Random permutations without repeating a slot for any implementation.
    for _ in range(100000):
        trial=shuffled()
        if all(a!=row[j] for row in blocks for j,a in enumerate(trial)):
            blocks.append(trial)
            if len(blocks)==5:break
    assert len(blocks)==5
    return test,blocks,shuffled()
def layout(a):
    p=4 if a in 'DE' else 5
    return [p,int(a!='A'),1 if a=='A' else (4 if a=='D' else 32),1 if a=='A' else p,int(a in 'FG'),0]
def context(a,static,record=False):
    checktime(18)
    os.environ['C5_CTRL']=a
    if record:os.environ['C5_RECORD']='1'
    try:
        with J.capture(2) as lines:
            result=J.setup(SETTINGS[a],static)
            sys.stderr.flush()
    finally:
        os.environ.pop('C5_CTRL',None)
        os.environ.pop('C5_RECORD',None)
    proof=[]
    for z in lines:
        if z.startswith('C5_LAYOUT '):
            q=z.split()
            assert q[1]==a
            proof.append([int(i) for i in q[2:]])
        elif not z.startswith('C5_ITER '):print(z,file=sys.stderr)
    assert proof and all(p==layout(a) for p in proof),(a,proof,layout(a))
    result[-1]['layout']=proof[0]
    return result

def position(ctx,frames,i):
    x,boxes,ts=frames
    ctx.setPeriodicBoxVectors(*(J.mm.Vec3(*row)*J.unit.nanometer for row in boxes[i]))
    ctx.setPositions(x[i]*J.unit.nanometer)
    ctx.setTime(float(ts[i])*J.unit.picosecond)

def group(f):
    mask=1<<f.getForceGroup()
    return mask if mask<2**31 else mask-2**32
def potential(state):
    return float(state.getPotentialEnergy().value_in_unit(J.unit.kilojoule_per_mole))
def energy_check(c,xyz,force,mask):
    direction=force/np.sqrt(np.mean(force**2))
    slope=float(-np.sum(force*direction))
    result=[]
    for h in [.0002,.0001,.00005]:
        e=[]
        for sign in (1,-1):
            c.setPositions((xyz+sign*h*direction)*J.unit.nanometer)
            e.append(potential(c.getState(getEnergy=True,groups=mask)))
        derivative=(e[0]-e[1])/(2*h)
        result.append([h,*e,derivative,abs(derivative/slope-1)])
    return slope,result

def evaluate(a,frames,refs,gpu_prev):
    s,f,it,c,meta=context(a,True,True)
    mask=group(f)
    out=[];pe=[];iters=[]
    for i in range(35):
        if i==15:
            # Match the separate contexts of the screening and validation records.
            del c,f,it,s
            gc.collect()
            s,f,it,c,meta2=context(a,True,True)
            assert meta2==meta and mask==group(f)
        checktime(10)
        position(c,frames,i)
        with J.capture(2) as trace:
            states=[c.getState(getForces=True,getEnergy=True,groups=g) for g in (-1,mask)]
            total,multi=[q.getForces(asNumpy=True).value_in_unit(J.unit.kilojoule_per_mole/J.unit.nanometer) for q in states]
            dip=np.asarray(f.getInducedDipoles(c),dtype=float)
        conv=[[int(v) for v in line.split()[1:]] for line in trace if line.startswith('C5_ITER ')]
        assert conv and all(x>0 and done for x,done in conv),(a,i,conv)
        iters.append([x for x,_ in conv])
        out.append(np.array([multi,dip,total]))
        pe.append([potential(q) for q in states])
    arr=np.stack(out)
    assert np.isfinite(arr).all() and arr.shape==(35,3,21480,3)
    position(c,frames,0)
    slope,fd=energy_check(c,frames[0][0],arr[0,0],mask)
    k=SETTINGS[a]
    same=J.errors(arr,refs[k[1]])
    common=J.errors(arr,refs[120])
    all_err=np.maximum(same,common)
    prev=J.errors(arr[15:],gpu_prev[k[0]]) if a in 'AD' else None
    # First gate is the declared force/dipole target. Separate derivative check
    # uses the original mixed-precision test and three displacement steps.
    passed=bool(all_err[:,:2].max()<=1e-4)
    derivative_ok=bool(max(t[-1] for t in fd)<5.e-4)
    eligible=passed and derivative_ok and (prev is None or prev.max()<1e-6)
    log('regression',k=a,meta=meta,within=same.tolist(),common=common.tolist(),maxima=all_err.max(0).tolist(),
        previous=prev.tolist() if prev is not None else None,energies=pe,iterations=iters,
        slope=slope,gradients=fd,passes=passed,derivative_ok=derivative_ok,ok=bool(eligible),digest=digest(arr.tobytes()))
    return arr,bool(eligible)
def timing(a,block,index):
    checktime(52)
    s,f,it,c,meta=context(a,False)
    it.step(1000)
    warm=c.getState(getEnergy=True)
    start=time.perf_counter()
    it.step(5000)
    final=c.getState(getEnergy=True)
    ms=1000*(time.perf_counter()-start)/5000
    assert c.getStepCount()==6000 and ms>0
    en=[[potential(q),float(q.getKineticEnergy().value_in_unit(J.unit.kilojoule_per_mole))] for q in [warm,final]]
    assert np.isfinite(en).all()
    log('timing',k=a,block=block,index=index,ms=ms,meta=meta,warmup=1000,steps=5000,energies=en)

def profile(a,frames):
    # Same input sequence for every arm. No MD steps. Evaluations 101--132.
    checktime(22)
    os.environ['JOINT_PROFILE']='1'
    try:
        with J.capture(1) as lines:
            s,f,it,c,meta=context(a,True)
            mask=group(f)
            for i in range(132):
                position(c,frames,i%35 if i<100 else i-100)
                c.getState(getEnergy=True,getForces=True,groups=mask)
            assert c.getStepCount()==0
    finally:os.environ.pop('JOINT_PROFILE')
    fields={}
    for v in lines:
        if v.startswith('amoeba_pme_profile_'):
            name,x=v[len('amoeba_pme_profile_'):].split('=',1)
            if name.endswith('_ms') or name=='iterative_calls':
                fields.setdefault(name,[]).append(float(x))
    assert 'iterative_calls' in fields and all(len(x)==32 for x in fields.values()),[(k,len(v)) for k,v in fields.items()]
    log('profile',k=a,meta=meta,records=fields,frames=list(range(32)))

def prepare():
    train=J.prepare()
    previous=J.HERE/'job-7750370'
    checks=[json.loads(x) for x in (previous/'measurements.jsonl').read_text().splitlines()]
    assert not any(x['kind'] in ('start','timing') for x in checks)
    initial={}
    for v in checks:
        if v['kind']=='reference':
            r=v['k']
            with np.load(previous/('initial-'+str(r)+'.npz')) as x: initial[r]=x['vectors']
            assert digest(initial[r].tobytes())==v['sha256']
            log('reference',k=r,stage='initial',meta=v['meta'],sha256=v['sha256'],origin_job='7750370')
    assert set(initial)=={120,60,70}
    base=J.HERE.parent/'a21_joint_p4_20261220'/'job-7749315'
    p=base/'holdout.npz'
    assert digest(p.read_bytes())=='3691306afcaddc938a0553a578e6c1811006eb658de617aec7e38e5ec1d2c3b9'
    with np.load(p) as x:
        frames=tuple(np.concatenate([f,x[name]]) for name,f in zip(('positions_nm','box_vectors_nm','times_ps'),train))
    hold={};prior={}
    for m,r,sha in [('ESP',60,'f8ee62d3630198be9b2447efa9dde77546d938fece7d2f85f7b87003c42c0605'),
                    ('PME',70,'368b68ee56405492e7cc3fe6c0e88be87e3b6f21e9c01467ac7a50e34e3b1e63')]:
        p=base/('outputs-'+m+'.npz')
        assert digest(p.read_bytes())==sha
        with np.load(p) as data:
            if 120 in hold:assert np.array_equal(hold[120],data['common'])
            else:hold[120]=data['common']
            hold[r]=data['same']
            prior[m]=data['mixed']
    assert frames[0].shape==(35,21480,3)
    ref={r:np.concatenate([initial[r],hold[r]]) for r in initial}
    log('reuse',frames=[digest(a.tobytes()) for a in frames],sha256={r:digest(x.tobytes()) for r,x in hold.items()})
    return frames,ref,prior

def archive(name,arr,baseline=None):
    data=arr if baseline is None else np.bitwise_xor(arr.view(np.uint64),baseline.view(np.uint64))
    dst=J.OUT/(name+'.npz')
    np.savez_compressed(dst,vectors=data)
    log('array',k=name,sha256=digest(dst.read_bytes()),array=digest(arr.tobytes()))
def run():
    validations,blocks,diagnostics=plan()
    assert os.environ.get('SLURM_RESTART_COUNT','0')=='0'
    log('plan',settings=SETTINGS,comparisons=PAIRS,seed=SEED,blocks=blocks,regression=validations,profile=diagnostics,
        job=os.environ['SLURM_JOB_ID'],limit=int(os.environ['ESP_POL_JOB_END']),version=J.mm.__version__,
        lib=J.mapping('new'),sha256={k:digest((J.HERE/k).read_bytes()) for k in ['joint.py','controls.py','parity.py','build5.py','run.sbatch']})
    frames,refs,prior=prepare()
    # The initial reference arrays remain in the first job directory.
    arrays={};good=[]
    for a in validations:
        try:
            x,ok=evaluate(a,frames,refs,prior)
            arrays[a]=x
            if ok:good.append(a)
        except Exception as ex:
            traceback.print_exc()
            log('error',k=a,stage='regression',reason=str(ex)[:300])
        gc.collect()
    log('checked',settings=sorted(good))
    if len(arrays)<7 or any(m not in good for m in 'AD'):
        raise RuntimeError('Stopped before timing. Verify that the original pair is reproduced.')
    for a,arr in arrays.items():
        base={'B':'A','G':'A','F':'C','E':'D'}.get(a)
        parent=arrays.get(base)
        archive(a,arr,parent)
        if parent is not None:log('paired',k=a,baseline=base,difference=J.errors(arr,parent).tolist())
    del arrays,refs,prior
    gc.collect()
    if len(arrays)<7:raise RuntimeError('Stopped before timing. Check the setup of all seven paths.')
    if not good:raise RuntimeError('No eligible implementations')
    nsteps=0
    for b,block in enumerate(blocks,1):
        for i,a in enumerate(block):
            if a not in good:continue
            checktime(55)
            nsteps+=6000
            assert nsteps<=210000
            log('start',k=a,block=b,index=i,charged_steps=nsteps)
            timing(a,b,i)
            gc.collect()
    log('timed',charged_steps=nsteps)
    for a in diagnostics:
        if a not in good:continue
        try:profile(a,frames)
        except Exception as exc:
            traceback.print_exc()
            log('error',stage='profile',k=a,reason=str(exc)[:300])
        gc.collect()
    log('complete',settings=sorted(good),steps=nsteps)

if __name__=='__main__':
    import openmm as mm
    from openmm import unit
    from esp_pol_c5 import amoeba as proto
    J.mm=mm; J.unit=unit; J.proto=proto; J.proof=proto.expected_proof(J.A)
    J.OUT=J.HERE/('job-'+os.environ['SLURM_JOB_ID'])
    for k in ['C5_CTRL','C5_RECORD','JOINT_PROFILE','JOINT_TEST4']:os.environ.pop(k,None)
    assert sys.argv[1]=='run' and len(sys.argv)==2
    run()
