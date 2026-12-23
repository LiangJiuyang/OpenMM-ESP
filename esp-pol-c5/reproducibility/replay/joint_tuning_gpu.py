"""Reproduce the additional AMOEBA plugin edits and replay selected CUDA calculations.
Default checks are offline. The --tree input should already pass check_tree().
"""
from pathlib import Path
import argparse,json,sys,hashlib,os
from functools import lru_cache
import numpy as np
from check import D,HERE,REV,check_tree,portable,verify,sha
from cutoffs import Environment,inputs,profile,readback,SEVEN
DATA=D/'joint'
sys.path.insert(0,str(DATA))
import joint as run
import mixed
build=json.loads((DATA/'build_inputs.json').read_text())
charge=json.loads((DATA/'charge.json').read_text())
def fingerprint(path):
    value=14695981039346656037
    for byte in Path(path).read_bytes():
        value=((value^byte)*1099511628211)&0xFFFFFFFFFFFFFFFF
    return f'fnv1a64:{value:016x}'
def offline():
    verify()
    for k,h in build['sources'].items():assert sha(DATA/k)==h,k
    assert charge['profile_sha256']==sha(DATA/'charge.profile')
    assert charge['table_sha256']==sha(DATA/'charge.h')
    assert fingerprint(DATA/'charge.profile') in (DATA/'charge.h').read_text()
    assert fingerprint(profile)==build['profile_fingerprint']
    assert readback['loaded_file_fingerprint']==fingerprint(profile)
    print('Two profiles and all plugin inputs verified.')
def sources(tree,apply=False):
    check_tree(tree)
    key='plugins/amoeba/platforms/common/src/'
    paths=[tree/(key+n) for n in ['AmoebaCommonKernels.cpp','AmoebaCommonKernels.h','HippoC3Coefficients.h',
                                  'AmoebaC3P5Coefficients.h','P4Window.h','ChargeTable.h']]
    assert all(p.resolve().is_relative_to(tree.resolve()) and not p.is_symlink() for p in paths)
    assert not any(p.exists() for p in paths[-2:])
    def gate(k):
        return '('+' && '.join('std::abs(%s-%.2f)>1e-12'%(k,i/100) for i in (55,60,70,80,90,120))+')'
    a,b,c,d=[p.read_text() for p in paths[:4]]
    a=mixed.one(a,'(std::abs(cutoffDistance-0.9) > 1e-12 && std::abs(cutoffDistance-0.7) > 1e-12)',gate('cutoffDistance'))
    d=mixed.one(d,'(std::abs(cutoff-.9)>1e-12 && std::abs(cutoff-.7)>1e-12)',gate('cutoff'))
    parts=[*mixed.host(a,b,c,fingerprint(DATA/'charge.profile')),d,(DATA/'P4Window.h').read_text(),
             (DATA/'charge.h').read_text().replace('namespace hippoC5NearData','namespace chargeNearData')]
    expected={**REV['A_overlay'],**{k:portable(v) for k,v in build['rendered'].items() if '/' in k}}
    for p,t in zip(paths,parts):assert hashlib.sha256(t.encode()).hexdigest()==expected[key+p.name],p
    print('All six edits match the recorded digests after the changes listed in portable_sources.json.')
    if apply:
        for p,t in zip(paths,parts):p.write_text(t)
        for k,v in expected.items():assert sha(tree/k)==v,k
        print('Verified',len(expected),'sources for a new build.')
def load_frames(path):
    with np.load(path,allow_pickle=False) as f:
        return tuple(f[k] for k in ('positions_nm','box_vectors_nm','times_ps'))
def init(output):
    import openmm
    from openmm import unit
    output.mkdir(parents=True,exist_ok=False)
    run.mm,run.unit=openmm,unit
    Environment.fingerprint=staticmethod(fingerprint)
    run.load,run.proto,run.proof=inputs,Environment,dict(readback,coefficient_path=profile)
    run.OUT=output
    os.environ.pop('JOINT_TEST4',None)
    os.environ.pop('JOINT_PROFILE',None)
    if not os.environ.get('ESP_POL_JOB_END'):os.environ['ESP_POL_JOB_END']=str(2**62)
def gpu(which,output):
    init(output)
    records=[json.loads(line) for line in (DATA/'measurements.jsonl').read_text().splitlines()]
    frozen,=[a['cross'] for a in records if a['kind']=='frozen']
    if which=='gradients':
        for k,_ in run.ORACLE:run.gradient(k)
    if which in ('initial','holdout'):
        if which=='initial':
            frames=tuple(np.concatenate(a) for a in zip(inputs(run.A)[2],load_frames(SEVEN/'holdout.npz')))
        else:frames=load_frames(DATA/'holdout.npz')
        points=[r for r in records if r['kind']=='screen' and r['stage']==which]
        base=run.refs(frames,which,[a['k'][1] for a in points])
        for a in points:
            k=tuple(a['k'])
            t=run.screen(k,frames,base,which)
            print('replayed and recorded decisions',k,t,(a['ok'],a['cross']))
    if which=='timing':
        for t in records:
            if t['kind']=='timing' and t['stage']=='full':run.speed(tuple(t['k']),'full',t['block'],t['index'])
    if which=='profile':
        for t in records:
            if t['kind']=='profile':run.profile(tuple(t['k']))
    if which=='trajectories':
        for seed in run.SEEDS:
            with np.load(DATA/f'start-{seed}.npz') as a:
                for method,k in frozen.items():
                    (x,B,t),_,_=run.generate(tuple(k),seed,(a['x'],a['box']),a['v'])
                    np.savez_compressed(output/f'{method}-{seed}.npz',positions_nm=x,box_vectors_nm=B,times_ps=t)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--tree',type=Path)
    modes.add_argument('--repeat',choices=['initial','holdout','timing','profile','gradients','trajectories'])
    p.add_argument('--apply',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    offline()
    if args.tree:sources(args.tree,args.apply)
    elif args.repeat:
        if not args.out:p.error('--repeat needs a fresh --out directory')
        gpu(args.repeat,args.out)
