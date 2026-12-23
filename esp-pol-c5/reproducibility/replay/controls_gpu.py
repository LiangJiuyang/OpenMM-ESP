"""Verify the implementation controls, reconstruct the source edits or replay on CUDA.
Use a verified two-window tree after joint_tuning_gpu.py --tree TREE --apply.
"""
from pathlib import Path
import argparse,sys,json,hashlib,gc
import numpy as np
import joint_tuning_gpu as jr
import implementation_controls as audit
from check import sha,portable
D=audit.DATA
sys.path.insert(0,str(D))
import controls as c
import attempt1
import portable_parity as parity

def sources(tree,apply=False):
    tree=tree.resolve()
    expected={**jr.REV['A_overlay'],**{k:portable(v) for k,v in jr.build['rendered'].items() if '/' in k}}
    for k,v in expected.items():
        p=tree/k
        assert not p.is_symlink() and p.resolve().is_relative_to(tree) and sha(p)==v,k
    prefix='plugins/amoeba/platforms/common/src/'
    files=[prefix+f for f in ['AmoebaCommonKernels.cpp','AmoebaCommonKernels.h','kernels/multipolePme.cc']]
    for f in files:assert (tree/f).resolve().is_relative_to(tree) and not (tree/f).is_symlink()
    host=parity.apply(*[(tree/f).read_text() for f in files])
    build=json.loads((D/'provenance.json').read_text())['rendered']
    build={k:portable(v) for k,v in build.items()}
    for k,t in zip(files,host):
        assert hashlib.sha256(t.encode()).hexdigest()==build[k]
    for k,v in build.items():
        if '/' in k and k not in files[:2]:assert sha(tree/k)==v
    print('Verified input tree, unchanged kernels and both new host files.')
    if apply:
        for k,t in zip(files,host):(tree/k).write_text(t)
        for k,v in build.items():
            if '/' in k:assert sha(tree/k)==v

def coordinates():
    frames=tuple(np.concatenate(a) for a in zip(jr.inputs(jr.run.A)[2],
               jr.load_frames(jr.SEVEN/'holdout.npz'),jr.load_frames(jr.DATA/'holdout.npz')))
    assert [audit.t.hash_array(a) for a in frames]==audit.only('reuse')['frames']
    return frames
def stored_single_c():
    bits=audit.load(D/'vectors'/'C-one-context.npz')
    one=(audit.load_impl('C').view(np.uint64)^bits).view(np.float64)
    record,=[v for v in audit.records('failed.jsonl')
             if v['kind']=='regression' and v['k']=='C']
    assert audit.t.hash_array(one)==record['digest']
    return one

def compare_static(values,arm,mode):
    # Use labels for the two denominators. The additional 1e-6 check in
    # evaluate() uses the earlier search outputs on the last 20 frames.
    assert mode in ('single','check') and arm in audit.ARMS
    archived=audit.load_impl(arm)
    delta=audit.relative(values,archived)
    result={'arm':arm,'mode':mode,'against_split':delta.tolist()}
    if mode=='single' and arm=='C':
        result['against_single']=audit.relative(values,stored_single_c()).tolist()
    return result

def gpu(which,out):
    jr.init(out)
    stages,blocks,profiling=audit.repeat_order()
    frames=coordinates()
    if which in ('check','single'):
        driver=attempt1 if which=='single' else c
        ref={r:np.concatenate([audit.load(D/'vectors'/f'initial-{r}.npz'),
          audit.load(jr.DATA/'vectors'/f'ref-{r}.npz')]) for r in (60,70,120)}
        prior={m:audit.load(jr.DATA/'vectors'/(m+'.npz')) for m in ('ESP','PME')}
        for a in stages:
            x,ok=driver.evaluate(a,frames,ref,prior)
            result=compare_static(x,a,which)
            jr.run.log('static_replay',combined_check=bool(ok),**result)
            print(a,which,'combined check',ok,'max difference from split archive',
                  np.max(result['against_split'],axis=0))
            if 'against_single' in result:
                print(a,'max difference from single archive',
                      np.max(result['against_single'],axis=0))
            del x
            gc.collect()
    if which=='timing':
        for j,b in enumerate(blocks,1):
            for k,a in enumerate(b):
                c.timing(a,j,k)
                gc.collect()
    if which=='profile':
        for a in profiling:
            c.profile(a,frames)
            gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--tree',type=Path)
    modes.add_argument('--repeat',choices=['check','single','timing','profile'],
                       help='Static queries in two batches (check) or one context (single), or separate benchmark modes')
    p.add_argument('--apply',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.apply and not args.tree:p.error('--apply needs a separate input tree')
    jr.offline()
    audit.validate_inputs()
    assert c.plan()==attempt1.plan()==audit.repeat_order()
    assert c.J is attempt1.J is jr.run
    assert c.SETTINGS==attempt1.SETTINGS==audit.SETTINGS
    coordinates()
    result=compare_static(stored_single_c(),'C','single')
    assert np.max(result['against_single'])==0
    assert np.argmax(np.asarray(result['against_split'])[:,2])==25
    print('Path C, archived one versus two contexts, configuration 26',result['against_split'][25])
    print('Archived sources, schedules and 35 coordinate sets verified.')
    if args.tree:sources(args.tree,args.apply)
    if args.repeat:
        if not args.out:p.error('--repeat needs a fresh output directory')
        gpu(args.repeat,args.out)
