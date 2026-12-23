"""Seven-cutoff extension. Checking a patch is CPU only. Replay is opt-in on CUDA.
Start from the verified AMOEBA tree. For replay the installed plugin must include
the two extended cutoff guards. No cluster-specific libraries or job variables needed.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from check import D,HERE,REV,check_tree,verify
SEVEN=D/'seven'
sys.path.insert(0,str(SEVEN))
import rc7
sys.path.insert(0,str(HERE.parent))
import seven_cutoffs as analysis
meta=json.loads((SEVEN/'provenance.json').read_text())
readback=analysis.only('plan')['readback']
profile=str(D/'profiles'/Path(readback['coefficient_path']).name)
def modified(name,data):
    old,var={'AmoebaCommonKernels.cpp':('(std::abs(cutoffDistance-0.9) > 1e-12 && std::abs(cutoffDistance-0.7) > 1e-12)','cutoffDistance'),
             'AmoebaC3P5Coefficients.h':('(std::abs(cutoff-.9)>1e-12 && std::abs(cutoff-.7)>1e-12)','cutoff')}[name]
    new='('+' && '.join('std::abs(%s-%.1f)>1e-12'%(var,r/10) for r in range(6,13))+')'
    assert data.count(old.encode())==1
    return data.replace(old.encode(),new.encode())
def check_guards(tree,apply):
    check_tree(tree)
    patches={}
    for key,h in meta['changed'].items():
        f=tree/key
        assert f.resolve().is_relative_to(tree.resolve()) and not f.is_symlink()
        data=modified(f.name,f.read_bytes())
        assert hashlib.sha256(data).hexdigest()==h
        patches[f]=data
    assert len(patches)==2
    print('Both gate changes reproduce the measured source hashes')
    if apply:
        for f,data in patches.items():f.write_bytes(data)
        for key,h in {**REV['A_overlay'],**meta['changed']}.items():
            assert analysis.sha(tree/key)==h,key
        print('Extended both guards and verified all fourteen source hashes')
@lru_cache(None)
def inputs(case):
    folder=HERE/('A21' if case==rc7.A else 'L1')
    system=(folder/('system.xml' if case==rc7.A else 'system07.xml')).read_text()
    with np.load(folder/'frames.npz',allow_pickle=False) as a:
        frame=tuple(a[k] for k in ('positions_nm','box_vectors_nm','times_ps'))
    return system,(folder/'state.xml').read_text(),frame
class Environment:
    ENV_KEYS=('OPENMM_AMOEBA_ESP_','OPENMM_AMOEBA_BUFFERED147_','OPENMM_ESP_','OPENMM_HIPPO_','HIPPO_C5_MULTIPOLE_DIAGNOSTIC')
    CONFIG_TAG='AMOEBA_ESP_C3_CONFIG '
    @staticmethod
    def c5_env(case):
        return dict(OPENMM_AMOEBA_ESP_C3_COEFFICIENTS=profile,OPENMM_AMOEBA_ESP_COULOMB_ANALYTIC='1',
                    OPENMM_AMOEBA_ESP_COULOMB_SPLINE8='1')
def initialize(out):
    import openmm
    from openmm import unit
    out.mkdir(parents=True,exist_ok=False)
    rc7.mm,rc7.unit=openmm,unit
    rc7.load,rc7.proto,rc7.proof=inputs,Environment,dict(readback,coefficient_path=profile)
    # Local mode leaves scheduler enforcement to the invoking user and writes only to out.
    rc7.OUT=out
    if not os.environ.get('ESP_POL_JOB_END'):os.environ['ESP_POL_JOB_END']=str(2**62)
def run(args):
    verify()
    analysis.verify_inputs()
    assert Path(profile).is_file()
    if args.tree:
        check_guards(args.tree,args.apply)
        return
    if not args.repeat:
        print('CPU checks only. Supply --tree DIR for a source test or --repeat for CUDA.')
        return
    if not args.out:raise ValueError('Supply --out with a new directory')
    initialize(args.out)
    if args.repeat=='held-out':
        with np.load(SEVEN/'holdout.npz',allow_pickle=False) as ar:
            frames=tuple(ar[k] for k in ('positions_nm','box_vectors_nm','times_ps'))
        refs=rc7.refs(frames,'holdout')
        for k in analysis.screened('holdout'):
            rc7.screen(k,frames,refs,'holdout')
    elif args.repeat=='initial':
        frames=inputs(rc7.A)[2]
        ref=rc7.refs(frames,'initial')
        for k in rc7.order(rc7.KEYS):
            rc7.screen(k,frames,ref,'initial')
    else:
        for row in analysis.rows('timing','full'):
            rc7.speed(tuple(row['k']),'full',row['block'],row['index'])
    with (args.out/'measurements.jsonl').open() as f:
        for line in f:
            v=json.loads(line)
            if v['kind']=='screen':
                k=tuple(v['k'])
                ref=analysis.screened(v['stage'])[k]
                d=max(np.max(abs(np.asarray(v[name])-ref[name])) for name in ('within','common'))
                print(k,'max absolute change in relative RMS errors',d,'joint decisions',ref['ok'],v['ok'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    choice=cli.add_mutually_exclusive_group()
    choice.add_argument('--tree',type=Path,help='Check a copy of the patched AMOEBA source tree before compilation')
    choice.add_argument('--repeat',choices=['initial','held-out','timing'],help='Run the requested stage on a CUDA device')
    cli.add_argument('--apply',action='store_true',help='Apply just the two cutoff guard edits in the given tree')
    cli.add_argument('--out',type=Path,help='New directory for the selected replay')
    args=cli.parse_args()
    if args.apply and not args.tree:cli.error('--apply requires --tree')
    run(args)
