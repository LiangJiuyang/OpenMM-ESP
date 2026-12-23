"""Independently reduce the H100 hardware regression on a CPU.

Three experiments with their own identities and denominators. Historical
timings never enter the new timing means. The first 25 fixed-cutoff inputs
are shared across jobs. The ten MD endpoints belong only to their own job.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
from pathlib import Path

import numpy as np

from esp import manifest, sha256
from . import finalists, hippo, regression
from .evidence import paired, check as original
from .protocol.analyze import known, relative, vector_read
from .regression import ROOT, DATA, PLUGIN
from .verify import require, compare_output

CASES = ('paired','finalists','hippo')
KEYS = ('PME','ESP')
MEASURES = ('force','dipole','total','joint')


def read(p):
    return json.loads(p.read_text())


def events(p):
    with p.open() as f:
        return [json.loads(s) for s in f]


def time_report(pairs):
    """Pair first, then take the ratio of the means. Retain every individual time."""
    for row in pairs:
        require(set(row)==set(KEYS),'Incomplete comparison')
    result = paired(*[[r[m] for r in pairs] for m in KEYS])
    result['ms'] = pairs
    return result


def peaks(array):
    x=np.asarray(array)
    require(x.ndim==2 and x.shape[1]==4 and np.isfinite(x).all() and (x>=0).all(),
            'Bad error matrix')
    np.testing.assert_allclose(x[:,3],np.maximum(x[:,0],x[:,1]),rtol=1e-13,atol=0)
    return dict(zip(MEASURES,map(float,x.max(axis=0))))


def compare_arrays(a,b):
    """Indices are in the same frame order. Report force, dipole and total."""
    return dict(zip(MEASURES[:3],map(float,relative(a,b)[:,:3].max(axis=0))))


def fixed(path):
    validated = regression.summarize(path)
    compare_output(validated,read(path/'report.json'),'fixed cutoff')
    log = events(path/'records.jsonl')
    runs = regression.validate_records(log)
    if 'wrapper' in log[0]:
        require(log[0]['wrapper']==sha256(ROOT/'validation/paired.py'),
                'The fixed-cutoff wrapper changed')
    frames = known(DATA)
    frames += [(r['tag'],r['endpoint']) for r in runs]
    timing = time_report([{r['method']:r['ms'] for r in runs if r['block']==b}
                          for b in range(1,6)])
    libraries, = [e['sha256'] for e in log if e['event']=='libraries']
    record = dict(timing=timing,device=log[0]['device'],plugin=libraries[PLUGIN],
                  after=validated['accuracy']['after'],shared_inputs=25,change={})
    x = {m:vector_read(path,'after-'+m,frames) for m in KEYS}
    for m in KEYS:
        with np.load(ROOT/'validation/raw'/('after-'+m+'.npz'),allow_pickle=False) as prev:
            require(list(zip(prev['ids'][:25],prev['digests'][:25]))==frames[:25],
                    'Fixed inputs misaligned')
            record['change'][m] = compare_arrays(x[m][:25],prev['vectors'][:25])
    with np.load(path/'endpoints.npz',allow_pickle=False) as endpoint:
        timed=endpoint['vectors']
    fresh=np.stack([x[r['method']][25+i] for i,r in enumerate(runs)])
    record['endpoint_change']=compare_arrays(timed,fresh)
    record['before_reference_equal']={}
    record['after_reference_equal']={}
    record['before_change']={}
    for m in (*KEYS,'R7','R8'):
        name='before-'+m
        prev = vector_read(ROOT/'validation/raw',name,frames[:25])
        new = vector_read(path,name,frames[:25])
        if m in KEYS:
            record['before_change'][m] = compare_arrays(new,prev)
        else:
            record['before_reference_equal'][m] = bool(np.array_equal(prev,new))
    for ref in ('R7','R8'):
        ref_values = vector_read(path,'after-'+ref,frames)
        with np.load(ROOT/'validation/raw'/('after-'+ref+'.npz'),allow_pickle=False) as prev:
            require(list(zip(prev['ids'][:25],prev['digests'][:25]))==frames[:25],
                    'Reference inputs misaligned')
            record['after_reference_equal'][ref]=bool(np.array_equal(prev['vectors'][:25],ref_values[:25]))
        errors = {m:relative(x[m],ref_values) for m in KEYS}
        subset = record['after'][ref]
        for m in KEYS:
            compare_output(peaks(errors[m]),subset[m],ref+'/'+m)
        ratio = errors['ESP'][:,3]/errors['PME'][:,3]
        subset['joint'] = {m:errors[m][:,3].tolist() for m in KEYS}
        if ref=='R8':
            record['per_frame']={m:errors[m][:,:3].tolist() for m in KEYS}
        generating=relative(timed,ref_values[25:])[:,3]
        refreshed=relative(fresh,ref_values[25:])[:,3]
        subset['endpoint_switches']={str(t):int(np.count_nonzero((generating<=t)!=(refreshed<=t)))
                                     for t in (1.e-4,1.30e-5)}
        subset['dipole_limited']={m:int((errors[m][:,1]>errors[m][:,0]).sum()) for m in KEYS}
        subset['reduction_percent'] = [float(100*(1-ratio.max())),float(100*(1-ratio.min()))]
        subset['wins'] = dict(zip(MEASURES,map(int,(errors['ESP']<errors['PME']).sum(axis=0))))
        subset['under_secondary'] = {m:int((errors[m][:,3]<=1.30e-5).sum()) for m in KEYS}
        subset['lower_on_shared'] = int((ratio[:25]<1).sum())
        subset['lower_on_later'] = int((ratio[5:25]<1).sum())
        subset['lower_on_endpoints'] = int((ratio[25:]<1).sum())
    return record


def variable(path):
    report = read(path/'report.json')
    log = events(path/'measurements.jsonl')
    with contextlib.redirect_stdout(io.StringIO()):
        _, saved, _, ids, refs = finalists.inputs()
    require(ids==report['ids'] and tuple(map(tuple,report['settings']))==finalists.KEYS
            and report['version'].split('.')[:2]==['8','5'],'Wrong variable-cutoff inputs')
    require([e['kind'] for e in log]==['static']*2+['timing']*6,'Incomplete finalist job')
    result = dict(device=report['device'],plugin=report['libraries'][PLUGIN],
                  frames=len(ids),peaks={},change={})
    for e,key,arm in zip(log[:2],finalists.KEYS,('A','D'),strict=True):
        method=key[0]
        p=path/(method+'.npz')
        saved.t.test_meta(key,e['meta'])
        require(saved.SETTINGS[arm]==key, 'Mismatched archived control')
        compare_output(e['meta'],report['accuracy'][method]['metadata'],'Static metadata')
        require(tuple(e['k'])==key and sha256(p)==e['sha256']==report['accuracy'][method]['sha256'],
                'Frozen setting or output changed')
        with np.load(p,allow_pickle=False) as z:
            require(list(z['ids'])==ids,'Frame order changed')
            v=z['vectors']
        stats=finalists.accuracy(v,key,refs)
        compare_output(stats,e['errors'],'static output')
        compare_output(stats,report['accuracy'][method]['errors'],'frozen comparison')
        result['peaks'][method]={radius:s['peak'] for radius,s in stats.items()}
        result.setdefault('per_frame',{})[method]=np.max(
            [s['per_frame'] for s in stats.values()],axis=0)[:,:3].tolist()
        archival=saved.load_impl(arm)
        result['change'][method]=compare_arrays(v,archival)
        variation=relative(v,archival)[:,:3]
        result.setdefault('changed_frames',{})[method]={
            m:(1+np.flatnonzero(variation[:,i]>1.e-6)).tolist()
            for i,m in enumerate(MEASURES[:3])}
        result.setdefault('change_per_frame',{})[method]=variation.tolist()
        # Compare with the final two-context record, using its reference error
        # at 1.20 nm as the scale, as in the bounds reported in Note S7.
        numerator=np.linalg.norm(v-archival,axis=(2,3))
        denominator=np.linalg.norm(archival-refs[120],axis=(2,3))
        require(np.all(denominator>0),'Zero control error at the common cutoff')
        result.setdefault('change_over_control_error',{})[method]=(numerator/denominator).tolist()
    blocks=[{} for _ in finalists.ORDER]
    for i,e in enumerate(log[2:]):
        b,j = divmod(i,2)
        key=finalists.ORDER[b][j]
        saved.t.test_meta(key,e['meta'])
        require((e['block'],e['index'],tuple(e['k']),e['stage'],e['steps'],e['warmup'])
                ==(b,j,key,'full',5000,1000),'Wrong variable-cutoff timing')
        blocks[b][key[0]]=e['ms']
    result['timing']=time_report(blocks)
    for k,v in result['timing'].items():
        if k!='ms':
            compare_output(v,report['timing'][k],k)
    return result


def rigid(path):
    report=read(path/'report.json')
    plugin=report['libraries'][PLUGIN]
    require(tuple(report['timing_order'])==hippo.ORDER,'Unexpected HIPPO timing order')
    result=dict(device=report['device'],plugin=plugin,frames=5,peaks={})
    from reproducibility.rigid_water import rigid as project
    forces={}
    pairs=[{},{}]
    for i,key in enumerate((*hippo.GRIDS,*hippo.ORDER)):
        text=(path/f'{i}-{key}.log').read_text()
        value=hippo.check_receipt(text,key,plugin,i>=2)
        method=key[1:].upper()
        if i>=2:
            pairs[(i-2)//2][method]=value
            continue
        with np.load(path/(key+'.npz'),allow_pickle=False) as z:
            stats=hippo.evaluate(z)
            forces[method]=z['total_force']
        compare_output(stats,report['accuracy'][key],key)
        errs=np.column_stack([stats[c] for c in hippo.CHANNELS])
        result['peaks'][method]=peaks(np.column_stack((errs,errs[:,:2].max(axis=1))))
        result.setdefault('per_frame',{})[method]=errs.tolist()
    with np.load(hippo.SOURCE/'R2.npz',allow_pickle=False) as ref:
        net={**forces, 'R2':ref['total_force']}
    result['net_box_force_kJ_mol_nm']={
        k:np.linalg.norm(v.sum(axis=1),axis=1).tolist() for k,v in net.items()}
    rigid_rows=list(project(forces))
    result['rigid']={}
    for method in KEYS:
        rows=[r for r in rigid_rows if r['method']==method]
        require([r['frame'] for r in rows]==list(range(15,20)),'Wrong rigid-water frame order')
        np.testing.assert_allclose([r['site'] for r in rows],
                                   np.asarray(result['per_frame'][method])[:,2],rtol=1e-12,atol=0)
        result['rigid'][method]={k:[float(r[k]) for r in rows] for k in ('molecular_force','torque')}
    result['timing']=time_report(pairs)
    for k,v in report['timing'].items():
        compare_output(v,result['timing'][k],k)
    return result


def check_identity(study):
    """Reject accidental pooling across cards or reuse of the wrong plugin."""
    require(set(study)==set(CASES),'Expected all three comparisons')
    cards={record['device'] for record in study.values()}
    require(len(cards)==1 and 'H100 PCIe' in next(iter(cards)), 'Mixed hardware')
    plugins={record['plugin'] for record in study.values()}
    require(len(plugins)==3 and all(re.fullmatch(r'[a-f0-9]{64}',h) for h in plugins),
            'Missing or duplicated plugin digest')


def reduce_run(folder):
    require(__debug__,'Use assertions')
    study={k:f(folder/k) for k,f in zip(CASES,(fixed,variable,rigid))}
    check_identity(study)
    orig=original()
    for case,old in [('paired','fixed'),('finalists','tuned')]:
        item=study[case]
        item['previous_ratio']=orig[old]['ratio']
        item['previous_pairs']=orig[old]['individual']
        item['relative_change_pct']=100*(item['timing']['ratio']/item['previous_ratio']-1)
        item['timing_review']=abs(item['relative_change_pct'])>5
    for case,source in [('paired',study['paired']['timing_review']),
                        ('finalists',study['finalists']['timing_review'])]:
        report=read(folder/case/'report.json')
        saved=report if case=='paired' else report['timing']
        require(saved['timing_review']==source,'Inconsistent engineering flag')
    return study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,help='complete directory from a separate hardware run')
    p.add_argument('--json',type=Path,help='new file to hold the full reduction')
    a=p.parse_args()
    if not __debug__:
        p.error('Enable Python assertions')
    if a.run_dir is None:
        manifest(ROOT,'h100-files.json')
    results = reduce_run(a.run_dir or ROOT/'validation/h100')
    if a.run_dir is None:
        expected = read(ROOT/'validation/h100/summary.json')
        compare_output(results,expected,'GPU regression')
        mirror=ROOT/'Article/validation/h100.json'
        if mirror.exists():
            compare_output(results,read(mirror),'Article input')
    for case,record in results.items():
        t=record['timing']
        print(f"{case}: {t['blocks']} pairs, PME {t['mean_ms'][0]:.4f} ms, "
              f"ESP {t['mean_ms'][1]:.4f} ms, ratio {t['ratio']:.5f}.")
    if a.json:
        with a.json.open('x') as f:
            json.dump(results,f,allow_nan=False,indent=2)
            f.write('\n')


if __name__=='__main__':
    main()
