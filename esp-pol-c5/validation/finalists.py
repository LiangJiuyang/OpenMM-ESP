"""Check the two frozen variable-cutoff settings without repeating the search.

Default: CPU, saved controls A and D against two references on 35 frames.
Only --run-cuda with a dedicated prefix and a shared deadline starts OpenMM.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .evidence import PME, P4, paired
from .regression import DATA, ROOT, PLUGIN, deadline
from .verify import require

KEYS = (PME, P4)
ORDER = ((P4,PME), (PME,P4), (PME,P4))


def inputs():
    import numpy as np
    from esp import manifest
    from .protocol.analyze import digest
    manifest(ROOT,'code-files.json')
    manifest(ROOT,'data-files.json')
    sys.path.insert(0,str(DATA/'replay'))
    import joint_tuning_gpu as jt
    import implementation_controls as saved
    jt.offline()
    original = saved.t.only('frozen')['cross']
    require(all(tuple(original[k[0]])==k for k in KEYS), 'The frozen pair changed')
    actual = [tuple(t['k']) for t in saved.t.rows('timing','full') if tuple(t['k']) in KEYS]
    require(actual==[k for row in ORDER for k in row], 'Unexpected original timing order')
    parts = [jt.inputs(jt.run.A)[2],jt.load_frames(jt.SEVEN/'holdout.npz'),
             jt.load_frames(jt.DATA/'holdout.npz')]
    require([len(p[0]) for p in parts]==[5,10,20], 'Wrong configuration groups')
    frames = tuple(np.concatenate(x) for x in zip(*parts,strict=True))
    xyz, boxes, times = frames
    require(xyz.shape==(35,21480,3) and boxes.shape==(35,3,3) and times.shape==(35,)
            and all(np.isfinite(a).all() for a in frames), 'Invalid inputs')
    ids = [digest(b,x) for b,x in zip(boxes,xyz)]
    require(len(set(ids))==35, 'Duplicate input')
    refs = {}
    for r in (60,70,120):
        a = saved.load(saved.DATA/'vectors'/f'initial-{r}.npz')
        b = saved.load(saved.t.DATA/'vectors'/f'ref-{r}.npz')
        require(saved.t.hash_array(a)==saved.indexed('reference')[r]['sha256']
                and saved.t.hash_array(b)==saved.only('reuse')['sha256'][str(r)],
                'Wrong reference vectors')
        refs[r] = np.concatenate((a,b))
    return jt,saved,frames,ids,refs


def accuracy(vectors, key, refs):
    from .protocol.analyze import relative
    rows = {}
    for radius in (key[1],120):
        errors = relative(vectors,refs[radius])
        require(len(errors)==35,'Expected all 35 configurations')
        peaks = dict(zip(('force','dipole','total','joint'),map(float,errors.max(axis=0))))
        rows[str(radius)] = dict(peak=peaks, joint_target_met=peaks['joint']<=1e-4,
                                 total_target_met=peaks['total']<=1e-4, per_frame=errors.tolist())
    return rows


def timing(run):
    # Keep the within-block order of this pair. Other settings are deliberately omitted.
    times = {k:[] for k in KEYS}
    for block, row in enumerate(ORDER):
        for i, k in enumerate(row):
            times[k].append(run.speed(k,'full',block,i))
    result = paired(times[PME],times[P4])
    result['timing_review'] = abs(result['ratio']/1.1112039882660365-1)>0.05
    return result


def gpu(output, prefix, jt, saved, frames, ids, refs):
    import numpy as np
    from esp import sha256
    from .paired import loaded_libraries
    lib = (prefix/'lib').resolve(strict=True)
    plugin = (lib/'plugins'/PLUGIN).resolve(strict=True)
    os.environ['OPENMM_PLUGIN_DIR'] = str(lib/'plugins')
    deadline(os.environ.get('ESP_POL_JOB_END'))
    from .protocol.same80 import device
    gpu_id = device()
    jt.init(output)
    require(jt.run.mm.__version__.split('.')[:2]==['8','5'], 'Wrong OpenMM version')
    libs = loaded_libraries(lib,plugin)
    report = {'device':gpu_id,'version':jt.run.mm.__version__,'libraries':libs,'ids':ids,
              'settings':KEYS,'accuracy':{}}
    for k in KEYS:
        values,meta = jt.run.measure(k,frames)
        saved.t.test_meta(k,meta)
        stats = accuracy(values,k,refs)
        path = output/(k[0]+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,ids=ids,vectors=values)
        report['accuracy'][k[0]] = {'metadata':meta,'errors':stats,'sha256':sha256(path)}
        jt.run.log('static',k=k,meta=meta,sha256=sha256(path),errors=stats)
    report['timing'] = timing(jt.run)
    records = [json.loads(s) for s in (output/'measurements.jsonl').read_text().splitlines()]
    timed = [r for r in records if r['kind']=='timing']
    require(len(timed)==6,'Incomplete timing blocks')
    for i,r in enumerate(timed):
        b,j = divmod(i,2)
        k = ORDER[b][j]
        require((tuple(r['k']),r['block'],r['index'],r['warmup'],r['steps'])==(k,b,j,1000,5000),
                'Incorrect timing order or step count')
        saved.t.test_meta(k,r['meta'])
    require(device()==gpu_id and loaded_libraries(lib,plugin)==libs, 'Device or libraries changed')
    with (output/'report.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report['timing'],allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-cuda',type=Path,metavar='NEW_DIR')
    p.add_argument('--prefix',type=Path,help='dedicated p4 build installation')
    opts = p.parse_args()
    if not __debug__ or (opts.prefix is None)!=(opts.run_cuda is None):
        p.error('Use assertions and supply --prefix with --run-cuda, or neither')
    if opts.run_cuda:
        if opts.run_cuda.exists() or opts.run_cuda.is_symlink():
            p.error('Use a fresh output directory')
        os.environ['ESP_POL_JOB_END'] = str(deadline(os.environ.get('ESP_POL_JOB_END')))
    jt,saved,frames,ids,refs = inputs()
    if opts.run_cuda:
        gpu(opts.run_cuda,opts.prefix,jt,saved,frames,ids,refs)
        return
    import numpy as np
    for k,arm in zip(KEYS,('A','D')):
        require(saved.SETTINGS[arm]==k,'Wrong control')
        result = accuracy(saved.load_impl(arm),k,refs)
        original = saved.indexed('regression')[arm]
        for r,name in [(k[1],'within'),(120,'common')]:
            record = result[str(r)]
            np.testing.assert_allclose(np.array(record['per_frame'])[:,:3],original[name],
                                       atol=1e-14,rtol=1e-11)
            print(f"{k[0]}, reference {r/100:.2f} nm, peak J = {record['peak']['joint']:.6g}")
    print('35 configurations and four comparisons recovered on CPU. No MD started.')


if __name__=='__main__':
    main()
