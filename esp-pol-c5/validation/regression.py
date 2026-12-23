"""Audit a complete fixed-cutoff H100 run offline, without importing OpenMM.

Reject a different experiment or a damaged record. Preserve genuine changes
in accuracy and performance in the report, including changes of winner.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time

from .evidence import paired
from .verify import require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'reproducibility'
ORDER = ('ESP', 'PME', 'PME', 'ESP', 'PME')
GRID = {
    'PME': (147, 1e-6, 1e-5, 'mixed', 3.654825709716916),
    'ESP': (80, 1e-6, 1e-5, 'mixed', 0.0),
    'R7':  (441, 1e-8, 1e-7, 'double', 4.363845352410083),
    'R8':  (750, 1e-9, 1e-8, 'double', 4.678230852087437),
}
PROOF = dict(P_charge=5, scalar_smoothness=5, window_endpoint_order=5,
             window_degree=7, subcells=16, electrostatic_grid=[80]*3, cutoff_nm=0.9,
             q_cut=18, c_s=14.471, c_w=12.432, near_mode='spline8', table_points=1024,
             readback_exact=True, spline_fingerprint='fnv1a64:170ac6751d191e33',
             loaded_file_fingerprint='fnv1a64:fe7f1fb2ad13991a',
             coefficient_id='A21-C5-Cs14.471-Cw12.432-P5-N60-q18-C5Window')
PLUGIN = 'libOpenMMAmoebaCUDA.so'
BASE_RATIO = 1.524041626686105


def deadline(end, now=None):
    """Read a shared Unix-time deadline. A later process must not reset the clock."""
    now = time.time() if now is None else now
    require(end is not None, 'Set ESP_POL_JOB_END to the allocation deadline in Unix seconds')
    end = float(end)
    require(math.isfinite(end) and 90 < end-now <= 3600,
            'Deadline must leave over 90 seconds and at most one hour')
    return int(end)


def validate_records(events):
    require(events and events[0]['event']=='begin' and events[-1]['event']=='complete',
            'Expected a complete log')
    def rows(kind):
        return [e for e in events if e['event']==kind]
    require(len(rows('begin'))==len(rows('complete'))==len(rows('libraries'))==1,
            'Repeated run or ambiguous library record')
    start, end = events[0], events[-1]
    require('H100 PCIe' in start['device'] and start['device']==end['device']
            and start['version'].split('.')[:2]==['8','5'], 'Wrong device or OpenMM version')
    require(tuple(start['order'])==ORDER and start['seed']==837211
            and end['timed']==10 and end['unique']==35, 'Protocol or frame count changed')
    libs = rows('libraries')[0]['sha256']
    require({PLUGIN,'libOpenMM.so','libOpenMMCUDA.so','libOpenMMAmoeba.so'} <= libs.keys()
            and all(re.fullmatch('[0-9a-f]{64}',v) for v in libs.values())
            and libs[PLUGIN]==start['sources'][PLUGIN], 'Library digest mismatch')

    before = [(m, 'before-'+m) for m in GRID]
    after = [(m, 'after-'+m) for m in ('ESP','PME','R7','R8')]
    runs = rows('timing')
    require(len(runs)==10 and len({r['origin'] for r in runs})==1
            and re.fullmatch('[0-9a-f]{64}',runs[0]['origin']), 'Missing timings or mixed starts')
    sequence = []
    for i, r in enumerate(runs):
        b, j = divmod(i,2)
        first = ORDER[b]
        method = first if j==0 else ('PME' if first=='ESP' else 'ESP')
        tag = f'pair{b+1}-{method}'
        require((r['block'],r['order'],r['method'],r['tag'])==(b+1,j+1,method,tag),
                f'Wrong timing order at {tag}')
        require((r['warmup'],r['steps'])==(1000,5000) and abs(r['time_ps']-6)<1e-6
                and math.isfinite(r['ms']) and r['ms']>0
                and abs(r['ms']-r['seconds']/5)<1e-10, f'Bad step count or time at {tag}')
        sequence.append((method,tag))

    contexts = rows('context')
    require([(a['key'],a['tag']) for a in contexts]==before+sequence+after, 'Wrong contexts')
    for c in contexts:
        m = c['key']
        spec = tuple(c[k] for k in ('n','solver','spatial','precision'))
        require(spec==GRID[m][:4] and abs(c['alpha']-GRID[m][4])<1e-8
                and c['force_group']==1 and (c['integration_mask'] & 3)==3,
                'Wrong mesh, solver, precision or mask in '+c['tag'])
        require(c['proof']==(PROOF if m=='ESP' else None), 'C5 readback failed in '+c['tag'])
    expected = [t for _,t in before]+['endpoints']+[t for _,t in after]
    require([a['tag'] for a in rows('archive')]==expected, 'Invalid archive list')
    return runs


def summarize(out):
    """Verify logs, coordinates, arrays and timing for either a replay or the paper data."""
    import numpy as np
    from .protocol.analyze import digest, known, relative, sha, vector_read
    require(__debug__, 'Run with Python assertions enabled')
    out = Path(out)
    events = [json.loads(s) for s in (out/'records.jsonl').read_text().splitlines()]
    runs = validate_records(events)
    source = events[0]['sources']
    files = [DATA/'replay/A21'/n for n in ('system.xml','state.xml')]
    files += [DATA/'source_data/c5/joint/holdout.npz',
              DATA/'source_data/c5/profiles/A21_C5_C5_P5_N60.profile']
    if 'wrapper' in events[0]:
        files.append(DATA/'replay/A21/frames.npz')
    for f in files:
        require(sha(f)==source[f.name], 'Changed input '+f.name)
    protocol = ROOT/'validation/protocol/same80.py'
    require(sha(protocol)==events[0].get('protocol',source.get('same80.py')), 'Protocol changed')
    for a in events:
        if a['event']=='archive':
            require(sha(out/(a['tag']+'.npz'))==a['sha256'], 'Damaged array '+a['tag'])

    initial = known(DATA)
    with np.load(out/'endpoints.npz',allow_pickle=False) as z:
        ends = [(r['tag'],r['endpoint']) for r in runs]
        require(list(zip(z['ids'],z['digests'],strict=True))==ends, 'Wrong endpoints')
        shapes = dict(box_vectors_nm=(10,3,3), positions_nm=(10,21480,3),
                      velocities_nm_ps=(10,21480,3), times_ps=(10,), vectors=(10,3,21480,3))
        for name, shape in shapes.items():
            a = z[name]
            require(a.shape==shape and np.isfinite(a).all(), 'Bad endpoint '+name)
        hashes = [digest(b,x) for b,x in zip(z['box_vectors_nm'],z['positions_nm'])]
        require(hashes==list(z['digests']) and np.max(abs(z['times_ps']-6))<1e-6,
                'Endpoint coordinates or timestamps changed')
    require(len(initial)==25 and len({h for _,h in initial+ends})==35, 'Nonunique frames')
    times = paired(*[[r['ms'] for r in runs if r['method']==m] for m in ('PME','ESP')])
    result = {'timing':times, 'throughput_ratio':times['ratio'], 'accuracy':{},
              'timing_review':abs(times['ratio']/BASE_RATIO-1)>0.05}
    for phase, frames in [('before',initial),('after',initial+ends)]:
        stats = result['accuracy'][phase] = {}
        p, e = (vector_read(out,phase+'-'+m,frames) for m in ('PME','ESP'))
        for ref in ('R7','R8'):
            r = vector_read(out,phase+'-'+ref,frames)
            a,b = relative(p,r), relative(e,r)
            summary = stats[ref] = {'frames':len(frames),
                                    'ESP_lower_joint':int(np.sum(b[:,3]<a[:,3]))}
            for i, (m, err) in enumerate([('PME',a),('ESP',b)]):
                peaks = dict(zip(('force','dipole','total','joint'),map(float,err.max(axis=0))))
                summary[m] = peaks
                if phase=='after' and ref=='R8':
                    result[m] = dict(ms=times['mean_ms'][i], frames=len(frames),
                                     peak_joint=peaks['joint'], peak_total=peaks['total'])
    post = result['accuracy']['after']
    result['joint_target_met'] = all(post[ref][m]['joint']<=1e-4
                                     for ref in post for m in ('PME','ESP'))
    result['joint_order_reproduced'] = all(v['ESP_lower_joint']==35 for v in post.values())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=ROOT/'validation/raw')
    print(json.dumps(summarize(parser.parse_args().directory),indent=2,allow_nan=False))
