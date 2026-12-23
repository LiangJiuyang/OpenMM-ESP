"""Recreate the paired ratios and configuration exclusions reported in the paper.

This module works without CUDA. Its leave-one-block-out ranges are descriptive.
It never selects new settings or mixes timing records across experiments.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean

from .verify import close, require, rows

ROOT = Path(__file__).resolve().parents[1]
PME = ('PME', 70, 84, 0)
P5 = ('ESP', 60, 90, 2)
P4 = ('ESP', 60, 90, 3)


def paired(x, y):
    """Ratio of mean times, paired ratios and deletion of each complete block."""
    require(len(x) == len(y) and len(x) >= 2, 'Need at least two complete timing pairs')
    require(all(math.isfinite(t) and t > 0 for times in (x,y) for t in times), 'Invalid step time')
    ratios = [a/b for a,b in zip(x,y)]
    deleted = [fmean(x[:i]+x[i+1:])/fmean(y[:i]+y[i+1:]) for i in range(len(x))]
    return {'blocks':len(x), 'mean_ms':[fmean(x),fmean(y)], 'ratio':fmean(x)/fmean(y),
            'individual':ratios, 'omit_one':deleted, 'range':[min(deleted),max(deleted)]}


def tuned_times(records):
    """Read just the three final settings. Pilot and profiling rows are ineligible."""
    keys = (PME, P5, P4)
    table = {}
    for r in records:
        if r['kind'] != 'timing' or r['stage'] != 'full' or tuple(r['k']) not in keys:
            continue
        item = (tuple(r['k']), r['block'])
        require(item not in table and r['block'] in range(3), 'Unexpected or duplicate block')
        require((r['warmup'], r['steps']) == (1000,5000), 'Timing protocol differs')
        require(r['meta']['N'] == r['k'][2] and r['meta']['precision'] == 'mixed', 'Grid or precision changed')
        close(r['meta']['cutoff_nm'], r['k'][1]/100, 'Wrong cutoff')
        meta = r['meta']
        close(meta['solver'],1e-6,'Solver tolerance changed')
        if r['k'][0] == 'ESP':
            require(meta['verified_c5'] and meta['assignment']==5-r['k'][3]%2
                    and meta['fit']=='charge' and meta['profile']=='fnv1a64:fd5d44ff09f16ffb'
                    and meta['table']=='fnv1a64:aaa15753e94d1fc8' and meta['proofs']>=1,
                    'Wrong window, readback or scalar fit')
        else:
            close(meta['alpha']*meta['cutoff_nm'],3.117878444670699,'Changed PME splitting parameter')
        table[item] = r['ms']
    require(len(table) == 9, 'Incomplete final timing blocks')
    return [[table[k,i] for i in range(3)] for k in keys]


def compute(root=ROOT):
    tables = root/'validation/results'
    t = rows(tables, 'timing.csv')
    require([r['block'] for r in t] == list('12345'), 'Expected consecutive fixed-cutoff blocks')
    fixed = paired(*[[float(r[m+'_ms']) for r in t] for m in ['PME','ESP']])
    path = root/'reproducibility/source_data/c5/joint/measurements.jsonl'
    with path.open() as f:
        pme, p5, p4 = tuned_times(json.loads(line) for line in f)
    result = {'fixed':fixed, 'tuned':paired(pme,p4), 'same_fit_five_vs_four':paired(p5,p4)}
    data = rows(tables, 'accuracy.csv')
    for ref in ('R8','R7'):
        batch = [r for r in data if r['phase']=='after' and r['ref']==ref]
        require(len(batch)==len({v['digest'] for v in batch})==35, 'Duplicate or missing frame')
        require([r['group'] for r in batch] == ['screen']*5+['later']*20+['end']*10, 'Invalid frame sets')
        for row in batch:
            for m in ('ESP','PME'):
                force, dipole, joint = [float(row[m+'_'+c]) for c in ('F','mu','J')]
                require(all(math.isfinite(x) and x>0 for x in (force,dipole,joint)),
                        'Invalid archived error')
                close(max(force,dipole),joint,'Inconsistent joint error')
        subset = {}
        for group, selection in [('all', batch), ('outside_screen',batch[5:]), ('later_only',batch[5:25])]:
            errors = {m: [float(v[m+'_J']) for v in selection] for m in ('ESP','PME')}
            changes = [100*(1-x/y) for x,y in zip(errors['ESP'],errors['PME'])]
            subset[group] = dict(n=len(selection), lower=sum(d>0 for d in changes),
                                 peak={k:max(v) for k,v in errors.items()},
                                 reduction_pct=[min(changes),max(changes)])
        result[ref] = subset
    return result


def check(root=ROOT):
    report = compute(root)
    # Publication values rounded at the precision of the printed text.
    for key, target in [('fixed',(1.524,1.520,1.527)), ('tuned',(1.111,1.104,1.119)),
                        ('same_fit_five_vs_four',(1.039,1.033,1.042))]:
        v = report[key]
        require(tuple(round(x,3) for x in [v['ratio'],*v['range']]) == target, key+' ratio changed')
    for ref in ('R7','R8'):
        selected = report[ref]
        require(selected['outside_screen']['lower']==30 and selected['later_only']['lower']==20,
                'Ordering changed outside the original screen')
        require(selected['all']['lower']==35 and
                selected['outside_screen']['peak']==selected['all']['peak'], 'Changed peaks or order')
    for group,limits in [('outside_screen',(6.1,8.6)),('later_only',(6.1,7.8))]:
        actual = report['R8'][group]['reduction_pct']
        require(tuple(round(v,1) for v in actual)==limits, 'Changed error reduction range')
    return report


if __name__ == '__main__':
    print(json.dumps(check(),indent=2,allow_nan=False))

