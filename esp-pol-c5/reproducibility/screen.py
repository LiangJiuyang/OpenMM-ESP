"""Screen only the 13 archived A-21k settings. Python standard library, no simulations."""
from pathlib import Path
import argparse
import csv
import math
import statistics
import json
from functools import lru_cache

DATA=Path(__file__).resolve().parent/'source_data/c5'
METRICS=('affected_force','induced_dipoles','total_force')

def read_table(name):
    with (DATA/(name+'.csv')).open(newline='') as src:
        return list(csv.DictReader(src))

@lru_cache(maxsize=1)
def catalog():
    timings=read_table('timing_runs')
    frames=[r for r in read_table('scan_frames') if r['study']=='mesh']
    choices=[]
    for method,N in sorted({(r['method'],int(r['grid'])) for r in frames}):
        rows=[r for r in frames if r['method']==method and int(r['grid'])==N]
        if sorted(int(r['frame']) for r in rows)!=list(range(15,20)):raise ValueError('Missing or duplicate frames')
        pme=method=='PME'
        tol=rows[0]['ewald_input']
        case='A-21k' if pme or N==60 else 'A-21k-N'+str(N)
        label='PME@'+tol if pme else 'ESP'
        times=[float(r['ms_per_step']) for r in timings if (r['case'],r['method'])==(case,label)]
        if len(times)!=(5 if N==60 else 3):raise ValueError('Missing or duplicate timing')
        item=dict(method=method,N=N,input_tolerance=float(tol) if pme else None,
                  alpha_inv_nm=float(rows[0]['alpha_inv_nm']) if pme else None,
                  ms=statistics.mean(times),runs=len(times))
        for k in METRICS:
            a=[(float(r[k]),float(r[k+'_change'])) for r in rows]
            item[k]={'measured':max(e for e,d in a),
                     'lower':max(max(0,e-d)/(1+d) for e,d in a),
                     'upper':max((e+d)/(1-d) for e,d in a)}
        choices.append(item)
    if len(choices)!=13:raise ValueError('Incomplete scan')
    return choices

def select(targets,mode='measured'):
    if not targets or not all(k in METRICS and math.isfinite(t) and t>0 for k,t in targets.items()):
        raise ValueError('Specify positive, finite output targets')
    result={}
    for method in ('PME','ESP'):
        eligible=[r for r in catalog() if r['method']==method and
                  all(r[k][mode]<=tau for k,tau in targets.items())]
        result[method]=min(eligible,key=lambda r:r['ms'],default=None)
    result['time_ratio']=(result['PME']['ms']/result['ESP']['ms']) if all(result.values()) else None
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('target',type=float,help='Multipole force target, also the default direct-channel dipole target')
    g=p.add_mutually_exclusive_group()
    g.add_argument('--dipole',type=float,help='Separate dipole target')
    g.add_argument('--force-only',action='store_true',help='Omit dipoles')
    p.add_argument('--total',type=float,help='Add a total-force target')
    p.add_argument('--upper',action='store_true',help='Require the finite reference upper bounds to pass')
    p.add_argument('--json',action='store_true',help='Print measured errors and bounds')
    a=p.parse_args()
    targets={METRICS[0]:a.target}
    if not a.force_only:targets[METRICS[1]]=a.target if a.dipole is None else a.dipole
    if a.total is not None:targets[METRICS[2]]=a.total
    mode='upper' if a.upper else 'measured'
    try:best=select(targets,mode)
    except ValueError as e:p.error(str(e))
    if a.json:
        print(json.dumps(dict(targets=targets,mode=mode,selected=best),indent=2))
        return
    print('A-21k, 13 settings, five frames,',mode,targets)
    for method in ('PME','ESP'):
        r=best[method]
        if not r:print(method,'no eligible setting')
        else:print(method,r['N'],'points per side, %.5f ms per step'%r['ms'])
    print('PME/ESP time ratio', 'undefined' if best['time_ratio'] is None else '%.5f'%best['time_ratio'])

if __name__=='__main__':main()
