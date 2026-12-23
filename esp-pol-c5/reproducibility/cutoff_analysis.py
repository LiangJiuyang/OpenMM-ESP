"""Read existing 1EZG controls and the A-21k mesh scan without mixing timing blocks."""
import numpy as np
from audit_c5 import MET, comparison, matched_results, read, refinement, sub
from screen import catalog, METRICS
CASES=('L1','L1-pme0.9','L1-c0.9')
GRIDS={'PME':{.7:224,.9:175},'ESP':{.7:96,.9:72}}

def solution():
    metadata=read('timing_metadata')
    data=[v for v in metadata if v['case'] in CASES]
    assert len(data)==30 and len({v['state_sha256'] for v in data})==1
    assert len({(v['rc_nm'],v['system_sha256']) for v in data})==2
    assert all(float(v['mutual_tol'])==1e-5 and float(v['vdw_rc_nm'])==1.2
               and float(v['dt_fs'])==2 and v['precision']=='mixed' for v in data)
    for case in CASES:
        keys,p,e=comparison(case)
        z=matched_results(case)
        assert len(keys)==5
        for m,x in [('PME',p),('ESP',e)]:
            meta=[v for v in data if (v['case'],v['method'])==(case,m)]
            rc,={float(v['rc_nm']) for v in meta}
            n,={int(v['grid']) for v in meta}
            assert n==GRIDS[m][rc] and set(keys)=={(v['run'],v['device_id']) for v in meta}
            yield dict(case=case,method=m,cutoff_nm=rc,grid=n,blocks=len(keys),devices=z['n_devices'],
                ms=x.mean(),sd_ms=x.std(ddof=1),ns_day=172.8/x.mean(),
                min_ns_day=172.8/x.max(),max_ns_day=172.8/x.min(),in_6a=case=='L1' or rc==.9,
                ratio=z['ratio_all'],min_pair=z['min_pair'],max_pair=z['max_pair'])
def response():
    vals=list(solution())
    pair={r['case']:r['ratio'] for r in vals}
    for m,case in [('ESP',CASES[2]),('PME',CASES[1])]:
        both=[r for r in vals if r['method']==m and r['in_6a']]
        fast,slow=sorted(both,key=lambda x:x['ms'])
        rel=pair[CASES[0]]/pair[case]
        assert fast['min_ns_day']>slow['max_ns_day'] and rel>1
        yield dict(method=m,faster_nm=fast['cutoff_nm'],slower_nm=slow['cutoff_nm'],
            throughput_ratio=slow['ms']/fast['ms'],control_normalized_ratio=rel,
            min_cross_series_ratio=fast['min_ns_day']/slow['max_ns_day'],
            max_cross_series_ratio=fast['max_ns_day']/slow['min_ns_day'])
def solution_errors():
    bounds=list(refinement())
    for case,rc in [('L1',.7),('L1-c0.9',.9)]:
        for m in GRIDS:
            for k in MET+['total_force']:
                v=sub(case,m,k)
                b=[r['upper_bound'] for r in bounds if (r['case'],r['method'],r['group'],r['metric'])==(case,m,'system',k)]
                assert len(v)==len(b)==5 and max(v)<=max(b)<1e-4
                yield dict(method=m,cutoff_nm=rc,metric=k,min_RRMS=min(v),max_RRMS=max(v),
                    refined_upper=max(b),count_above_1e_minus4=int((v>1e-4).sum()))
def solution_limits():
    """Post hoc threshold ranges on the same five whole-solution frames.

    The endpoints bound the maximum using one cutoff-specific refinement.
    Each maximum is taken over the same frames and the indicated channels.
    """
    data=list(refinement())
    rows=[]
    for scope,fields in [('joint',MET),('all_three',MET+['total_force'])]:
        for case,rc in [('L1',.7),('L1-c0.9',.9)]:
            for m in GRIDS:
                x=[r for r in data if r['case']==case and r['method']==m
                   and r['group']=='system' and r['metric'] in fields]
                assert sorted((int(r['frame']),r['metric']) for r in x)==sorted(
                    (i,k) for i in range(15,20) for k in fields)
                lo,peak,hi=(max(r[k] for r in x) for k in
                            ['lower_bound','initial_RRMS','upper_bound'])
                assert lo<=peak<=hi<1e-4
                rows.append(dict(scope=scope,method=m,cutoff_nm=rc,initial_peak=peak,
                                 refined_lower=lo,refined_upper=hi))
        group=[v for v in rows if v['scope']==scope]
        slow=max(v['refined_upper'] for v in group if v['method']=='PME' or v['cutoff_nm']==.9)
        boundary,=[v['refined_lower'] for v in group if v['method']=='ESP' and v['cutoff_nm']==.7]
        assert slow<boundary
        for v in group:
            v.update(exclude_only_ESP07_from_inclusive=slow,until_exclusive=boundary)
            yield v

def rank_check():
    f,d,t=METRICS
    order=sorted(catalog(),key=lambda r:max(r[k]['measured'] for k in (f,d)))
    for rank,r in enumerate(sorted(catalog(),key=lambda x:x[f]['measured']),1):
        F,D,T=[r[k]['measured'] for k in METRICS]
        J=max(F,D)
        jr=order.index(r)+1
        assert (F<=8e-5)==(J<=1e-4)
        if J<=1.45e-4:assert jr==rank
        yield dict(force_rank=rank,method=r['method'],grid=r['N'],force=F,dipoles=D,total=T,joint=J,
                   joint_rank=jr,all_three=max(J,T),force_at_8e_minus5=F<=8e-5,joint_at_1e_minus4=J<=1e-4)

def floor():
    v=list(rank_check())
    return max(min(r['all_three'] for r in v if r['method']==m) for m in GRIDS)
if __name__=='__main__':
    for row in response():print(row)
    for row in solution_errors():print(row['method'],row['cutoff_nm'],row['metric'],row['refined_upper'])
    print('Smallest common three-output target',floor())
