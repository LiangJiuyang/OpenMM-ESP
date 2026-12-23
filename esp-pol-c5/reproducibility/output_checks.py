"""Compare separate force, response and total-force requirements on measured settings only."""
import numpy as np
from cutoff_analysis import rank_check
from screen import catalog,METRICS
from audit_c5 import H, MET, err, screen_data

def choices(t):
    out=dict(tau=t)
    for label,fields in [('force',METRICS[:1]),('response',METRICS[1:2]),('joint',METRICS[:2]),('all',METRICS)]:
        times=[]
        for m in ('PME','ESP'):
            valid=[r for r in catalog() if r['method']==m and max(r[k]['measured'] for k in fields)<=t]
            key=m+'_'+label
            out[key+'_count']=len(valid)
            v=min(valid,key=lambda q:q['ms']) if valid else None
            out[key+'_N']=v['N'] if v else None
            out[key+'_ms']=v['ms'] if v else None
            if v:times.append(v['ms'])
        out['ratio_'+label]=times[0]/times[1] if len(times)==2 else None
    return out
def thresholds():
    cut={r[k]['measured'] for r in catalog() for k in METRICS}
    for t in sorted(cut|{1.25e-5,1.30e-5,1.33e-5,5.5e-5,6e-5,8e-5,1e-4,1.45e-4}):
        row=choices(t)
        if 1.30e-5<=t<=1.45e-4:
            assert row['ratio_joint']==row['ratio_response']
            for m in ('PME','ESP'):
                assert row[m+'_joint_count']==row[m+'_response_count']
        yield row
def inversion():
    for kind,case,method,n,tol,tau in [
         ('mesh','A-21k','ESP','48','1e-06',1e-4),('solver','A-21k','ESP','60','0.0001',1e-4),
         ('fixed','H-21k','PME',None,None,6e-5),('fixed','H-21k','ESP',None,None,6e-5)]:
        group=[s for s in screen_data() if s['study']==kind and s['method']==method and s['grid']==n and s['mutual_tol']==tol and s['case']==case]
        record=dict(source=kind,case=case,method=method,N=n,solver=tol,illustrative_target=tau)
        if kind!='fixed':assert len(group)==5
        for key in MET:
            record[key]=err(case,method)[key] if kind=='fixed' else max(s[key] for s in group)
            for suffix in ('_lo','_hi'):
                record[key+suffix]=max(s[key+suffix] for s in group) if group else None
            record[key+'_pass']=record[key]<=tau
        yield record
def check():
    fine,loose,pme,esp=list(inversion())
    assert loose['affected_force_hi']<fine['affected_force_lo']<fine['affected_force_hi']<1e-4
    assert fine['induced_dipoles_hi']<1e-4<loose['induced_dipoles_lo']
    assert esp['induced_dipoles']<pme['induced_dipoles']<6e-5
    assert pme['affected_force']<6e-5<esp['affected_force']
    x=choices(5.5e-5)
    assert [x[k] for k in ['PME_joint_N','ESP_joint_N','PME_all_N','ESP_all_N']]==[112,54,147,64]
    assert len(list(thresholds()))>=39
    return x
if __name__=='__main__':print(check())
