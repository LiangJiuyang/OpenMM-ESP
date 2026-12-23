"""Retrospective threshold analysis at the *recorded* formal step times.
No pilot re-ranking, benchmarking or evaluation of alternative settings on new frames.
"""
import numpy as np
from joint_tuning import times,validate_screen,winners,methods,matrices,maxima,fields,width_effect
from functools import lru_cache

@lru_cache(None)
def get():
    t=times()
    s=validate_screen('initial')
    v=validate_screen('holdout')
    assert len(t)==12 and set(v)==set(winners().values())
    score={k:float(max(maxima(s[k])[:2])) for k in t}
    full={k:matrices(v[k])[:,:,:2].max(axis=(0,2)) for k in v}
    return t,score,full

def reselect(tol):
    t,score,full=get()
    row={'target':tol}
    for method in methods:
        starts=[k for k,x in score.items() if x<=tol and k[0]==method]
        if not starts:raise ValueError('No passing timed setting')
        pick=min(starts,key=lambda k:t[k].mean())
        initial=winners()[method]
        q=fields(pick)
        row.update({method+'_'+s:q[s] for s in ['rc_nm','N','fit','induced_pair_P','alpha_rc'] if q[s]!=None})
        row.update({method+'_eligible':len(starts),method+'_selection_ms':float(t[pick].mean()),
                    method+'_selection_error':score[pick],method+'_original_retained':pick==initial,
                    method+'_original_failing_frames':int(sum(full[initial]>tol)),
                    method+'_original_holdout_max':max(full[initial])})
    row['ratio']=row['PME_selection_ms']/row['ESP_selection_ms']
    return row

def series():
    t,score,full=get()
    grid=np.r_[np.arange(88,101)*1.e-6,list(score.values()),*full.values(),1.e-4]
    return [reselect(v) for v in np.unique(grid) if .88e-4<=v<=1.e-4]

def change():
    pairs=list(width_effect())
    assert len(pairs)==16
    assert all(p['dipole_ratio']>1 for p in pairs)
    assert sum(p['force_ratio']<1 for p in pairs)==6
    assert all(p['force_ratio']>1 for p in pairs if p['rc_nm']>=.7)
    for p in pairs:
        yield dict(rc_nm=p['rc_nm'],N=p['N'],fit=p['fit'],
            force_pct=100*(p['force_ratio']-1),dipole_pct=100*(p['dipole_ratio']-1),
            crosses=p['mu5']<=1.e-4<p['mu4'],**{k:p[k] for k in ('F5','F4','mu5','mu4')})

def verify():
    assert sum(p['crosses'] for p in change())==2
    assert len({p['ratio'] for p in series()})==3
    t,s,v=get()
    for m,k in winners().items():assert min([i for i in t if i[0]==m],key=lambda x:t[x].mean())==k
    assert reselect(.95e-4)['ESP_original_failing_frames']==14
    assert reselect(.96e-4)['ESP_original_failing_frames']==1
    assert reselect(.97e-4)['ESP_original_failing_frames']==0
    assert reselect(.95e-4)['ESP_N']==108
    assert reselect(.96e-4)['ESP_N']==90
    assert reselect(1.e-4)['PME_N']==84

if __name__=='__main__':
    verify()
    for v in [.88e-4,.92e-4,.95e-4,.96e-4,.97e-4,1.e-4]:
        r=reselect(v)
        print(v, r['ESP_N'], r['PME_N'], r['ratio'], r['ESP_original_failing_frames'],r['PME_original_failing_frames'])
