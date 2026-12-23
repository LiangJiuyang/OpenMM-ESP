"""Whole-step and grid comparisons at equal electrostatic cutoffs.
The two studies retain their own numerical inputs, timings and validations.
Read archived records only. No GPU, force evaluation or MD.
"""
import numpy as np
import seven_cutoffs as first
import joint_tuning as second
import finalist_controls as more

def same_cutoff():
    times,_,_=first.rebuild()
    valid=first.screened('holdout')
    cases=[v for v in first.comparisons() if v['mode']=='same']
    assert len(cases)==7
    for r in cases:
        rc=round(10*r['PME_nm'])
        keys=[next(k for k in times if k[:2]==(m,rc)) for m in ('PME','ESP')]
        n1,n2=(k[2] for k in keys)
        assert (n1,n2)==(r['PME_N'],r['ESP_N'])
        a,b=(times[k] for k in keys)
        np.testing.assert_allclose(a/b,[r['ratio_'+str(j)] for j in range(3)])
        check=[max(np.max(np.asarray(valid[k][m])[:,:2]) for m in ('within','common')) for k in keys]
        assert (max(check)<=1.e-4)==r['passed']
        yield dict(**r,PME_points=n1**3,ESP_points=n2**3,points_saved=n1**3-n2**3,
               ESP_percent=100*(n2/n1)**3,change_ms=(a-b).mean(),
               PME_max_joint=check[0],ESP_max_joint=check[1],
               **{'delta_ms_'+str(i+1):v for i,v in enumerate(a-b)})

def equal_fraction():
    # Descriptive subset found by equality of the two volume ratios.
    rows=list(same_cutoff())
    pairs=[(x,y) for j,x in enumerate(rows) for y in rows[j+1:]
           if x['ESP_points']*y['PME_points']==x['PME_points']*y['ESP_points']]
    assert len(pairs)==1
    x,y=pairs[0]
    assert x['beta']==y['beta'] and x['passed'] and y['passed']
    for m in ('PME','ESP'):
        np.testing.assert_allclose(x[m+'_nm']*x[m+'_N'],y[m+'_nm']*y[m+'_N'])
    z=np.array([x['delta_ms_'+str(i+1)]-y['delta_ms_'+str(i+1)] for i in range(3)])
    np.testing.assert_allclose(z.mean(),x['change_ms']-y['change_ms'])
    yield dict(short_nm=x['PME_nm'],long_nm=y['PME_nm'],beta=x['beta'],
        ESP_percent=x['ESP_percent'],ratio_points_saved=x['points_saved']/y['points_saved'],
        delta_PME_ms=y['PME_ms']-x['PME_ms'],delta_ESP_ms=y['ESP_ms']-x['ESP_ms'],
        difference_ms=z.mean(),min_block=z.min(),max_block=z.max(),
        **{'block_'+str(i+1):v for i,v in enumerate(z)})

def by_operation():
    # Descriptive only. Choose the shortest timed mean within each shared cutoff
    # without using the 20 later configurations. CPU checks below use those frames.
    data=second.times()
    prof=list(second.profiles(True))
    later=list(more.maxima(more.archived()))
    def get(rows,k):
        subset=[row for row in rows if all(row[u]==v for u,v in second.fields(k).items())]
        assert len(subset)==1
        return subset[0]
    for rc in second.radii:
        pair=[[k for k in data if k[:2]==(m,rc)] for m in ('PME','ESP')]
        if not all(pair):continue
        p,e=[min(ks,key=lambda k:data[k].mean()) for ks in pair]
        t,u=[data[k] for k in (p,e)]
        left,right=[get(prof,k) for k in (p,e)]
        out=dict(rc_nm=rc/100,PME_N=p[2],ESP_N=e[2],alpha_rc=left['alpha_rc'],
                 fit=right['fit'],P=right['induced_pair_P'],ESP_percent=100*(e[2]/p[2])**3,
                 PME_ms=t.mean(),ESP_ms=u.mean(),ratio=t.mean()/u.mean(),
                 min_block=min(t/u),max_block=max(t/u))
        for part in ('direct','FFT','spread','interpolation'):
            x,y=[row[part+'_mean'] for row in (left,right)]
            out.update({part+'_PME_ms':x,part+'_ESP_ms':y,part+'_diff_ms':x-y})
        for k in [p,e]:
            v=get(later,k)
            out[k[0]+'_later_joint']=max(v[j] for j in ('force_cpu','force_common','dipole_cpu','dipole_common'))
        yield out

if __name__=='__main__':
    early=list(same_cutoff())
    assert sum(row['passed'] for row in early)==6
    print(next(equal_fraction()))
    later=list(by_operation())
    assert len(later)==3
    for r in later:print(r)
