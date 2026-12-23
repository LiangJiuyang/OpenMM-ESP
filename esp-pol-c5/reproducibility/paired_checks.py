"""Recompute the three comparisons from the archived, whole-system outputs.

All contrasts are paired by saved frame within each experiment. The fixed
benchmark and the two searches have distinct protocols and frame sets.
"""
import numpy as np
import fixed_band as fb
import fixed_grid as fg
import split_origin
import joint_tuning as tuning
import seven_cutoffs as seven

def window_pairs():
    data=fb.archived()
    rows={(v['stage'],int(v['frame']),int(v['N']),v['window']):v for v in data}
    assert len(rows)==len(data)
    for t,base,ref in (('screen',fb.screen.archived(),'cpu'),('later',fb.old.archived(),'common')):
        for a in base:
            if int(a['N'])!=147:continue
            j=int(a['frame'])
            pme=max(float(a[q+'_'+ref]) for q in ('force','dipole'))
            high=rows[t,j,80,'sinc']
            if t=='screen':
                alt=rows[t,j,60,'sinc']
                assert max(float(alt[q+'_transfer']) for q in ('force','dipole'))<3.e-10
            for n in [60,72,80]:
                u,v=[rows[t,j,n,w] for w in ('fitted','spline')]
                for key in ('ref_nm','modes','L_nm'):
                    assert u[key]==v[key]==high[key]
                out=dict(stage=t,frame=j,ref_nm=u['ref_nm'],N=n,modes=int(u['modes']),PME147=pme,
                         wide=float(high['joint']))
                for w,row in [('fitted',u),('spline',v)]:
                    out[w]=e=float(row['joint'])
                    assert e==float(row['dipole'])
                    out[w+'_ratio']=e/pme
                    assert (e<pme)==(n==80)
                    for q in ('force','dipole'):
                        assert float(u[q])<float(v[q])
                        out[w+'_'+q+'_change']=float(row[q+'_transfer'])
                out['reduction_pct']=100*(1-out['fitted']/out['spline'])
                out['force_reduction_pct']=100*(1-float(u['force'])/float(v['force']))
                yield out

def force_difference():
    """Two ESP settings, paired by stored frame at the original mesh origin."""
    from origin_checks import archived
    rows=archived()
    key=lambda v:(v['frame'],v['seed'],v['time_ps'])
    orig=[v for v in rows if v['scalar']=='rank5' and all(v[k]==0 for k in ('dx','dy','dz'))]
    by={(key(v),v['N']):v for v in orig}
    assert len(by)==len(orig)==30
    for number,v in enumerate((x for x in orig if x['N']==30),1):
        u=by[key(v),90]
        assert v['rc_nm']==1.2 and u['rc_nm']==.6
        fixed=v['fixed']-u['fixed']
        solved=v['force']-u['force']
        assert fixed>0>solved
        yield dict(column=number,frame=v['frame'],seed=v['seed'],time_ps=v['time_ps'],
                   fixed30=v['fixed'],fixed90=u['fixed'],solved30=v['force'],solved90=u['force'],
                   fixed_difference=fixed,solved_difference=solved,
                   change=solved-fixed,coarse_dipole=v['dipole'],fine_dipole=u['dipole'])

def searches():
    fixed=next(fg.stats())
    for label,count,scale,data in [('Seven cutoffs',56,10,seven.screened()),
                                   ('Refinement',32,100,tuning.validate_screen('initial'))]:
        trials=[(max(tuning.maxima(v)[:2]),k) for k,v in data.items() if k[0]=='PME']
        best,key=min(trials)
        a=tuning.matrices(data[key])
        assert len(trials)==count and a.shape[0]==2 and a.shape[-1]==3
        assert best>fixed['PME_max_joint']
        yield dict(search=label,n_PME=count,frames=a.shape[1],references=2,
                   cutoff_nm=key[1]/scale,N=key[2],index=key[-1],force_max=a[:,:,0].max(),
                   dipole_max=a[:,:,1].max(),min_max_joint=best,
                   benchmark_frames=fixed['n_frames'],benchmark_max_joint=fixed['PME_max_joint'])

def contributions():
    data=split_origin.archived()
    a={(r['stage'],int(r['frame']),int(r['N']),r['scalar'],r['geometry']):r for r in data}
    assert len(a)==len(data)==840
    def terms(r):
        p,q,e=[float(r[k])*1.e4 for k in ('permanent','coupling','dipole')]
        c=float(r['cosine'])
        return np.array([p*p,q*q,2*p*q*c,e*e])
    for (stage,j,n,k,g),b in sorted(a.items()):
        if g!='aligned':continue
        v=a[stage,j,n,k,'staggered']
        assert v['rc_nm']==b['rc_nm']
        d=terms(b)-terms(v)
        assert np.isclose(d.sum(),2*d[3],rtol=1.e-9,atol=1.e-11)
        yield dict(stage=stage,frame=j,N=n,scalar=k,rc_nm=float(v['rc_nm']),
                   permanent_squared=d[0],coupling_squared=d[1],cross=d[2],dipole_squared=d[3],
                   cross_fraction=d[2]/d[3],lower_dipole=bool(d[3]>0),
                   sign_change=float(v['cosine'])*float(b['cosine'])<0)

if __name__=='__main__':
    rows=list(window_pairs())
    assert len(rows)==75
    for n in [60,72,80]:
        r=[v for v in rows if v['N']==n]
        assert len(r)==25
        for key in ['fitted_ratio','spline_ratio','reduction_pct','fitted_dipole_change']:
            values=[v[key] for v in r]
            print(n,key,min(values),max(values))
    for v in searches(): print(v)
    c=list(contributions())
    assert len(c)==420
    for k in ['rank','charge']:
        x=[v['cross_fraction'] for v in c if v['N']==90 and v['scalar']==k]
        assert len(x)==35
        print(k,min(x),max(x))
    for gaussian in [True,False]:
        r=[v for v in c if v['scalar'].startswith('gauss')==gaussian]
        print('Gaussian',gaussian,len(r),sum(v['lower_dipole'] for v in r),
              sum(v['lower_dipole'] and v['sign_change'] for v in r))
