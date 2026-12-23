"""Verify all measured A-21k cutoff comparisons on one H100 PCIe without a GPU.
The source labels use integer tenths of a nanometre for rc.
"""
from pathlib import Path
from functools import lru_cache
import hashlib,json,random,statistics
import numpy as np
from audit_c5 import DIR, MET
DATA=DIR/'seven'
methods=('PME','ESP')
all_radii=range(6,13)
metrics=(*MET,'total_force')
tau=1e-4
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
@lru_cache(None)
def records():
    with (DATA/'measurements.jsonl').open() as stream:
        return [json.loads(line) for line in stream]
def rows(kind,stage=None):
    return [v for v in records() if v['kind']==kind and (stage is None or v['stage']==stage)]
def only(kind):
    v,=rows(kind)
    return v
def group(kind,stage):
    x=rows(kind,stage)
    data={tuple(record['k']):record for record in x}
    assert len(x)==len(data)
    return data
def keys(row):
    return tuple(row['k'])
def fields(k):
    m,r,n,j=k
    b=only('plan')['beta'][j] if m=='PME' else None
    return dict(method=m,rc_nm=r/10,N=n,alpha_rc=b,alpha_nm_inverse=(b*10/r if b else None))
def verify_inputs():
    plan=only('plan')
    assert plan['script']==sha(DATA/'rc7.py')
    assert plan['fields']==['multipole','dipoles','total']
    assert [r['case'] for r in rows('regression')]==['A-21k','L1']
    for ref,repeat in zip(rows('baseline'),rows('regression')):
        assert ref['k']==repeat['k'] and ref['lib']!=repeat['lib'] and ref['meta']==repeat['meta']
        assert np.shape(repeat['delta'])==(5,3) and np.max(repeat['delta'])<1e-6
    for case,p,system in [('L1','L1','system07.xml'),('A-21k','A21','system.xml')]:
        folder=DIR.parents[1]/'replay'/p
        s,t,xyz,box=plan['inputs'][case]
        assert sha(folder/system)==s and sha(folder/'state.xml')==t
        with np.load(folder/'frames.npz') as ar:
            for key,dg in [('positions_nm',xyz),('box_vectors_nm',box)]:
                assert hashlib.sha256(ar[key].tobytes()).hexdigest().startswith(dg)
    assert plan['readback']['P_charge']==plan['readback']['scalar_smoothness']==5
    assert plan['readback']['q_cut']==18 and plan['readback']['near_mode']=='spline8'
    assert plan['readback']['readback_exact']
    selected=[]
    for r in all_radii:
        for i,m in enumerate(('ESP','PME')):
            pts=[(m,r,n,j) for n in plan['grids'][str(r)][i] for j in range(i+1)]
            assert len(pts)==len(set(pts))==8
            selected.extend(pts)
    return selected
def screened(stage='initial'):
    return group('screen',stage)
def validate_stage(stage):
    nx=5 if stage=='initial' else 10
    refs={r['k']:r for r in rows('reference',stage)}
    assert set(refs)==set(all_radii)
    for rc,ref in refs.items():
        md=ref['meta']
        assert md['precision']=='double' and md['solver']==1.e-8 and md['cutoff_nm']==rc/10
        assert np.shape(ref['vs_common'])==(nx,3)
        if rc==12:assert np.max(ref['vs_common'])==0
    obs=screened(stage)
    for k,v in obs.items():
        meta=v['meta']
        m,r,n,j=k
        assert meta['N']==n and meta['cutoff_nm']==r/10 and meta['precision']=='mixed'
        assert meta['solver']==1.e-6 and meta['verified_c5']==(m=='ESP')
        assert abs(meta['alpha']-(fields(k)['alpha_nm_inverse'] or 0.))<1.e-10
        a,b=[np.asarray(v[s]) for s in ('within','common')]
        assert a.shape==b.shape==(nx,3) and np.min(a)>0 and np.min(b)>0
        # Vector distances to two finite references with different denominators.
        u=np.array(refs[r]['vs_common'])
        assert np.all(b<=a*(1+u)+u+1e-12) and np.all(b>=a*(1-u)-u-1e-12)
        assert v['ok']==(np.max(a[:,:2])<=tau)
        assert v['cross']==(v['ok'] and np.max(b[:,:2])<=tau)
        assert v['total_within']==(a.max()<=tau) and v['total_cross']==(max(a.max(),b.max())<=tau)
    return obs
def rates():
    groups=screened()
    for r in all_radii:
        for m in methods:
            sel=[v for k,v in groups.items() if k[:2]==(m,r)]
            assert len(sel)==8
            yield dict(method=m,rc_nm=r/10,n=8,
                  force_pass=sum(int(np.max(np.asarray(v['within'])[:,0])<=tau) for v in sel),
                  dipole_pass=sum(int(np.max(np.asarray(v['within'])[:,1])<=tau) for v in sel),
                  joint_pass=sum(v['ok'] for v in sel),common_pass=sum(v['cross'] for v in sel),
                  all_three_pass=sum(v['total_cross'] for v in sel))
def sensitivity():
    obs=screened()
    for target in (1e-4,9.e-5,8.e-5,7.5e-5,7.e-5,6.5e-5,6.e-5,5.e-5):
        for m in methods:
            for arm in ['within','common']:
                xy=np.array([np.max(v[arm],axis=0) for k,v in obs.items() if k[0]==m])
                a,b,c=(xy<=target).T
                yield dict(target=target,method=m,reference=arm,pass_both=sum(a&b),
                     force_only=sum(a&~b),dipole_only=sum(~a&b),fail_both=sum(~a&~b),pass_all=sum(a&b&c))
def measurements():
    for v in rows('screen'):
        k=keys(v)
        for i,(a,b) in enumerate(zip(v['within'],v['common'])):
            out=dict(stage=v['stage'],**fields(k))
            if v['stage']=='initial':out.update(frame=i+15,seed=None,time_ps=None)
            else:out.update(frame=i,seed=[498612,730219][i//5],time_ps=(i%5+1)*20)
            for label,z in [('within',a),('common',b)]:
                out.update({label+'_'+k:t for k,t in zip(metrics,z)})
            yield out
def maxima(stage='initial'):
    for k,v in sorted(screened(stage).items()):
        out=dict(stage=stage,**fields(k))
        for arm in ['within','common']:
            out.update({arm+'_'+key:val for key,val in zip(metrics,np.max(v[arm],axis=0))})
        out.update({l:v[l] for l in ('ok','cross','total_within','total_cross')})
        yield out
def reference_shifts():
    for v in rows('reference'):
        x=v['meta']
        for i,data in enumerate(v['vs_common']):
            yield dict(stage=v['stage'],rc_nm=x['cutoff_nm'],N=x['N'],alpha_nm_inverse=x['alpha'],
                sample=i,**{k:t for k,t in zip(metrics,data)},vector_sha256=v['sha256'])
def timings():
    for z in rows('timing'):
        yield dict(stage=z['stage'],block=z['block'],order=z['index'],**fields(keys(z)),
                   warmup=z['warmup'],steps=z['steps'],ms=z['ms'],ns_day=86.4/z['ms'])
def rebuild():
    # Reconstruct ordering without relying on the stored lists of eligible candidates.
    rng=random.Random(20261220)
    def order(a):
        a=list(a)
        rng.shuffle(a)
        return a
    expected=verify_inputs()
    init=validate_stage('initial')
    assert len(init)==112 and list(init)==order(expected)
    shortlist=order(k for k in expected if init[k]['ok'])
    assert shortlist==list(map(tuple,only('eligible')['settings']))
    assert len(shortlist)==83 and all(init[k]['total_cross'] for k in shortlist)
    pilot=group('timing','pilot')
    assert list(pilot)==shortlist
    selected=[]
    for r in all_radii:
        for m in ('ESP','PME'):
            eligible=[k for k in shortlist if k[:2]==(m,r)]
            selected.append(min(eligible,key=lambda k:pilot[k]['ms']))
    assert selected==list(map(tuple,only('finalists')['settings']))
    assert len(selected)==14
    for v in rows('timing'):
        assert v['meta']==init[keys(v)]['meta']
        assert 0<v['ms']<100 and (v['steps'],v['warmup'])==((1000,500) if v['stage']=='pilot' else (5000,1000))
    full=rows('timing','full')
    assert len(full)==42
    for j in range(3):
        t=[v for v in full if v['block']==j]
        assert [x['index'] for x in t]==list(range(14))
        assert [keys(x) for x in t]==order(selected)
    measured={k:np.array([v['ms'] for v in full if keys(v)==k]) for k in selected}
    cross={m:min([k for k in selected if k[0]==m and init[k]['cross']],key=lambda k:np.mean(measured[k])) for m in methods}
    assert cross=={m:tuple(k) for m,k in only('frozen')['cross'].items()}
    assert all(list(measured[tuple(k)])==t for k,t in only('frozen')['timings'])
    return measured,cross,order(selected)
def omissions_of_frames():
    """Only input frames determine eligibility. The tighter diagnostic never enters selection."""
    obs=screened()
    for arm in ['within','common']:
        for i in [None,0,1,2,3,4]:
            y={k:np.max(v[arm] if i is None else np.delete(v[arm],i,axis=0),axis=0) for k,v in obs.items()}
            assert {k for k,t in y.items() if max(t[:2])<=tau}=={k for k,v in obs.items() if v['ok']}
            sensitivity={}
            for g,h in [(('PME',6,126,1),('PME',9,84,0)),(('ESP',6,90,0),('ESP',12,30,0))]:
                x,z=y[g],y[h]
                assert z[0]<x[0] and z[1]>tau and max(x[:2])<=tau
                sensitivity.update({g[0]+'_force_inversion':x[0]-z[0],g[0]+'_dipole_gap':z[1]-x[1]})
            good,lowF,lowD=[y[('ESP',r,n,0)] for r,n in [(7,70),(8,56),(6,96)]]
            assert lowF[0]<good[0] and lowD[1]<good[1]
            # Any target in [lo,hi) accepts "good" but neither alternative on these outputs.
            lo,hi=max(good[:2]),min(lowF[1],lowD[0])
            assert lo<=7.5e-5<hi
            yield dict(reference=arm,omitted_initial_frame=(None if i is None else 15+i),
                joint_pass=sum(max(t[:2])<=tau for t in y.values()),all_outputs=sum(max(t)<=tau for t in y.values()),
                **sensitivity,lo_inclusive=lo,hi_exclusive=hi,ESP70_F=good[0],ESP70_D=good[1],
                ESP56_F=lowF[0],ESP56_D=lowF[1],ESP96_F=lowD[0],ESP96_D=lowD[1])
def repeat_screen():
    import csv
    with (DIR/'scan_frames.csv').open() as f:
        inputs=list(csv.DictReader(f))
    for k,v in sorted(screened().items()):
        if k[1]!=9:continue
        previous=[r for r in inputs if r['study']=='mesh' and int(r['grid'])==k[2] and r['method']==k[0]
                  and (k[0]=='ESP' or abs(float(r['alpha_inv_nm'])-v['meta']['alpha'])<1.e-12)]
        if not previous:continue
        assert [int(r['frame']) for r in previous]==list(range(15,20))
        assert all(float(r['mutual_tol'])==v['meta']['solver'] for r in previous)
        old=np.array([[float(t[key]) for key in metrics] for t in previous])
        new=np.asarray(v['within'])
        change=abs(old-new).max(0)
        assert change.max()<1.31e-8 and (old[:,:2].max()<=tau)==v['ok']
        yield dict(**fields(k),old_Ewald_input=previous[0]['ewald_input'],pass_two=v['ok'],
               max_abs_change_force=change[0],max_abs_change_dipoles=change[1],max_abs_change_total=change[2])
def independent_force_check():
    """Compare two scalar-vector error norms between the independent and GPU implementations."""
    import csv
    with (DIR/'static_particles.csv').open() as f:
        particles=list(csv.DictReader(f))
    data=[r for r in particles if r['design']=='cutoff']
    assert len(data)==25
    steps=screened()
    for row in data:
        r,n,i=round(float(row['rc_nm'])*10),int(row['grid']),int(row['frame'])-15
        k=('ESP',r,n,0)
        f,d=[float(row[key]) for key in ('force_RRMS','mu_RRMS')]
        a,b,c=steps[k]['common'][i]
        assert max(abs(f-a),abs(d-b))<1.1e-7
        if i==0:
            assert max(float(row[key]) for key in ('work_error_1e_minus5_nm','work_error_2e_minus5_nm'))<7.4e-9
        yield dict(frame=i+15,rc_nm=r/10,N=n,fixed_mu_force=float(row['fixed_mu_force']),
                   recomputed_force=f,recomputed_dipole=d,gpu_force=a,gpu_dipole=b,
                   abs_diff_force_norm=abs(f-a),abs_diff_dipole_norm=abs(d-b),
                   relative_change=-float(row['relative_reduction']),cosine=float(row['cosine']))
    for frame in range(15,20):
        arrays=[[float(next(item for item in data if (int(item['frame']),int(item['grid']))==(frame,n))[metric])
                 for n in (90,30)] for metric in ('fixed_mu_force','force_RRMS','mu_RRMS')]
        x,y,z=arrays
        assert x[0]<tau<x[1] and y[1]<y[0]<tau and z[0]<z[1]
def selection_margins():
    selected=list(map(tuple,only('finalists')['settings']))
    pilots=group('timing','pilot')
    for k in selected:
        s=sorted((v['ms'],u) for u,v in pilots.items() if u[:2]==k[:2])
        assert s[0][1]==k
        b=fields(s[1][1])
        yield dict(**fields(k),eligible=len(s),best_pilot_ms=s[0][0],next_N=b['N'],next_alpha_rc=b['alpha_rc'],
                 next_pilot_ms=s[1][0],edge_percent=100*(s[1][0]/s[0][0]-1))
def trajectories():
    for v in rows('trajectory'):
        yield dict(**fields(keys(v)),seed=v['seed'],time_ps=v['time_ps'],energy_kj_mol=v['energy'])
def verify_origin():
    p=json.loads((DATA/'provenance.json').read_text())
    act=p['accounting']
    assert act['id']==p['job']==only('plan')['job'] and act['status']=='COMPLETED' and act['exit']=='0:0'
    assert 'gres/gpu=1,' in act['resources'] and 0<int(act['seconds'])<=14400
    assert p['device']['name']=='NVIDIA H100 PCIe'
    for key,d in p['sources'].items():assert sha(DATA/key)==d
    assert p['profile_fingerprint']==only('plan')['readback']['loaded_file_fingerprint']
    assert all(v['lib']==p['cuda_hashes'][s] for s in ('baseline','regression') for v in rows(s))
    assert len(p['changed'])==2 and sha(DATA/'measurements.jsonl')==p['portable_sha256']
    assert len(list(omissions_of_frames()))==12 and len(list(selection_margins()))==14
    assert all(x['joint_pass']==x['common_pass']==x['all_three_pass'] for x in rates())
    tr=list(trajectories())
    assert len(tr)==10 and all(t['method']=='PME' and t['N']==112 and t['rc_nm']==.9 and
        t['alpha_rc']==only('plan')['beta'][1] and np.isfinite(t['energy_kj_mol']) for t in tr)
    return tr
def validate():
    x,best,order=rebuild()
    tr=verify_origin()
    assert len(list(independent_force_check()))==25 and len(list(repeat_screen()))==8
    obs=validate_stage('holdout')
    assert list(obs)==order
    t=records()
    assert next(i for i,v in enumerate(t) if v['kind']=='frozen') < next(i for i,v in enumerate(t) if v['kind']=='trajectory')
    assert only('complete')['frozen']==only('frozen')['cross']
    for k,a in only('complete')['checks']:assert a==[obs[tuple(k)]['ok'],obs[tuple(k)]['cross']]
    path=DATA/'holdout.npz'
    assert sha(path)==only('holdout')['sha256']
    with np.load(path,allow_pickle=False) as f:
        assert np.array_equal(f['seeds'],np.repeat([498612,730219],5))
        assert np.array_equal(f['seeds'],[t['seed'] for t in tr])
        assert np.array_equal(f['times_ps'],[t['time_ps'] for t in tr])
        assert f['positions_nm'].shape==(10,21480,3) and np.all(np.isfinite(f['positions_nm']))
        np.testing.assert_allclose(f['times_ps'],np.tile(np.arange(20,101,20),2),atol=1.e-6)
        assert f['box_vectors_nm'].shape==(10,3,3) and np.all(np.linalg.det(f['box_vectors_nm'])>0)
    return x,best
def finalists():
    x,best,_=rebuild()
    valid=screened('holdout')
    pilot=group('timing','pilot')
    for k,v in x.items():
        out=dict(**fields(k),pilot_ms=pilot[k]['ms'],mean_ms=v.mean(),sd_ms=v.std(ddof=1),ns_day=86.4/v.mean(),
            winner=k==best[k[0]],holdout_pass=valid[k]['ok'],holdout_cross=valid[k]['cross'],
            holdout_total=valid[k]['total_cross'])
        for ref in ('within','common'):
            out.update({ref+'_'+key:val for key,val in zip(metrics,np.max(valid[k][ref],axis=0))})
        yield out
def comparisons():
    x,best,_=rebuild()
    val=screened('holdout')
    for r in [*all_radii,None]:
        p,e=[next(k for k in x if k[:2]==(m,r)) if r else best[m] for m in methods]
        a,b=x[p],x[e]
        status='ok' if r else 'cross'
        yield dict(mode='same' if r else 'separate',PME_nm=p[1]/10,ESP_nm=e[1]/10,
                   PME_N=p[2],ESP_N=e[2],beta=fields(p)['alpha_rc'],PME_ms=a.mean(),ESP_ms=b.mean(),
                   PME_ns_day=86.4/a.mean(),ESP_ns_day=86.4/b.mean(),ratio=a.mean()/b.mean(),
                   ratio_0=a[0]/b[0],ratio_1=a[1]/b[1],ratio_2=a[2]/b[2],
                   min_pair=np.min(a/b),max_pair=np.max(a/b),passed=val[p][status] and val[e][status])
def target_variation():
    """Descriptive use of initial five-frame errors within the 14 settings with complete timing.
    No selection uses the new configurations. No ranking of untimed alternatives is inferred.
    """
    x,chosen,_=rebuild()
    orig=screened()
    fresh=screened('holdout')
    upper=lambda obs,k:np.max([obs[k][ref] for ref in ('within','common')],axis=(0,1))
    for t in [1e-4,9.e-5,8.e-5,7.5e-5,7.e-5,6.5e-5,6.e-5,5.5e-5,5.e-5,4.e-5,3.e-5,2.e-5]:
        for n in [2,3]:
            valid=[k for k in x if max(upper(orig,k)[:n])<=t]
            out=dict(target=t,outputs=n)
            est={}
            for m in methods:
                subset=[k for k in valid if k[0]==m]
                v=min(subset,key=lambda k:x[k].mean(),default=None)
                if t==tau:assert v==chosen[m]
                est[m]=x[v].mean() if v else None
                out.update({m+'_eligible':len(subset),m+'_rc':v[1]/10 if v else None,m+'_N':v[2] if v else None,
                            m+'_initial_max':max(upper(orig,v)[:n]) if v else None,
                            m+'_new_max':max(upper(fresh,v)[:n]) if v else None,
                            m+'_ms':est[m]})
            out['ratio']=est['PME']/est['ESP'] if all(est.values()) else None
            yield out
def pilot_sensitivity():
    """Separate a change of candidate set from a change of timing protocol."""
    originals=screened()
    pilots={k:v['ms'] for k,v in group('timing','pilot').items()}
    formal,chosen,_=rebuild()
    assert set(formal)<=set(pilots) and len(pilots)==83 and len(formal)==14
    limit={k:np.max([np.asarray(v[arm])[:,:2] for arm in ('within','common')])
           for k,v in originals.items()}
    pools=[('all','pilot',pilots),('finalists','pilot',{k:pilots[k] for k in formal}),
           ('finalists','formal mean',{k:np.mean(v) for k,v in formal.items()})]
    for target in [1e-4,9.e-5,8.e-5,7.5e-5,7.e-5,6.5e-5,6.e-5,5.5e-5,5.e-5,4.e-5,3.e-5,2.e-5]:
        assert {k for k in limit if limit[k]<=target}<=set(pilots)
        for name,source,times in pools:
            row=dict(target=target,initial_set=name,n=len(times),measurement=source)
            for m in methods:
                eligible=[k for k in times if k[0]==m and limit[k]<=target]
                k=min(eligible,key=times.get,default=None)
                if target==tau and source=='formal mean':assert k==chosen[m]
                row.update({m+'_eligible':len(eligible),m+'_rc_nm':k[1]/10 if k else None,
                            m+'_N':k[2] if k else None,m+'_beta':fields(k)['alpha_rc'] if k else None,
                            m+'_error':limit.get(k),m+'_ms':times.get(k),
                            m+'_has_formal_timing':(k in formal) if k else None})
            a,b=row['PME_ms'],row['ESP_ms']
            row['ratio']=a/b if a and b else None
            yield row

def boundaries():
    """Check whether either method's selected grid hit the lower search limit."""
    x,best,_=rebuild()
    original=screened()
    for k,v in x.items():
        m,r,n,j=k
        tests=[q for q in original if q[:2]==(m,r)]
        assert len(tests)==8
        grids=sorted({q[2] for q in tests})
        def count(j):
            return sum(original[q]['cross'] for q in tests if q[3]==j)
        yield dict(**fields(k),min_N=min(grids),max_N=max(grids),smallest_N=(n==grids[0]),
            smallest_cutoff=(r==min(all_radii)),n_grids=len(grids),passes_first_split=count(0),
            passes_second_split=count(1) if m=='PME' else None,shortest_mean=(k==best[m]),
            equal_time_reduction_pct=100*(1-x[best['ESP']].mean()/v.mean()) if m=='PME' else None)

def rate_response():
    x,chosen,_=rebuild()
    for m in methods:
        origin=next(k for k in x if k[:2]==(m,9))
        k=chosen[m]
        delta=x[origin]/x[k]
        yield dict(method=m,initial_cutoff_nm=0.9,initial_N=origin[2],selected_cutoff_nm=k[1]/10,
                   selected_N=k[2],initial_ns_day=86.4/x[origin].mean(),selected_ns_day=86.4/x[k].mean(),
                   gain_percent=100*(x[origin].mean()/x[k].mean()-1),min_block_percent=100*(min(delta)-1),
                   max_block_percent=100*(max(delta)-1))
def omissions():
    x,best,_=rebuild()
    valid=screened('holdout')
    for i in range(3):
        keep=[j for j in range(3) if j!=i]
        p,e=[min([k for k in x if k[0]==m],key=lambda k:x[k][keep].mean()) for m in methods]
        yield dict(dropped_block=i,PME_nm=p[1]/10,ESP_nm=e[1]/10,ratio=x[p][keep].mean()/x[e][keep].mean(),
                   excluded_pair_ratio=x[p][i]/x[e][i],same_selection=(p==best['PME'] and e==best['ESP']),
                   holdout_joint=valid[p]['cross'] and valid[e]['cross'])
if __name__=='__main__':
    x,selected=validate()
    assert len(list(pilot_sensitivity()))==36 and len(list(boundaries()))==14
    print('Seven-cutoff selection verified.',selected)
    for v in comparisons(): print(v['PME_nm'],v['ESP_nm'],v['ratio'],v['passed'])
