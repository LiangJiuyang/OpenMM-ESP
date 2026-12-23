"""Compare the seven A-21k ESP grids with the 147^3 PME path.
Only the ESP mesh changes. All times are paired within job, attempt,
device and block. The five screening frames are reused across meshes.
"""
import numpy as np
from audit_c5 import MET, RUN, screen_data, comparison, read

widths=(40,48,54,60,64,72,80)

def paired_frames():
    initial=[r for r in read('scan_frames') if r['study']=='mesh']
    lookup={(r['method'],int(r['grid']),int(r['frame'])):r for r in initial}
    raw={(r['method'],int(r['grid']),int(r['frame'])):r for r in screen_data() if r['study']=='mesh'}
    assert len(raw)==len(lookup)==len(initial)==65
    for n in widths:
        for j in range(15,20):
            z=dict(ESP_grid=n,PME_grid=147,frame=j)
            ref=lookup['PME',147,j]
            for name,N in [('PME',147),('ESP',n)]:
                w=lookup[name,N,j]
                for metric in MET+['total_force']:
                    for suffix in ['_ref_rms','_change']:
                        assert w[metric+suffix]==ref[metric+suffix]
                assert w['case']=='A-21k' and float(w['mutual_tol'])==1.e-6
                r=raw[name,N,j]
                z[name+'_force']=r[MET[0]]
                z[name+'_dipole']=r[MET[1]]
                z[name+'_total']=r['total_force']
                for suffix in ['','_lo','_hi']:
                    z[name+'_joint'+suffix]=max(r[k+suffix] for k in MET)
            z['error_ratio']=z['ESP_joint']/z['PME_joint']
            z['ratio_lower']=z['ESP_joint_lo']/z['PME_joint_hi']
            z['ratio_upper']=z['ESP_joint_hi']/z['PME_joint_lo']
            yield z

def paired_bounds():
    """Finite reference changes on each side, for both force alone and the joint metric."""
    lookup={(r['method'],int(r['grid']),int(r['frame'])):r for r in screen_data() if r['study']=='mesh'}
    k=MET[0]
    for v in paired_frames():
        e=lookup['ESP',v['ESP_grid'],v['frame']]
        p=lookup['PME',147,v['frame']]
        v['force_ratio']=e[k]/p[k]
        v['force_ratio_lower']=e[k+'_lo']/p[k+'_hi']
        v['force_ratio_upper']=e[k+'_hi']/p[k+'_lo']
        assert v['force_ratio_lower']<=v['force_ratio']<=v['force_ratio_upper']
        if v['ESP_grid']==80:
            assert v['force_ratio_lower']<1<v['force_ratio_upper']
        yield v

def order_groups():
    """One paired run per block. Compare order subsets descriptively, without pooling grids."""
    rows=list(paired_times())
    assert len(rows)==23 and len(set((a['run'],a['device']) for a in rows))==23
    for n in widths:
        sub=[r for r in rows if r['ESP_grid']==n]
        groups=tuple([r for r in sub if r['PME_order']==j] for j in (1,2))
        dev=[set(r['device'] for r in g) for g in groups]
        assert all(groups) and sum(map(len,groups))==len(sub)
        for ix,g in enumerate(groups):
            p,e=np.array([(v['PME_ms'],v['ESP_ms']) for v in g]).T
            assert all(p>e)
            yield dict(ESP_grid=n,first=('PME','ESP')[ix],pairs=len(g),gpus=len(dev[ix]),
                       shared_gpus=len(dev[0]&dev[1]),PME_mean_ms=p.mean(),ESP_mean_ms=e.mean(),
                       speedup=p.mean()/e.mean(),min_pair=min(p/e),max_pair=max(p/e))

def paired_times():
    meta={(r['run'],r['device_id'],r['method']):r for r in read('timing_metadata')}
    order={(r['run'],r['device_id'],r['method']):r['order'] for r in RUN}
    base=next(r for r in meta.values() if r['case']=='A-21k' and r['method']=='PME')
    for n in widths:
        key='A-21k' if n==60 else 'A-21k-N'+str(n)
        keys,p,e=comparison(key)
        assert len(keys)==(5 if n==60 else 3)
        for (run,gpu),a,b in zip(keys,p,e):
            q=dict(ESP_grid=n,PME_grid=147,run=run,device=gpu)
            for method,N in [('PME',147),('ESP',n)]:
                x=meta[run,gpu,method]
                assert x['case']==key and int(x['grid'])==N and x['reused']=='False'
                assert all(x[k]==base[k] for k in ['state_sha256','system_sha256'])
                assert (float(x['dt_fs']),float(x['rc_nm']),float(x['mutual_tol']),
                        float(x['vdw_rc_nm']),x['precision'])==(1.,.9,1.e-6,1.2,'mixed')
                assert (int(x['warmup']),int(x['steps']))==(1000,5000)
                if method=='PME':
                    assert float(x['ewald_input'])==1.e-5
                    assert x['alpha_inv_nm']==base['alpha_inv_nm']
                q[method+'_order']=int(order[run,gpu,method])
            assert {q['PME_order'],q['ESP_order']}=={1,2}
            yield dict(**q,PME_ms=float(a),ESP_ms=float(b),speedup=float(a/b))

def stats():
    frames=list(paired_frames())
    times=list(paired_times())
    for n in widths:
        records=[r for r in frames if r['ESP_grid']==n]
        runs=[r for r in times if r['ESP_grid']==n]
        p,e=np.array([(v['PME_ms'],v['ESP_ms']) for v in runs]).T
        z=dict(ESP_grid=n,PME_grid=147,ESP_nodes=n**3,PME_nodes=147**3,
               reduction_percent=100*(1-(n/147)**3),n_frames=len(records),n_pairs=len(runs))
        for m in ('ESP','PME'):
            z[m+'_ms']=float(np.mean([v[m+'_ms'] for v in runs]))
            for k in ['joint','force','dipole','total']:
                z[m+'_max_'+k]=max(v[m+'_'+k] for v in records)
        yield dict(**z,speedup=float(p.mean()/e.mean()),paired_min=float(min(p/e)),paired_max=float(max(p/e)),
                   error_ratio=z['ESP_max_joint']/z['PME_max_joint'],
                   frame_lower=min(v['ratio_lower'] for v in records),frame_upper=max(v['ratio_upper'] for v in records),
                   ESP_upper=max(v['ESP_joint_hi'] for v in records),PME_lower=min(v['PME_joint_lo'] for v in records),
                   target_pass=all(v['ESP_joint_hi']<=1.e-4 for v in records))

def control_spread():
    """Swap the reference PME *test* record while keeping the ESP trial fixed.
    Only scalar relative errors were retained. Neither vector distances nor
    within-case uncertainty are identifiable from these substitutions.
    """
    mesh=[v for v in read('scan_frames') if v['study']=='mesh']
    series={(v['method'],int(v['grid']),int(v['frame'])):v for v in mesh}
    paired={(v['ESP_grid'],v['frame']):v for v in paired_frames()}
    rows=read('static_frames')
    times=read('timing_metadata')
    for n in widths:
        case='A-21k' if n==60 else 'A-21k-N'+str(n)
        pme=[v for v in times if v['case']==case and v['method']=='PME']
        assert pme and all(int(x['grid'])==147 and float(x['rc_nm'])==.9 and
                           float(x['ewald_input'])==1e-5 for x in pme)
        for i in range(15,20):
            base=series['PME',147,i]
            fields=[v for v in rows if v['case']==case and int(v['frame'])==i and v['group']=='system']
            vals={(v['method'],v['metric']):float(v['relative_rms']) for v in fields}
            for v in fields:
                if v['metric'] in MET:
                    assert float(v['reference_rms'])==float(base[v['metric']+'_ref_rms'])
            for k in MET:
                assert vals['ESP',k]==float(series['ESP',n,i][k])
            f,u=[vals['PME',k] for k in MET]
            trial=paired[80,i]
            assert u>f and trial['ESP_dipole']>trial['ESP_force']
            yield dict(case=case,frame=i,PME_N=147,PME_force=f,PME_dipole=u,
                       scan_PME_dipole=trial['PME_dipole'],ESP80_dipole=trial['ESP_dipole'],
                       gap=u-trial['ESP_dipole'])

if __name__=='__main__':
    assert len(list(paired_bounds()))==35 and len(list(order_groups()))==14
    checks=list(control_spread())
    assert len(checks)==35 and min(row['gap'] for row in checks)>0
    a=list(stats())
    assert [v['ESP_grid'] for v in a if not v['target_pass']]==[40]
    assert [v['ESP_grid'] for v in a if v['frame_upper']<1]==[80]
    assert all(v['frame_lower']>1 for v in a[:-1])
    assert a[-1]['ESP_upper']<a[-1]['PME_lower']
    assert sum(v['n_pairs'] for v in a)==23
    for v in a:
        print(v['ESP_grid'],*(round(v[k],6) for k in
              ('error_ratio','frame_lower','frame_upper','PME_ms','ESP_ms','speedup','paired_min','paired_max')))
