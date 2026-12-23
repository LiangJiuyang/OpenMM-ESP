"""Recompute A-21k same-device validation from the raw archived vector outputs on CPU.
Usage: python analyze.py JOB_DIR --data /path/to/reproducibility --out RESULTS
No GPU code is imported. A failed scientific criterion is a result, never a file error.
"""
from pathlib import Path
import numpy as np
import json,hashlib,argparse,csv,statistics
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as fp:
        for q in iter(lambda:fp.read(1<<20),b''):h.update(q)
    return h.hexdigest()
def digest(b,x):
    h=hashlib.sha256()
    for v in (b,x):h.update(np.ascontiguousarray(v,dtype='<f8').tobytes())
    return h.hexdigest()
def known(data):
    frames=[]
    for name,tag in [('replay/A21/frames.npz','screen'),('source_data/c5/joint/holdout.npz','later')]:
        with np.load(data/name,allow_pickle=False) as ar:
            bs,xs=ar['box_vectors_nm'],ar['positions_nm']
            if tag=='screen':
                assert list(ar['indices'])==list(range(15,20))
                ids=['screen-'+str(i) for i in ar['indices']]
            else:
                ids=[f'later-{m}-{s}-{int(t)}' for m,s,t in zip(ar['methods'],ar['seeds'],ar['times_ps'])]
            frames.extend((id,digest(b,x)) for id,b,x in zip(ids,bs,xs))
    assert len(frames)==len(set(k for k,h in frames))==len(set(h for k,h in frames))==25
    return frames
def relative(x,r):
    if not (x.shape==r.shape and x.ndim==4 and x.shape[1:]==(3,21480,3)):
        raise ValueError('Mismatched force, dipole or total-force array')
    den=np.sum(r*r,axis=(2,3),dtype=np.float64)
    assert np.all(den>0)
    q=np.sqrt(np.sum((x-r)**2,axis=(2,3),dtype=np.float64)/den)
    assert np.isfinite(q).all()
    return np.column_stack((q,np.maximum(q[:,0],q[:,1])))
def dump(out,name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def vector_read(job,name,frames):
    with np.load(job/(name+'.npz'),allow_pickle=False) as z:
        assert list(zip(z['ids'],z['digests']))==frames,name
        a=z['vectors']
    assert a.shape==(len(frames),3,21480,3) and np.isfinite(a).all()
    return a
def analyze(job,data,out):
    assert __debug__
    out.mkdir(exist_ok=True,parents=True)
    logs=[json.loads(s) for s in (job/'records.jsonl').read_text().splitlines()]
    assert logs[0]['event']=='begin' and logs[-1]['event']=='complete'
    assert logs[0]['device']==logs[-1]['device'] and 'H100 PCIe' in logs[0]['device']
    assert logs[0]['threshold']==1.e-4 and logs[0]['secondary']==1.3e-5
    assert logs[0]['order']==['ESP','PME','PME','ESP','PME'] and logs[0]['seed']==837211
    assert logs[0]['channels']==['multipole_force_kJ_per_mol_nm','induced_dipole_e_nm','total_force_kJ_per_mol_nm']
    assert logs[0]['pretest']==25 and logs[-1]['timed']==10
    assert logs[0]['version'].startswith('8.5')
    for file in ['same80.py','run.sbatch']:
        assert logs[0]['sources'][file]==sha(Path(__file__).resolve().parent/file)
    by=lambda kind:[a for a in logs if a['event']==kind]
    assert len(by('archive'))==9
    for a in by('archive'):assert sha(job/(a['tag']+'.npz'))==a['sha256'],a['tag']
    libs,=by('libraries')
    assert logs[0]['sources']['libOpenMMAmoebaCUDA.so']==libs['sha256']['libOpenMMAmoebaCUDA.so']=='c8d12dde9ccf562a1e89cf20c854f8c07d6fc460782597f97eef8507ab1acc2c'
    assert logs[0]['sources']['system.xml']==sha(data/'replay/A21/system.xml')
    assert logs[0]['sources']['state.xml']==sha(data/'replay/A21/state.xml')
    assert logs[0]['sources']['holdout.npz']==sha(data/'source_data/c5/joint/holdout.npz')
    assert logs[0]['sources']['A21_C5_C5_P5_N60.profile']==sha(data/'source_data/c5/profiles/A21_C5_C5_P5_N60.profile')
    contexts=by('context')
    assert len(contexts)==18
    assert [(z['key'],z['tag']) for z in contexts[:4]]==[(s,'before-'+s) for s in ['PME','ESP','R7','R8']]
    assert [(z['key'],z['tag']) for z in contexts[-4:]]==[(s,'after-'+s) for s in ['ESP','PME','R7','R8']]
    setup={}
    for a in contexts:
        k=a['key']
        spec=(a['n'],a['solver'],a['spatial'],a['precision'],a['alpha'])
        if k in setup:assert setup[k]==spec
        setup[k]=spec
        assert a['force_group']==1 and (a['integration_mask']&3)==3
        if k=='ESP':
            assert a['proof']['P_charge']==5 and a['proof']['scalar_smoothness']==5 and a['proof']['readback_exact']
            assert a['proof']['spline_fingerprint']=='fnv1a64:170ac6751d191e33'
            assert a['proof']['loaded_file_fingerprint']=='fnv1a64:fe7f1fb2ad13991a'
        else:assert a['proof'] is None
    assert setup['PME'][:4]==(147,1.e-6,1.e-5,'mixed')
    assert setup['ESP'][:4]==(80,1.e-6,1.e-5,'mixed')
    assert setup['R7'][:4]==(441,1.e-8,1.e-7,'double')
    assert setup['R8'][1:4]==(1.e-9,1.e-8,'double') and setup['R8'][0]>441
    runs=by('timing')
    assert len(runs)==10 and len({r['origin'] for r in runs})==1
    assert [(z['key'],z['tag']) for z in contexts[4:14]]==[(v['method'],v['tag']) for v in runs]
    assert all(float(r['ms'])>0 and abs(r['time_ps']-6.)<1e-6 for r in runs)
    assert all(r['steps']==5000 and r['warmup']==1000 and abs(r['ms']-r['seconds']/5)<1e-10 for r in runs)
    timings=[]
    for block in range(1,6):
        a,b=[v for v in runs if v['block']==block]
        assert a['order']==1 and b['order']==2 and a['method']==logs[0]['order'][block-1]
        xy={r['method']:r['ms'] for r in (a,b)}
        timings.append(dict(block=block,first=a['method'],PME_ms=xy['PME'],ESP_ms=xy['ESP'],ratio=xy['PME']/xy['ESP']))
    meta=dict(job=logs[0]['job'],device=logs[0]['device'].split(',')[0],version=logs[0]['version'],grids={k:spec[0] for k,spec in setup.items()})
    meta['timing']={k:float(np.mean([r[k] for r in timings])) for k in ['PME_ms','ESP_ms']}
    t=meta['timing']
    for k in ['PME','ESP']:
        t[k+'_sd_ms']=statistics.stdev(r[k+'_ms'] for r in timings)
        t[k+'_ns_day']=86.4/t[k+'_ms']
    t['ratio']=t['PME_ms']/t['ESP_ms']
    t['range']=[fn(r['ratio'] for r in timings) for fn in (min,max)]
    t['wins']=sum(r['ratio']>1 for r in timings)
    dump(out,'timing.csv',timings)
    prior=known(data)
    frames=prior.copy()
    with np.load(job/'endpoints.npz',allow_pickle=False) as z:
        ends=list(zip(z['ids'],z['digests']))
        assert ends==[(r['tag'],r['endpoint']) for r in runs]
        assert [digest(b,x) for b,x in zip(z['box_vectors_nm'],z['positions_nm'])]==list(z['digests'])
        assert np.allclose(z['times_ps'],6) and np.isfinite(z['velocities_nm_ps']).all()
        timed=z['vectors']
        assert timed.shape==(10,3,21480,3)
    for k,h in ends:
        if h not in [v for a,v in frames]:frames.append((k,h))
    assert len(frames)==logs[-1]['unique']
    idx=np.array([[v for a,v in frames].index(h) for k,h in ends])
    meta['n_unique']=len(frames)
    def group(i):return 'screen' if i<5 else 'later' if i<25 else 'end'
    regions={'screen':slice(0,5),'later':slice(5,25),'end':slice(25,None),'all':slice(None)}
    meta['groups']={}
    rows=[];endpoint_rows=[];stability=[]
    for phase,arr in [('before',prior),('after',frames)]:
        p,e,r7,r8=[vector_read(job,phase+'-'+k,arr) for k in ['PME','ESP','R7','R8']]
        dr=relative(r8,r7)  # R7 denominator, as in Supplementary Note S7
        pairs=[]
        for ref,r in [('R7',r7),('R8',r8)]:
            a,b=relative(p,r),relative(e,r)
            gap=b[:,3]-a[:,3]
            pairs.append((a,b))
            for i,(name,h) in enumerate(arr):
                row=dict(phase=phase,ref=ref,group=group(i),id=name,digest=h)
                for k,v in [('PME',a[i]),('ESP',b[i]),('refinement',dr[i])]:
                    for l,val in zip(('F','mu','total','J'),v):row[k+'_'+l]=float(val)
                row.update(ESP_minus_PME_J=gap[i],ESP_over_PME_J=b[i,3]/a[i,3])
                rows.append(row)
            for g,q in regions.items():
                if len(a[q])==0:continue
                sub=dict(n=len(a[q]),ESP_lower=int(np.sum(gap[q]<0)),ties=int(np.sum(gap[q]==0)),
                    J_difference_range=[float(np.min(gap[q])),float(np.max(gap[q]))])
                for k,vals in [('PME',a[q]),('ESP',b[q])]:
                    sub[k]=dict(peak=dict(zip(('F','mu','total','J'),map(float,vals.max(0)))),
                         pass1e4=int(np.sum(vals[:,3]<=1e-4)),pass1_30e5=int(np.sum(vals[:,3]<=1.30e-5)),
                         dipole_limited=int(np.sum(vals[:,0]<vals[:,1])))
                meta['groups']['-'.join([phase,ref,g])]=sub
        if phase=='before':
            before=(p,e)
            pre_pairs=pairs
            continue
        a7,b7=pairs[0];a8,b8=pairs[1]
        for h,(v,priorvec) in enumerate(zip((p,e),before)):
            ch=relative(v[:25],priorvec)
            meta[('PME','ESP')[h]+'_change_before_after']=list(map(float,ch.max(0)))
        meta['reference_change_peak']=list(map(float,dr.max(0)))
        meta['repeat_changes']={}
        for key,(a0,b0),(a1,b1) in zip(['R7','R8'],pre_pairs,pairs):
            meta['repeat_changes'][key]={
                'order':int(np.sum(np.sign(a0[:,3]-b0[:,3])!=np.sign(a1[:25,3]-b1[:25,3]))),
                **{f'{m}_{limit:g}':int(np.sum((v[:,3]<=limit)!=(w[:25,3]<=limit)))
                for m,v,w in [('ESP',b0,b1),('PME',a0,a1)] for limit in (1.e-4,1.3e-5)}}
        for i,(name,h) in enumerate(arr):
            stability.append(dict(id=name,group=group(i),ref_order_changes=bool(np.sign(b7[i,3]-a7[i,3])!=np.sign(b8[i,3]-a8[i,3])),
                ref_PME_secondary_changes=bool((a7[i,3]<=1.30e-5)!=(a8[i,3]<=1.30e-5)),
                ref_ESP_secondary_changes=bool((b7[i,3]<=1.30e-5)!=(b8[i,3]<=1.30e-5)),
                ref_target_changes=bool(((a7[i,3]<=1e-4)!=(a8[i,3]<=1e-4)) or ((b7[i,3]<=1e-4)!=(b8[i,3]<=1e-4)))))
        for i,(name,h) in enumerate(ends):
            m=runs[i]['method'];j=idx[i]
            fresh=p if m=='PME' else e
            delta=relative(timed[i:i+1],fresh[j:j+1])[0]
            info=dict(id=name,source=m,matched=arr[j][0],force_change=delta[0],dipole_change=delta[1],total_change=delta[2])
            for label,r,(a,b) in [('R7',r7,pairs[0]),('R8',r8,pairs[1])]:
                jt=relative(timed[i:i+1],r[j:j+1])[0,3]
                jf=(a if m=='PME' else b)[j,3]
                jo=(b if m=='PME' else a)[j,3]
                info[label+'_original_J']=jt
                info[label+'_fresh_J']=jf
                info[label+'_order_change']=bool(np.sign(jt-jo)!=np.sign(jf-jo))
                info[label+'_primary_change']=bool((jt<=1.e-4)!=(jf<=1.e-4))
                info[label+'_PME_secondary_change']=bool(m=='PME' and (jt<=1.30e-5)!=(jf<=1.30e-5))
                info[label+'_ESP_secondary_change']=bool(m=='ESP' and (jt<=1.30e-5)!=(jf<=1.30e-5))
            endpoint_rows.append(info)
    dump(out,'accuracy.csv',rows)
    dump(out,'endpoint_checks.csv',endpoint_rows)
    dump(out,'reference_checks.csv',stability)
    meta['reference_flips']={k:sum(r[k] for r in stability) for k in stability[0] if k.startswith('ref_')}
    meta['history_flips']={k:sum(r[k] for r in endpoint_rows) for k in endpoint_rows[0] if k.endswith('_change') and k.startswith('R')}
    meta['history_max_change']={k:max(r[k] for r in endpoint_rows) for k in ['force_change','dipole_change','total_change']}
    (out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:meta[k] for k in ('grids','timing','n_unique','reference_flips','history_flips','history_max_change')},indent=2))
    for k,vals in meta['groups'].items():
        if 'after-R8-' in k:print(k,vals)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('job_dir',type=Path)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    analyze(args.job_dir,args.data,args.out)

