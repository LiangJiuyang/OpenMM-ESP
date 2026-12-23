"""Offline replay of the paired A-21k mesh, cutoff and stencil search.
The measurements use hundredths of a nanometre for the cutoff in a key.
No trajectory or timing is started.
"""
from pathlib import Path
from functools import lru_cache
import json,hashlib,random,csv
import numpy as np
from audit_c5 import DIR, read
import seven_cutoffs as broad
DATA=DIR/'joint'
radii=(55,60,70,80)
methods=('ESP','PME')
metrics=('multipole','dipoles','total')
beta=[3.117878444670699,3.22]
previous=[('ESP',60,90,0),('PME',70,108,0)]
seeds=[837291,164703]
target=1.e-4
def sha(f):
    d=hashlib.sha256()
    with f.open('rb') as z:
        while (chunk:=z.read(1048576)):d.update(chunk)
    return d.hexdigest()
def hash_array(a):return hashlib.sha256(a.tobytes()).hexdigest()
def readjson(name):return json.loads((DATA/name).read_text())
@lru_cache(None)
def events():
    with (DATA/'measurements.jsonl').open() as f:
        return [json.loads(s) for s in f]
def rows(kind,stage=None):
    return [r for r in events() if r['kind']==kind and (stage==None or r['stage']==stage)]
def only(kind):
    r,=rows(kind)
    return r
def key(r):return tuple(r['k'])
def bykey(kind,stage=None):
    rr=rows(kind,stage)
    map0={key(r):r for r in rr}
    assert len(map0)==len(rr)
    return map0
def settings():
    grids=only('plan')['grids']
    return [(m,r,n,j) for r in radii for i,m in enumerate(methods) for n in grids[str(r)][i]
            for j in range(2 if i else 4)]
def mate(k):return (*k[:3],k[3]^1)
def fields(k):
    m,r,n,j=k
    return dict(method=m,rc_nm=r/100,N=n,alpha_rc=beta[j] if m=='PME' else None,
                fit=('charge' if j>=2 else 'rank') if m=='ESP' else None,
                induced_pair_P=5-j%2 if m=='ESP' else None)
def test_meta(k,q,solver=1.e-6):
    m,r,n,j=k
    assert q['cutoff_nm']==r/100 and q['N']==n and q['precision']=='mixed'
    assert q['solver']==solver and q['verified_c5']==(m=='ESP')
    if m=='ESP':
        assert q['proofs']>=1 and q['assignment']==5-j%2 and q['alpha']==0
        assert q['fit']==fields(k)['fit']
        assert q['profile']==('fnv1a64:fd5d44ff09f16ffb' if j>=2 else 'fnv1a64:fe7f1fb2ad13991a')
        assert q['table']==('fnv1a64:aaa15753e94d1fc8' if j>=2 else 'fnv1a64:170ac6751d191e33')
    else: assert m=='PME' and abs(q['alpha']*r/100-beta[j])<1.e-10
def selfcheck():
    plan=only('plan')
    assert plan['beta']==beta and plan['seeds']==seeds
    assert list(map(int,plan['grids']))==list(radii) and len(set(settings()))==64
    assert plan['script']==sha(DATA/'joint.py') and tuple(plan['fields'])==metrics
    build=readjson('build_inputs.json')
    for p,h in build['sources'].items():assert sha(DATA/p)==h
    assert len(rows('baseline'))==len(rows('regression'))==2
    for a,b in zip(rows('baseline'),rows('regression')):
        assert a['case']==b['case'] and key(a)==key(b) and a['meta']==b['meta']
        assert b['lib']==build['libraries']['libOpenMMAmoebaCUDA.so'] and a['lib']!=b['lib']
        assert a['lib']==broad.rows('baseline')[0]['lib']
        test_meta(key(b),b['meta'],1.e-6 if b['case']=='A-21k' else 1.e-5)
        assert np.shape(b['delta'])==(5,3) and np.max(b['delta'])<=1e-6
    checks=bykey('gradient')
    cases=bykey('oracle')
    assert len(checks)==len(cases)==4 and set(checks)==set(cases)
    for k,c in checks.items():
        test_meta(k,c['meta'])
        if k[-1]%2:
            assert len(c['reciprocity'])>=1
            for a,b,v in c['reciprocity']:assert np.isfinite([a,b,v]).all() and 0<=v<2.e-6
        else:assert not c['reciprocity']
        assert [v[0] for v in c['rows']]==[.0002,.0001,.00005]
        for h,ep,em,d,e in c['rows']:
            assert d==(ep-em)/(2*h) and abs(d/c['slope']-1)==e<5.e-4
        a=cases[k]
        test_meta(k,a['meta'])
        assert np.max(abs(np.subtract(a['observed'],a['expected'])))<1.e-6
    assert only('ready')['stage']=='selfcheck'
    assert events().index(only('ready'))<events().index(rows('reference')[0])
def matrices(r):
    return np.asarray([r['within'],r['common']])
def maxima(r):return matrices(r).max(axis=(0,1))
def validate_screen(stage):
    size=15 if stage=='initial' else 20
    refs={v['k']:v for v in rows('reference',stage)}
    tests=bykey('screen',stage)
    assert set(tests)==(set(settings()) if stage=='initial' else set(winners().values()))
    assert set(refs)=={120,*[k[1] for k in tests]}
    for r,z in refs.items():
        v=z['meta']
        assert v['precision']=='double' and v['solver']==1.e-8 and v['cutoff_nm']==r/100
        assert np.shape(z['vs_common'])==(size,3)
        if r==120:assert np.max(z['vs_common'])==0
    for k,z in tests.items():
        test_meta(k,z['meta'])
        a,b=matrices(z)
        assert a.shape==b.shape==(size,3) and np.min(a)>0 and np.min(b)>0
        u=np.asarray(refs[k[1]]['vs_common'])
        assert np.all(b<=a*(1+u)+u+1e-12) and np.all(b>=a*(1-u)-u-1e-12)
        assert z['ok']==(a[:,:2].max()<=target)
        assert z['cross']==(maxima(z)[:2].max()<=target)
        assert z['total_within']==(a.max()<=target)
        assert z['total_cross']==(maxima(z).max()<=target)
    return tests
def verify_cpu():
    groups=bykey('screen','initial')
    saved=read('assignment_validation')
    for k in bykey('oracle'):
        q=fields(k)
        match=[r for r in saved if int(r['N'])==k[2] and r['fit']==q['fit']+'5' and
                r['assignment']==('P4_mutual' if k[3]%2 else 'P5')]
        assert len(match)==15
        a=np.array([[r['multipole_force'],r['dipole']] for r in match],float)
        b=matrices(groups[k])[1,:,:2]
        assert np.allclose(a[0],bykey('oracle')[k]['expected'],atol=1e-15,rtol=0)
        for name,delta in zip(metrics,(abs(a-b)).T):
            yield dict(**q,output=name,max_abs_difference=float(max(delta)),mean_abs_difference=float(np.mean(delta)))
def choose(pilots):
    basic=[]
    for r in radii:
        for m in methods:
            subset=[k for k in pilots if k[:2]==(m,r)]
            if subset:basic.append(min(subset,key=pilots.get))
    selected=basic+[k for k in previous if k in pilots and k not in basic]
    pairs=sorted([k for k in selected if k[0]=='ESP'],key=pilots.get)
    for k in pairs:
        if mate(k) in pilots and mate(k) not in selected and len(selected)<12:selected.append(mate(k))
    for k in sorted(pilots,key=pilots.get):
        if k[0]=='ESP' and mate(k) in pilots and k not in selected and mate(k) not in selected and len(selected)<=10:
            selected.extend([k,mate(k)])
    return selected
def orders():
    rng=random.Random(20261221)
    def order(x):
        x=list(x)
        rng.shuffle(x)
        return x
    screening=validate_screen('initial')
    assert list(screening)==order(settings())
    eligible=order(k for k in settings() if screening[k]['cross'])
    assert list(map(tuple,only('eligible')['settings']))==eligible and len(eligible)==only('eligible')['n']
    pilots={k:v['ms'] for k,v in bykey('timing','pilot').items()}
    assert list(pilots)==eligible
    chosen=choose(pilots)
    assert len(chosen)<=12 and chosen==list(map(tuple,only('finalists')['settings']))
    tx=rows('timing','full')
    for stage,rr,steps,warm,n in [('pilot',rows('timing','pilot'),1000,500,len(eligible)),('full',tx,5000,1000,len(chosen))]:
        for i,z in enumerate(rr):
            test_meta(key(z),z['meta'])
            assert z['steps']==steps and z['warmup']==warm and z['ms']>0 and np.isfinite(z['ms'])
            assert divmod(i,n)==(z['block'],z['index'])
    assert [key(t) for t in tx]==sum([order(chosen) for _ in range(3)],[])
    assert [key(t) for t in rows('profile')]==order(chosen)
    expect=[(seed,m) for seed in seeds for m in order(methods)]
    assert expect==[(v['seed'],v['k'][0]) for v in rows('nve')]
    return chosen
def times():
    return {tuple(k):np.array(t) for k,t in only('frozen')['timings']}
def winners():
    return {m:tuple(k) for m,k in only('frozen')['cross'].items()}
def fastest(costs):
    return {m:min([k for k in costs if k[0]==m],key=lambda k:float(np.mean(costs[k]))) for m in methods}
def ratios():
    t=times()
    for drop in [None,0,1,2]:
        c={k:np.delete(v,drop) if drop is not None else v for k,v in t.items()}
        win=fastest(c)
        a,b=[c[win[m]] for m in methods]
        yield dict(dropped_block=drop,ESP=str(win['ESP']),PME=str(win['PME']),ESP_ms=a.mean(),
                   PME_ms=b.mean(),ratio=b.mean()/a.mean(),paired_min=min(b/a),paired_max=max(b/a))
def validate_timings():
    chosen=orders()
    t=times()
    assert list(t)==chosen and list(map(tuple,only('frozen')['settings']))==chosen
    for k,v in t.items():
        np.testing.assert_equal(v,[r['ms'] for r in rows('timing','full') if key(r)==k])
    assert fastest(t)==winners()=={m:tuple(k) for m,k in only('complete')['frozen'].items()}
    assert not rows('profile_error') and len(rows('profile'))==len(t)
    for r in rows('profile'):
        test_meta(key(r),r['meta'])
        assert all(np.shape(v)==(32,) and np.isfinite(v).all() and min(v)>=0 for v in r['records'].values())
    assert events().index(rows('timing','full')[-1])<events().index(only('frozen'))<events().index(rows('profile')[0])<events().index(rows('initial')[0])
def nve_summary():
    for r in rows('nve'):
        y=np.asarray(r['energies'])
        assert len(y)==101 and np.isfinite(y).all()
        k=key(r)
        assert winners()[k[0]]==k
        x=np.arange(101)-50
        slope=x@y/(x@x)
        yield dict(**fields(k),seed=r['seed'],E_0=y[0],E_100=y[-1],
              drift_J_mol_atom_ps=1000*slope/21480,
              rms_detrended_J_mol_atom=1000*np.std(y-x*slope)/21480,
              sd_J_mol_atom=1000*np.std(y)/21480,peak_to_peak_J_mol_atom=1000*np.ptp(y)/21480)
def trajectory_check():
    assert len(list(nve_summary()))==4 and len(rows('initial'))==4
    assert sha(DATA/'holdout.npz')==only('holdout')['sha256']
    with np.load(DATA/'holdout.npz',allow_pickle=False) as f:
        x=f['positions_nm']
        assert x.shape==(20,21480,3) and len(set(hash_array(a) for a in x))==20 and np.isfinite(x).all()
        assert np.all(np.linalg.det(f['box_vectors_nm'])>0)
        paths=list(zip(f['seeds'],f['methods'],f['times_ps']))
        assert len(rows('trajectory'))==20
        for (seed,m,t),z in zip(paths,rows('trajectory')):
            assert z['seed']==seed and key(z)==winners()[m]
            assert z['time_ps']==t and abs(t-round(t))<1.e-6
            event,=[r for r in rows('nve') if key(r)==key(z) and seed==r['seed']]
            assert event['energies'][int(round(t))]==z['energy']
        assert [(s,m,round(t)) for s,m,t in paths]==[(z['seed'],z['k'][0],p) for z in rows('nve') for p in range(20,101,20)]
    for seed in seeds:
        pair,=[r for r in rows('paired') if r['seed']==seed]
        assert max(pair['dx'],pair['dv'])<1.e-7
        a,b=[r for r in rows('initial') if r['seed']==seed]
        assert {key(a),key(b)}==set(winners().values())
        with np.load(DATA/f'start-{seed}.npz',allow_pickle=False) as z:
            assert hash_array(z['x'])==a['x'] and hash_array(z['v'])==a['v']
        if pair['dx']==0:assert a['x']==b['x']
        if pair['dv']==0:assert a['v']==b['v']
def vector_check():
    tests=validate_screen('holdout')
    assert {tuple(k):tuple(d) for k,d in only('complete')['checks']}=={k:(v['ok'],v['cross']) for k,v in tests.items()}
    refs={r['k']:r for r in rows('reference','holdout')}
    norm=lambda x:np.sqrt((x*x).sum((2,3)))
    for k,s in tests.items():
        with np.load(DATA/'vectors'/f'{k[0]}.npz') as f: v=f['vectors']
        assert v.shape==(20,3,21480,3) and np.isfinite(v).all()
        assert hash_array(v)==readjson('provenance.json')['array_digests'][f'vectors/{k[0]}.npz']
        for r,kind in [(120,'common'),(k[1],'within')]:
            with np.load(DATA/'vectors'/f'ref-{r}.npz') as f: a=f['vectors']
            assert hash_array(a)==refs[r]['sha256']
            np.testing.assert_allclose(norm(a-v)/norm(a),s[kind],atol=1.e-15,rtol=0)
            del a
        del v
def validate():
    selfcheck()
    assert all(row['max_abs_difference']<1.e-6 for row in verify_cpu())
    meta=readjson('provenance.json')
    assert meta['job']==only('plan')['job'] and meta['device']['name']=='NVIDIA H100 PCIe'
    assert meta['sha256']==sha(DATA/'measurements.jsonl')
    assert meta['accounting'][-1]['status']=='COMPLETED'
    assert sum(int(r['seconds']) for r in meta['accounting'])<=9360
    for f,h in meta['files'].items():assert sha(DATA/f)==h
    validate_timings()
    trajectory_check()
    vector_check()
    return times(),winners()
def max_table(stage):
    for k,v in bykey('screen',stage).items():
        yield dict(**fields(k),**dict(zip(metrics,maxima(v))),joint=v['cross'],all_three=v['total_cross'])
def ref_maxima(stage):
    for r in rows('reference',stage):
        yield dict(rc_nm=r['k']/100,stage=stage,N=r['meta']['N'],alpha=r['meta']['alpha'],
                   **dict(zip(metrics,np.max(r['vs_common'],axis=0))))
def frames(stage):
    if stage=='initial':
        with np.load(broad.DATA/'holdout.npz') as f:
            source=[('initial',None,n) for n in range(15,20)]+[
                ('PME',s,round(t)) for s,t in zip(f['seeds'],f['times_ps'])]
    else:
        with np.load(DATA/'holdout.npz') as f:
            source=[(m,s,round(t)) for m,s,t in zip(f['methods'],f['seeds'],f['times_ps'])]
    for k,v in bykey('screen',stage).items():
        for name in ['within','common']:
            for (generator,seed,step),a in zip(source,v[name]):
                yield dict(**fields(k),generator=str(generator),seed=seed,frame_or_ps=step,
                        reference=name,**dict(zip(metrics,a)))
def timings():
    for r in rows('timing'):
        yield dict(stage=r['stage'],block=r['block'],index=r['index'],**fields(key(r)),
                warmup=r['warmup'],steps=r['steps'],ms=r['ms'])
def summary():
    for k,x in times().items():
        yield dict(**fields(k),mean_ms=x.mean(),sd_ms=x.std(ddof=1),min_ms=x.min(),max_ms=x.max(),
                   ns_day=86.4/x.mean(),selected=k in winners().values())
def components(z):
    def add(*names):return sum(np.array(z[k+'_ms']) for k in names)
    return dict(
      direct=add('total_direct'),
      spread=add('fixed_spread','initial_induced_spread_kernel','iterative_recip_spread_kernel'),
      FFT=add('fixed_fft','fixed_recip_target_ifft','initial_induced_fft','initial_induced_target_ifft',
              'iterative_recip_fft','iterative_recip_target_ifft'),
      interpolation=add('fixed_recip_target_recover','initial_induced_target_recover','iterative_recip_target_recover'),
      convolution=add('fixed_recip_convolution','initial_induced_convolution','iterative_recip_convolution'),
      geometry=add('cache','iterative_recip_bin_build'),DIIS=add('iterative_diis'),calls=np.asarray(z['iterative_calls']))
def profiles(summary_only=False):
    for t in rows('profile'):
        values=components(t['records'])
        if summary_only:
            yield dict(**fields(key(t)),**{k+'_mean':np.mean(v) for k,v in values.items()},
                       **{k+'_median':np.median(v) for k,v in values.items()})
        else:
            for i in range(32):
                yield dict(**fields(key(t)),evaluation=101+i,**{k:v[i] for k,v in values.items()})
def contrasts():
    t=times()
    e,p=[winners()[m] for m in methods]
    for pm in [previous[1],p]:
        for esp in [previous[0],mate(e),e]:
            assert esp[:3]==previous[0][:3] and pm[:2]==previous[1][:2] and pm[3]==previous[1][3]
            a,b=t[pm],t[esp]
            yield dict(PME_N=pm[2],PME_nm=pm[1]/100,PME_alpha_rc=beta[pm[3]],ESP_N=esp[2],ESP_nm=esp[1]/100,
                       ESP_fit=fields(esp)['fit'],ESP_P=fields(esp)['induced_pair_P'],
                       PME_ms=a.mean(),ESP_ms=b.mean(),ratio=a.mean()/b.mean(),time_reduction=1-b.mean()/a.mean(),
                       block1=a[0]/b[0],block2=a[1]/b[1],block3=a[2]/b[2])
def groups():
    entries=bykey('timing','pilot')
    chosen=set(map(tuple,only('finalists')['settings']))
    for m in methods:
        for rc in radii:
            t=sorted([k for k in entries if k[:2]==(m,rc)],key=lambda k:entries[k]['ms'])
            if not t:continue
            first=t[0]
            assert first in chosen
            lead=entries[first]['ms']
            for j,k in enumerate(t):
                yield dict(**fields(k),order=j+1,ms=entries[k]['ms'],slower_percent=100*(entries[k]['ms']/lead-1),
                        finalist=k in chosen,pilot_winner=(j==0),retimed=k in previous)
def width_effect():
    errors=validate_screen('initial')
    pilot=bykey('timing','pilot')
    for k in settings():
        if k[0]!='ESP' or k[3]%2:continue
        p=mate(k)
        q=fields(k)
        f5,f4=maxima(errors[k]),maxima(errors[p])
        yield dict(rc_nm=q['rc_nm'],N=q['N'],fit=q['fit'],F5=f5[0],F4=f4[0],mu5=f5[1],mu4=f4[1],
                   force_ratio=f4[0]/f5[0],dipole_ratio=f4[1]/f5[1],qualify5=k in pilot,qualify4=p in pilot,
                   pilot_ms5=pilot[k]['ms'] if k in pilot else None,pilot_ms4=pilot[p]['ms'] if p in pilot else None)
def comparison(stage):
    a=bykey('timing','pilot')
    data={k:np.array([r['ms']]) for k,r in a.items()} if stage=='pilot' else times()
    e=bykey('screen','initial')
    for k,x in data.items():
        if k[0]!='ESP' or k[3]%2 or mate(k) not in data:continue
        y=data[mate(k)]
        yield dict(rc_nm=k[1]/100,N=k[2],fit=fields(k)['fit'],stage=stage,
             time_P5_ms=x.mean(),time_P4_ms=y.mean(),ratio=x.mean()/y.mean(),
             min_ratio=min(x/y),max_ratio=max(x/y),force_P5=maxima(e[k])[0],force_P4=maxima(e[mate(k)])[0],
             dipole_P5=maxima(e[k])[1],dipole_P4=maxima(e[mate(k)])[1])
def paired_errors():
    for k,v in bykey('screen','holdout').items():
        with np.load(DATA/'holdout.npz') as f:
            for seed in seeds:
                for m in methods:
                    x=(f['seeds']==seed)&(f['methods']==m)
                    err=np.max(matrices(v)[:,x,:],axis=0)
                    assert err.shape==(5,3)
                    yield dict(**fields(k),generator=m,seed=seed,**dict(zip(metrics,err.max(axis=0))),
                         above_F=int(sum(err[:,0]>target)),above_mu=int(sum(err[:,1]>target)),
                         above_T=int(sum(err[:,2]>target)),above_either=int(sum(err[:,:2].max(axis=1)>target)))
def profile_check():
    for r in rows('gradient'):
        for h,ep,em,d,e in r['rows']:
            yield dict(**fields(key(r)),h_nm=h,Eplus=ep,Eminus=em,finite_difference=d,
                       projected_force=r['slope'],relative_error=e,
                       reciprocity=r['reciprocity'][0][-1] if r['reciprocity'] else None)
def decision_counts():
    a=bykey('screen','initial')
    for r in radii:
        for m in methods:
            k=[p for p in a if p[:2]==(m,r)]
            assert len(k)==8
            x=np.array([maxima(a[p]) for p in k])<=target
            F,U,T=x.T
            yield dict(method=m,rc_nm=r/100,n=len(x),both=sum(F&U),only_force=sum(F&~U),only_dipoles=sum(U&~F),
                       neither=sum(~(F|U)),all_three=sum(F&U&T))
if __name__=='__main__':
    _,winner=validate()
    for name,s in [('selection',ratios()),('force and dipole errors',max_table('holdout')),
                   ('4 vs 5',comparison('full')),('NVE',nve_summary())]:
        print(name)
        for z in s:print(z)
    print('Checked crossed frames and vectors for both selected methods',winner)
