"""Audit seven fixed A-21k implementations. No CUDA required.
Reconstruct every stored vector including losslessly encoded variants.
"""
from pathlib import Path
from functools import lru_cache
import hashlib, json, random, sys
import numpy as np
import joint_tuning as t

DATA=t.DATA.parent/'controls'
ARMS='ABCDEFG'
NAMES=['PME','PME, cached','ESP, five points','ESP, four points',
       'ESP, four points, 32 threads','ESP, five points, omit','PME, cached, omit']
PAIRS=['AD','BD','GD','BC','GF','FD','AB','BG','CF','CE','ED']
BASE={'B':'A','G':'A','F':'C','E':'D'}
SETTINGS={a:('PME',70,84,0) if a in 'ABG' else ('ESP',60,90,3 if a in 'DE' else 2) for a in ARMS}

@lru_cache(None)
def records(name='measurements.jsonl'):
    with (DATA/name).open() as f:return [json.loads(x) for x in f]
def rows(kind):
    return [r for r in records() if r['kind']==kind]
def only(kind):
    a,=rows(kind)
    return a
def indexed(kind):
    vals=rows(kind)
    d={r['k']:r for r in vals}
    assert len(vals)==len(d)
    return d
def assignments(a):
    p=4 if a in 'DE' else 5
    return [p,int(a!='A'),1 if a=='A' else (4 if a=='D' else 32),1 if a=='A' else p,int(a in 'FG'),0]
def repeat_order():
    rng=random.Random(20261222)
    def perm():
        a=list(ARMS)
        rng.shuffle(a)
        return a
    reg=perm()
    blocks=[]
    while len(blocks)<5:
        trial=perm()
        if all(x!=b[j] for b in blocks for j,x in enumerate(trial)):blocks.append(trial)
    return reg,blocks,perm()
def validate_inputs():
    info=json.loads((DATA/'provenance.json').read_text())
    acct=info['accounting']
    assert len(acct)==3 and [a['seconds'] for a in acct[:2]]==[189,103]
    assert sum(a['seconds'] for a in acct)<=3600
    assert all('gres/gpu:h100_pcie=1,' in a['resources'] and 'gres/gpu=1,' in a['resources'] for a in acct)
    assert acct[-1]['status']=='COMPLETED'
    for name,h in info['digests'].items():assert t.sha(DATA/name)==h,name
    for j,source in enumerate(['failed.jsonl','failed2.jsonl','measurements.jsonl']):
        events=records(source)
        control,=[r for r in events if r['kind']=='plan']
        assert control['job']==acct[j]['job']
        assert control['lib']==info['library_sha256']
        assert control['comparisons']==PAIRS and control['seed']==20261222
        assert control['settings']=={a:list(k) for a,k in SETTINGS.items()}
        assert (control['regression'],control['blocks'],control['profile'])==repeat_order()
        for file,h in control['sha256'].items():
            path=t.DATA/file if file=='joint.py' else DATA/file
            if file=='controls.py' and j<2:path=DATA/f'attempt{j+1}.py'
            assert t.sha(path)==h,file
        if j<2:
            assert not any(r['kind'] in ('start','timing') for r in events)
            assert len([r for r in events if r['kind']=='regression'])==7
            assert all(r['passes'] and r['derivative_ok'] for r in events if r['kind']=='regression')
    assert [v['k'] for v in rows('regression')]==only('plan')['regression']
    assert only('checked')['settings']==list(ARMS)
    assert not rows('error')
    for q in rows('timing')+rows('profile')+rows('regression'):
        t.test_meta(SETTINGS[q['k']],q['meta'])
        assert q['meta']['layout']==assignments(q['k'])
    return info

def load(source):
    with np.load(source,allow_pickle=False) as f:return f['vectors']
def relative(array,ref):
    def norm(x):return np.sqrt((x*x).sum(axis=(2,3)))
    return norm(array-ref)/norm(ref)
def load_impl(a):
    q=indexed('array')[a]
    z=DATA/'vectors'/(a+'.npz')
    assert q['sha256']==t.sha(z)
    v=load(z)
    if a in BASE:
        assert v.dtype==np.uint64
        v=np.bitwise_xor(v,load_impl(BASE[a]).view(np.uint64)).view(np.float64)
    assert v.shape==(35,3,21480,3) and v.dtype==np.float64 and np.isfinite(v).all()
    assert t.hash_array(v)==q['array']==indexed('regression')[a]['digest']
    return v
def validate_vectors():
    p=only('reuse')
    refs={}
    for r in [60,70,120]:
        x=load(DATA/'vectors'/f'initial-{r}.npz')
        orig,=[z for z in t.rows('reference','initial') if z['k']==r]
        assert t.hash_array(x)==orig['sha256']==indexed('reference')[r]['sha256']
        v=load(t.DATA/'vectors'/f'ref-{r}.npz')
        assert t.hash_array(v)==p['sha256'][str(r)]
        refs[r]=np.concatenate((x,v))
    for a,k in SETTINGS.items():
        arr=load_impl(a)
        q=indexed('regression')[a]
        for r,s in [(k[1],'within'),(120,'common')]:
            np.testing.assert_allclose(relative(arr,refs[r]),q[s],atol=1.e-14,rtol=1.e-11)
        if a in BASE:
            pair=indexed('paired')[a]
            assert pair['baseline']==BASE[a]
            np.testing.assert_allclose(relative(arr,load_impl(BASE[a])),pair['difference'],atol=1.e-14)
        if a in 'AD':
            v=load(t.DATA/'vectors'/(k[0]+'.npz'))
            np.testing.assert_allclose(relative(arr[15:],v),q['previous'],atol=1.e-14)
            assert np.max(q['previous'])<=1.e-6
        slope=-np.sqrt(np.mean(arr[0,0]**2))*arr[0,0].size
        np.testing.assert_allclose(q['slope'],slope)
        assert len(q['gradients'])==3
        assert [v[0] for v in q['gradients']]==[.0002,.0001,.00005]
        assert len(q['iterations'])==35 and all(i and min(i)>0 for i in q['iterations'])
        assert np.isfinite(np.array(q['energies'])).all()
        if a in BASE:assert q['iterations']==indexed('regression')[BASE[a]]['iterations']
        for h,ep,em,d,error in q['gradients']:
            assert h in (.0002,.0001,.00005) and abs((ep-em)/(2*h)-d)<1.e-8
            np.testing.assert_allclose(abs(d/q['slope']-1),error)
            assert error<.0005
        z=t.matrices(q)
        assert z.shape==(2,35,3) and z[:,:,:2].max()<=1.e-4
        np.testing.assert_allclose(t.maxima(q),q['maxima'])
        assert q['passes'] and q['derivative_ok'] and q['ok']
        del arr
    print('Verified 1,470 errors against two references, 21 energy derivatives and four differences of implementations.')
def times():
    blocks=only('plan')['blocks']
    assert len(rows('timing'))==len(rows('start'))==35
    out={k:[] for k in ARMS}
    for j,(event,row) in enumerate(zip(rows('start'),rows('timing'))):
        b,i=divmod(j,7)
        a=blocks[b][i]
        for q in [event,row]:assert (q['block'],q['index'],q['k'])==(b+1,i,a)
        assert event['charged_steps']==(j+1)*6000
        assert row['warmup']==1000 and row['steps']==5000 and row['ms']>0
        assert np.isfinite(row['energies']).all()
        out[a].append(row['ms'])
    assert only('timed')['charged_steps']==only('complete')['steps']==210000
    assert only('complete')['settings']==list(ARMS)
    return {k:np.asarray(v) for k,v in out.items()}

def summary():
    groups=['original','reuse','five-point','mixed','mixed, more spread threads','five-point, skip','reuse, skip']
    for (a,z),name in zip(times().items(),NAMES):
        p=assignments(a)
        r=indexed('regression')[a]
        q=t.maxima(r)
        yield dict(arm=a,implementation=name,variant=groups[ARMS.index(a)],**t.fields(SETTINGS[a]),induced_points=p[0],cache=p[1],
          spread_threads=p[2],field_threads=p[3],omit_initial=p[4],mean_ms=z.mean(),sd_ms=z.std(ddof=1),
          ns_day=86.4/z.mean(),max_force=q[0],max_dipole=q[1],max_total=q[2],
          max_fd_discrepancy=max(v[-1] for v in r['gradients']))

def contrasts():
    data=times()
    for pair in PAIRS:
        x,y=[data[k] for k in pair]
        ratio=x.mean()/y.mean()
        deleted=np.array([np.delete(x,j).mean()/np.delete(y,j).mean() for j in range(5)])
        yield dict(arms=pair,ratio=ratio,throughput_gain_pct=(ratio-1)*100,difference_ms=(x-y).mean(),
            low=min(x/y),high=max(x/y),omit_min=deleted.min(),omit_max=deleted.max(),
            **{'block'+str(j+1):v for j,v in enumerate(x/y)})
def errors():
    for a,r in sorted(indexed('regression').items()):
        for i,label in enumerate(['within','common']):
            for j,x in enumerate(r[label]):
                energy=r['energies'][j]
                yield dict(arm=a,frame=j,reference=label,force=x[0],dipole=x[1],total=x[2],
                     iters_min=min(r['iterations'][j]),iters_max=max(r['iterations'][j]),total_kJ_mol=energy[0],multipole_kJ_mol=energy[1])
def gradients():
    for a,r in sorted(indexed('regression').items()):
        for h,ep,em,d,z in r['gradients']:
            yield dict(arm=a,step_nm=h,Eplus=ep,Eminus=em,numerical=d,analytic=r['slope'],rel_diff=z)
def differences():
    reg=indexed('regression')
    for a,r in sorted(indexed('paired').items()):
        x=reg[a];p=r['baseline'];y=reg[p]
        for j,q in enumerate(r['difference']):
            e=np.subtract(x['energies'][j],y['energies'][j])
            yield dict(arm=a,baseline=p,frame=j,relative_force=q[0],relative_dipoles=q[1],relative_total=q[2],
                 delta_total_kJ_mol=e[0],delta_multipole_kJ_mol=e[1])
def timings():
    for q in rows('timing'):
        yield dict(arm=q['k'],block=q['block'],position=q['index']+1,ms=q['ms'],ns_day=86.4/q['ms'],
             start_potential=q['energies'][0][0],start_kinetic=q['energies'][0][1],
             end_potential=q['energies'][1][0],end_kinetic=q['energies'][1][1])

def profiles(mean=False):
    assert [r['k'] for r in rows('profile')]==only('plan')['profile']
    for a,r in sorted(indexed('profile').items()):
        assert r['frames']==list(range(32))
        z=r['records']
        v=t.components(z)
        v['iter_spread']=np.asarray(z['iterative_recip_spread_kernel_ms'])
        v['iter_gather']=np.asarray(z['iterative_recip_target_recover_ms'])
        v['outside']=sum(np.asarray(z['initial_induced_'+n+'_ms']) for n in
             ['spread_kernel','fft','convolution','target_ifft','target_recover'])
        assert all(len(s)==32 and np.isfinite(s).all() for s in v.values())
        if mean:
            yield dict(arm=a,**{k:np.mean(x) for k,x in v.items()})
        else:
            for i in range(32):yield dict(arm=a,frame=i,**{k:x[i] for k,x in v.items()})

if __name__=='__main__':
    info=validate_inputs()
    validate_vectors()
    print('GPU seconds',sum(a['seconds'] for a in info['accounting']))
    for r in summary():print(r['arm'],r['implementation'],r['mean_ms'],r['ns_day'])
    for c in contrasts():print(c['arms'],c['ratio'],c['low'],c['high'])
    for s in profiles(True):print(s)
