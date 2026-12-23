"""Recompute paired effects, complete-step means, error screens and NVE slopes.
Run from any directory. Needs Python 3.10+ and NumPy. No simulation package needed.
"""
import csv
from pathlib import Path
import json, hashlib, math
import numpy as np

DIR=Path(__file__).resolve().parent/'source_data'/'c5'
R=json.loads((DIR/'c5_results.json').read_text())
A=['A-2k','A-21k','A-171k','A-1375k-periodic-clone']
H=[k.replace('A-','H-') for k in A[1:]]
SETS=A[:3]+['L1']+H
MET=['affected_force','induced_dipoles']
def read(name):
    with (DIR/(name+'.csv')).open() as f: return list(csv.DictReader(f))
ST=read('static_frames')
RUN=read('timing_runs')
def sub(case,method,metric,group='system',key='relative_rms'):
    return np.array([float(x[key]) for x in ST if (x['case'],x['method'],x['metric'],x['group'])==(case,method,metric,group)])
def err(case,m):
    if case in H:
        h=R['hippo'][case]
        return h['pme_static'] if m=='PME' else h['static'] or h['package']['static']['max_RRMS']
    return R['amoeba_static'][case][m]
def records(c,m):
    return {(x['run'],x['device_id']):float(x['ms_per_step']) for x in RUN if x['case']==c and x['method']==m}
def cost(c,m):
    if c in H:
        return R['hippo'][c]['timing'][{'PME':'PME_0p7','ESP':'C5-hermite'}[m]]
    return R['amoeba_timing'][c][m]
def sweep():
    for tol,meas in R['pme_frontier']['timing']['A-21k'].items():
        yield 'PME',tol,meas,R['pme_frontier']['errors']['A-21k'][tol]
    for n in (40,48,54,60,64,72,80):
        c='A-21k'+(f'-N{n}' if n!=60 else '')
        yield 'ESP',str(n),cost(c,'ESP'),err(c,'ESP')
def energy():
    t,*v=np.loadtxt(DIR/'nve_1ps.csv.gz',delimiter=',',skiprows=1,unpack=True)
    assert np.array_equal(t,np.arange(50001))
    t=t/1000
    for arm,x in zip(['A_PME','A_ESP','H_PME','H_ESP'],v):
        y=(x-x[0])*1000/21480
        slope,intercept=np.polyfit(t,y,1)
        yield arm,t,y,slope,slope*t+intercept
def profiles():
    for p in sorted((DIR/'profiles').glob('*.profile')):
        lines=[x.split() for x in p.read_text().splitlines()]
        s={x[0]:np.array(x[2:],float) for x in lines if len(x)>2}
        for x in lines:
            if len(x)>2: assert int(x[1])==len(s[x[0]])
        yield p.name,s,16 if p.name.startswith('A21') else 1
def window(s,bins,phase,derivative='spread'):
    """Unit cell phase in [0,1), lanes at offsets phase + 1.5 - j.
    Return five weights, optionally differentiated with respect to phase.
    """
    j,x=divmod(bins*phase,1)
    w=s[derivative].reshape(-1,5,bins)[:,:,int(j)]
    return np.polynomial.polynomial.polyval(x-.5,w)
def moduli(s,bins,mesh):
    """Numerical transform of the stored (piecewise) assignment window."""
    W=s['spread'].reshape(-1,5,bins)
    x,w=np.polynomial.legendre.leggauss(24)
    x*=.5
    w*=.5
    t=(x[None,None,:]+np.arange(bins)[None,:,None]+.5)/bins+1.5-np.arange(5)[:,None,None]
    wx=np.polynomial.polynomial.polyval(x,W)*w/bins
    phi=np.array([(np.cos(2*np.pi*v*t)*wx).sum() for v in np.fft.fftfreq(mesh)])
    return 1/phi**2
def near(s,x,m):
    """Fraction of bare radial coefficient left in the direct sum, before damping."""
    far=np.polynomial.chebyshev.chebval(2*x*x-1,s[f'far_r{m}_cheb'])
    return 1-(.7*x)**(2*m+1)*far/math.prod(range(1,2*m+1,2))
def cutoff_control():
    p=DIR/'design_baseline.txt'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='c2ea2edff72eb2e8f1ddb349a92f74502cf0ccff7c2e3ed5cb6e7f5f13161c1d'
    # The radial factors are stored at 0.7 nm for both profiles.
    z={q[0]:np.asarray(q[2:],float) for line in p.read_text().splitlines() if len(q:=line.split())>2}
    _,s,_=next(profiles())
    x=np.linspace(.94,1,601)
    return x,*[near(pr,x,m) for pr in (z,s) for m in (4,5)]
def diff_stats(diff):
    return np.mean(diff),np.std(diff,ddof=1)/np.sqrt(len(diff))
def refinement():
    # Bounding the error relative to a second finite reference, not a continuum limit.
    lookup=lambda a:(a['case'],a['frame'],a['group'],a['metric'])
    refs={lookup(a):a for a in read('reference_frames')}
    for a in ST:
        r=refs[lookup(a)]
        e=float(a['relative_rms'])
        d=float(r['relative_change'])
        assert d<1 and float(a['reference_rms'])==float(r['baseline_rms'])
        lo,hi=max(e-d,0)/(1+d),(e+d)/(1-d)
        yield dict(case=a['case'],method=a['method'],frame=a['frame'],group=a['group'],metric=a['metric'],
                   initial_RRMS=e,reference_change=d,lower_bound=lo,upper_bound=hi,
                   classification='pass' if hi<=1e-4 else 'fail' if lo>1e-4 else 'undetermined')
def check_spectrum(name,s,b):
    """Compute the transform from the real-space Chebyshev coefficients, SI S2, S57."""
    x,w=np.polynomial.legendre.leggauss(96)
    x=(1+x)/2
    h=s['far_h_cheb']
    ch=np.polynomial.chebyshev
    # phi(x) = x h(2 x^2-1). The factor two cancels the half-interval weight.
    z=2*x*x-1
    integrand=ch.chebval(z,h)+4*x*x*ch.chebval(z,ch.chebder(h))
    qmax=18 if b==16 else 32
    q=np.linspace(0,qmax,1001)
    direct=np.cos(q[:,None]*x)@(w*integrand)
    fitted=ch.chebval(2*(q/qmax)**2-1,s['split_cheb'])
    peak=max(abs(fitted-direct))
    print(name,'spectrum max absolute discrepancy',peak,'at q=1',ch.chebval(2/qmax**2-1,s['split_cheb']))
    assert peak<3e-12

def check_pair_proxy():
    """Reconstruct the fixed C3 power denominators, then aggregate the raw rank-pair powers."""
    data=json.loads((DIR/'fit_summary.json').read_text())
    a=data['AMOEBA_split']['inputs']
    win=data['AMOEBA_window']
    p=DIR/'design_baseline.txt'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='c2ea2edff72eb2e8f1ddb349a92f74502cf0ccff7c2e3ed5cb6e7f5f13161c1d'
    co=next(np.array(s.split()[2:],float) for s in p.read_text().splitlines() if s.startswith('split_cheb '))
    n=np.arange(-30,30)**2
    k2=(n[:,None,None]+n[None,:,None]+n[None,None,:])*(2*np.pi/a['calibration_cubic_box_median_nm'])**2
    k2=k2[(k2>0)&(k2*.9**2<=18**2)]
    assert k2.size==a['represented_nonzero_modes']
    chi=np.polynomial.chebyshev.chebval(2*k2*(.9/18)**2-1,co)
    ranks=np.array(a['permanent_multipole_covariance'])[:,None]*k2**np.arange(3)[:,None]
    denom=(ranks*(chi**2/k2))@ranks.T
    groups=np.indices((3,3)).max(axis=0)
    for k,v in [('initial',win['baseline']),('selected',win['selected']['metrics'])]:
        power=np.array(v['alias_power_per_ordered_rank_pair'])+np.array(v['omitted_power_per_ordered_rank_pair_q128'])
        ratios=[]
        for mask in [groups>=0,groups==2,np.indices((3,3)).min(axis=0)==2]:
            ratios.append(np.sqrt(power[mask].sum()/denom[mask].sum()))
        print(k,'combined, quadrupole-involving, QQ proxies',ratios)
        np.testing.assert_allclose(ratios,[v[f+'_RMS_q128'] for f in ['combined','quadrupole_combined','QQ_combined']],rtol=1e-7)

def check_profiles():
    h=json.loads((DIR/'record_sha256.json').read_text())
    for name,s,k in profiles():
        assert hashlib.sha256((DIR/'profiles'/name).read_bytes()).hexdigest()==next(v for p,v in h.items() if p.endswith(name))
        v=s['spread'].reshape(-1,5,k).astype('f')
        for d in ('d1','d2','d3'):
            if d not in s: break
            v=np.arange(1,len(v),dtype='f')[:,None,None]*v[1:]*k
            np.testing.assert_array_equal(v.ravel(),s[d].astype('f'))
        dev=max(abs(window(s,k,x).sum()-1) for x in np.arange(1024)/1024)
        print(name,'max partition deviation',dev,'w(0.31)',window(s,k,.31))
        assert dev<1e-6
        if 'far_r5_cheb' in s:
            check_spectrum(name,s,k)
            assert max(abs(near(s,1.,m)) for m in range(6))<1e-10
        for key in s:
            if key.startswith('inv_moduli'):
                n=int(key[len('inv_moduli'):])
                z=moduli(s,k,n)
                print(key,'max relative difference',np.max(abs(z/s[key]-1)))
                np.testing.assert_allclose(z,s[key],rtol=2e-6)
def check_cost(c,m,meas):
    v=np.array(list(records(c,m).values()))
    assert len(v)==meas['n']
    np.testing.assert_allclose([np.mean(v),np.std(v,ddof=1)],[meas['mean'],meas['sd']],rtol=1e-8)
def check_versions():
    impl=DIR/'implementation'
    index=json.loads((impl/'build_index.json').read_text())
    for key,v in index.items():
        assert hashlib.sha256((impl/key).read_bytes()).hexdigest()==v['local_sha256']
    for key,sh in [('esp_pol_c5/amoeba_build.json','a0f45e516bff'),
                   ('hippo_c5_joint/window_refit/near_table/build/manifest.json','8a913fd46e57'),
                   ('esp_pol_c5/hippo_install_hermite/manifest.json','a161e7341178')]:
        assert index[key]['original_sha256'].startswith(sh)
    for folder in ['amoeba_c5_validation/coulomb/spline8','hippo_c5_joint/window_refit/near_table']:
        table=impl/folder/'C5NearTableData.h'
        assert hashlib.sha256(table.read_bytes()).hexdigest()==json.loads((table.parent/'coefficients.json').read_text())['table_sha256']
    from replay.check import verify as verify_sources
    verify_sources()
    print('Verified build markers and near-field tables')

def scan_choices(target):
    """Compare the minimum observed means on both sides of the measured scan."""
    for label,keys in [('force',MET[:1]),('joint',MET)]:
        winners=[]
        for method in ['PME','ESP']:
            passed=[(t['mean'],s) for m,s,t,e in sweep() if m==method and max(e[k] for k in keys)<=target]
            winners.append(min(passed) if passed else (None,None))
        (p,pt),(e,en)=winners
        yield target,label,pt,en,p,e,p/e if p and e else None

def check_hippo():
    """Read the archived H-21k ESP output and three double-precision references."""
    import struct
    path=DIR/'h21_static'
    prov=json.loads((path/'provenance.json').read_text())
    h=prov['H-21k']
    pins={**{k+'.npz':v for k,v in h['raw_sha256'].items()},'esp.bin':h['c5_vectors_sha256'],
          'system.xml':h['system_sha256'],'state.xml':h['state_sha256'],
          'order7.patch':prov['reference_build']['reference_source_patch_sha256']}
    for filename,digest in pins.items():
        assert hashlib.sha256((path/filename).read_bytes()).hexdigest()==digest,filename
    fields=['total_force']+MET
    dtype=np.dtype([('frame','<u4'),('time','<f8'),('box','<f8',(3,3)),('positions','<f8',(21480,3)),
                    *((k,'<f8',(21480,3)) for k in fields)])
    with (path/'esp.bin').open('rb') as f:
        head=f.read(24)
        assert struct.unpack('<8s4I',head)==(b'HIPPOAD1',1,21480,5,1)
        data=np.fromfile(f,dtype,count=5)
        assert not f.read(1)
    assert np.array_equal(data['frame'],np.arange(15,20))
    refs={}
    for tag in ['R0','R1','R2']:
        with np.load(path/(tag+'.npz'),allow_pickle=False) as file:
            assert np.array_equal(data['frame'],file['source_indices'])
            np.testing.assert_allclose(data['time'],file['times_ps'],rtol=0,atol=1e-10)
            refs[tag]={k:file[k] for k in fields}
    # Rebuild the exact input file from the shared coordinates and R2 output.
    reference=data.copy()
    for k in fields: reference[k]=refs['R2'][k]
    assert hashlib.sha256(head+reference.tobytes()).hexdigest()==h['c5_input_sha256']
    changes=read('hippo_changes')
    levels=read('hippo_levels')
    with (DIR.parent/'reference_checks.csv').open() as f: maxima=list(csv.DictReader(f))
    assert len(changes)==len(levels)==30
    def rrms(a,b):
        norm=lambda x:np.linalg.norm(x.reshape(5,-1),axis=1)
        return norm(a-b)/norm(b)
    for case in H[:2]:
        for tag in refs:
            lev=[x for x in levels if x['case']==case and x['level']==tag]
            assert [int(z['index']) for z in lev]==list(range(15,20))
            assert all((z['candidate_denominator']=='True')==(tag=='R2') and z['order']=='7' for z in lev)
        for pair in ('R0_to_R1','R1_to_R2','R0_to_R2'):
            a,b=pair.split('_to_')
            rows=[x for x in changes if x['pair']==pair and x['case']==case]
            assert [int(z['index']) for z in rows]==list(range(15,20))
            for k in fields:
                values=[float(x[k]) for x in rows]
                assert max(values)<1e-5
                checks=[float(x['relative_rms']) for x in maxima if (x['case'],x['phase'],x['pair'],x['channel'])==(case,'heldout',pair,k)]
                assert checks and all(x==max(values) for x in checks)
                if case=='H-21k':
                    np.testing.assert_allclose(rrms(refs[b][k],refs[a][k]),values,rtol=3e-9,atol=2e-16)
    expected=[x for x in read('other_frames') if x['case']=='H-21k' and x['method']=='ESP']
    for k in fields:
        values=rrms(data[k],refs['R2'][k])
        np.testing.assert_allclose(values,[float(x[k]) for x in expected],rtol=2e-12,atol=2e-16)
        print('H-21k ESP vs R2, five frames, max',k,values.max())
    for target,pme in [(8e-5,['3e-05','3e-05']),(1e-4,['0.0001','3e-05']),(1.2e-4,['0.0001','0.0001'])]:
        choices=list(scan_choices(target))
        assert [row[2] for row in choices]==pme and all(row[3]=='54' for row in choices)
        print('A-21k target',target,'force and joint ratios',*(x[-1] for x in choices))

def screen_data():
    """One row per measured frame. Bound the effect of a finite change of reference."""
    for r in read("scan_frames"):
        out={k:r[k] for k in ("study","case","method","frame","grid","mutual_tol","ewald_input")}
        for q in MET+['total_force']:
            val,delta=float(r[q]),float(r[q+'_change'])
            out[q]=val
            out[q+'_lo']=max(val-delta,0)/(1+delta)
            out[q+'_hi']=(val+delta)/(1-delta)
        yield out

def comparison(c):
    p,e=[records(c,m) for m in (['PME_0p7','C5-hermite'] if c in H else ['PME','ESP'])]
    paired=sorted(p.keys() & e.keys())
    x=np.array([p[k] for k in paired])
    y=np.array([e[k] for k in paired])
    return paired,x,y

def matched_results(c):
    keys,x,y=comparison(c)
    raw=cost(c,'PME')['mean']/cost(c,'ESP')['mean']
    same=x.mean()/y.mean()
    ids=np.array([i[1] for i in keys])
    devices=np.unique(ids)
    keep=[x[ids!=gpu].mean()/y[ids!=gpu].mean() for gpu in devices] if len(devices)>1 else []
    return dict(case=c,ratio_all=raw,n_pairs=len(x),n_devices=len(devices),paired_ratio=same,
                min_pair=min(x/y),max_pair=max(x/y),leave_device_min=min(keep,default=None),
                leave_device_max=max(keep,default=None),PME_fraction_to_parity=1-1/raw)

def fft_decomposition():
    for i,case in enumerate(A[1:]):
        n=21480*8**i
        p,e=[R['amoeba_profile'][case][m] for m in ['PME','ESP']]
        def delta(k):
            return (p[k]-e[k])*1.e6/n
        part='fft_ms_per_evaluation'
        total='kernel_ms_per_evaluation'
        gap=delta(total)
        out=dict(case=case,atoms=n,kernel_gap_ns_atom=gap,fft_gap_ns_atom=delta(part),fft_fraction_of_gap=delta(part)/gap)
        for m,v in zip(('PME','ESP'),(p,e)):
            assert np.isclose(v[total],v[part]+v['other_ms_per_evaluation'])
            out[m+'_grid']=v['mesh']
            out[m+'_fft_ns_atom']=v[part]*1.e6/n
            out[m+'_other_ns_atom']=v['other_ms_per_evaluation']*1.e6/n
        yield out

def output_changes():
    """Bound a difference of two full outputs from their two distances to a common vector."""
    rows=[v for v in read('scan_frames') if v['study']=='solver']
    for c in ('A-21k','L1'):
        for m in ('PME','ESP'):
            for frame in range(15,20):
                seen={float(v['mutual_tol']):v for v in rows if (v['case'],v['method'],v['frame'])==(c,m,str(frame))}
                a,b=seen[1e-4],seen[1e-6]
                assert all(a[k]==b[k] for k in ['grid','alpha_inv_nm','ewald_input']+[k+'_ref_rms' for k in MET])
                item=dict(case=c,method=m,frame=frame)
                for k,name in zip(MET,('force','dipole')):
                    x,y=float(a[k]),float(b[k])
                    item[name+'_lower']=abs(x-y)/(1+.5*(x+y))
                    item[name+'_upper']=(x+y)/(1-.5*(x+y))
                yield item

def anchor_times():
    """Scale each run by its own 147^3 PME control in the same job and block."""
    for method,key,t,z in sweep():
        case='A-21k' if method=='PME' or key=='60' else 'A-21k-N'+key
        timed=records(case,'PME@'+key if method=='PME' else 'ESP')
        baseline=records(case,'PME@1e-05' if method=='PME' else 'PME')
        assert timed.keys()==baseline.keys() and len(timed)==t['n']
        for (run,device),time in sorted(timed.items()):
            control=baseline[run,device]
            yield dict(method=method,setting=key,run=run,device=device,ms=time,
                       control147_ms=control,relative_time=time/control)

def anchored_choices(tau):
    times=list(anchor_times())
    for test,metrics in [('force',MET[:1]),('joint',MET)]:
        selected=[]
        for m in ['PME','ESP']:
            selected.append(min((np.mean([v['relative_time'] for v in times if
                      (v['method'],v['setting'])==(m,s)]),s)
                for arm,s,t,z in sweep() if arm==m and max(z[k] for k in metrics)<=tau))
        (p,pm),(e,en)=selected
        yield dict(target=tau,test=test,PME_input=pm,ESP_grid=en,relative_PME=p,relative_ESP=e,ratio=p/e)

def omissions(target=1e-4):
    """Delete one timing per setting and reselect the minimum separately.
    Extreme minima across all deletion choices, with scan blocks shared by PME tolerances.
    """
    for label,metrics in [('force',MET[:1]),('joint',MET)]:
        endpoints=[]
        for m in ('PME','ESP'):
            lo=[];hi=[]
            for arm,key,t,z in sweep():
                if arm!=m or max(z[q] for q in metrics)>target: continue
                case='A-21k' if arm=='PME' or key=='60' else 'A-21k-N'+key
                times=records(case,'PME@'+key if arm=='PME' else 'ESP')
                v=np.array([times[k] for k in sorted(times)])
                remeans=(v.sum()-v)/(len(v)-1)
                lo.append(min(remeans));hi.append(max(remeans))
            endpoints.append((min(lo),min(hi)))
        (a,b),(c,d)=endpoints
        yield dict(target=target,criterion=label,PME_min_ms=a,PME_max_ms=b,ESP_min_ms=c,ESP_max_ms=d,low=a/d,high=b/c)

def verify_global():
    meta=read('timing_metadata')
    assert len(meta)==len(RUN)==200
    assert sum(x['reused']=='True' for x in meta)==2
    assert sum(x['case']==A[-1] and x['reused']=='True' for x in meta)==2
    assert len({x['driver_sha256'] for x in meta if x['method']=='PME_0p7'})==1
    for r,v in zip(RUN,meta):
        assert all(r[k]==v[k] for k in ['case','method','run','device_id'])
        if v['method'] not in ('PME_0p7','PME_1p0'):
            assert (v['warmup'],v['steps'])==('1000','5000')
        if r['case'] not in H:
            assert v['precision']=='mixed'
            assert float(v['mutual_tol'])==(1e-5 if v['case'].startswith('L1') else 1e-6)
            assert float(v['dt_fs'])==(2 if v['case'].startswith('L1') else 1)
            assert float(v['vdw_rc_nm'])==1.2
    a=[z for z in meta if z['case'].startswith('A-21k')]
    assert len({(x['system_sha256'],x['state_sha256']) for x in a})==1
    assert len({x['state_sha256'] for x in meta if x['case'].startswith('L1')})==1
    rows=list(screen_data())
    assert len(rows)==125
    for metric in MET+['total_force']:
        for c in ('A-21k','L1'):
            for j in range(15,20):
                ref={x[metric+'_ref_rms'] for x in read('scan_frames') if x['case']==c and int(x['frame'])==j}
                assert len(ref)==1
    for m,key,meas,z in sweep():
        match=[x for x in rows if x['study']=='mesh' and x['method']==m and (x['ewald_input'] if m=='PME' else x['grid'])==key]
        assert len(match)==5
        case='A-21k' if m=='PME' or key=='60' else 'A-21k-N'+key
        timed=[x for x in a if (x['case'],x['method'])==(case,'PME@'+key if m=='PME' else 'ESP')]
        assert len(timed)==meas['n'] and len({x['grid'] for x in match+timed})==1
        for q in MET+['total_force']:
            np.testing.assert_allclose(max(x[q] for x in match),z[q],rtol=1e-10,atol=0)
        for q in MET:
            if z[q]<=1e-4: assert max(x[q+'_hi'] for x in match)<1e-4
            else: assert max(x[q+'_lo'] for x in match)>1e-4
    for s in read('response_c5'):
        match=[x for x in rows if x['study']=='solver' and all(x[k]==s[k] for k in ('method','case')) and float(x['mutual_tol'])==float(s['mutual_epsilon'])]
        assert len(match)==5
        for q,key in zip(MET,['affected_force_rrms','induced_dipole_rrms']):
            np.testing.assert_allclose(max(x[q] for x in match),float(s[key]),rtol=1e-10,atol=0)
            if q==MET[1] and float(s['mutual_epsilon'])==1e-4:
                assert min(x[q+'_lo'] for x in match)>1e-4
            else:
                assert max(x[q+'_hi'] for x in match)<1e-4
    for c in A+H+['L1','L1-pme0.9','L1-c0.9']:
        j=matched_results(c)
        print(c,'paired',j['n_pairs'],'devices',j['n_devices'],'leave-device range',j['leave_device_min'],j['leave_device_max'])
    changes=list(output_changes())
    assert len(changes)==20
    assert max(v['force_upper'] for v in changes)<8.76e-5<8.86e-5<min(v['dipole_lower'] for v in changes)
    assert min(v['dipole_lower'] for v in changes if v['case']=='A-21k')>1.01e-4
    for target in (1e-4,1.33e-5):
        print('omissions',list(omissions(target)))
        for r,z in zip(anchored_choices(target),scan_choices(target)):
            assert (r['PME_input'],r['ESP_grid'])==z[2:4]
            print('controlled timing',r)
    print('FFT fraction of gap',[x['fft_fraction_of_gap'] for x in fft_decomposition()])
    for x in fft_decomposition():assert 0<x['fft_fraction_of_gap']<1

def control_data():
    controls=json.loads((DIR/'assignment_control.json').read_text())['points']
    ref=controls['c5-spline8']
    for name,c in controls.items():
        s=c['settings']
        assert s['electrostatic_grid']==[60]*3 and c['vdw']==ref['vdw']
        assert s['scalar_smoothness']==s['P_charge']==5
        assert s['c_s']==14.471 and s['cutoff_nm']==.9 and s['q_cut']==18
        if 'spline8' in name: assert s['spline_fingerprint']==ref['settings']['spline_fingerprint']
        for i,row in enumerate(c['frames']):
            assert row['frame']==i+15
            yield dict(variant=name,frame=i+15,window_order=s['window_endpoint_order'],
                degree=s['window_degree'],subcells=s['subcells'],combined_rrms=row['force_rrms'],
                dipole_rrms=row['induced_dipole_rrms'],single_ms_per_step=c['ms_per_step'])
def check_decisions():
    c=list(control_data())
    assert len(c)==15
    peak=np.array([[max(v[k] for v in c[i:i+5]) for k in ('combined_rrms','dipole_rrms')] for i in (0,5,10)])
    assert np.max(abs(peak*1e5-[[5.396,1.863],[5.491,2.338],[5.491,2.338]]))<.00051
    assert abs(peak[1,1]-peak[2,1])<4e-9
    assert round(100*(peak[1,1]/peak[0,1]-1),1)==25.5
    def rows(g,m):
        r=[v for v in screen_data() if v['study']=='mesh' and v['grid']==str(g) and v['method']==m]
        assert len(r)==5
        return r
    hi=max(x[MET[0]+'_hi'] for x in rows(84,'PME'))
    lo=min(x[MET[1]+'_lo'] for x in rows(84,'PME'))
    assert hi<8.35e-5<1.10e-4<lo
    ub=max(x[k+'_hi'] for x in rows(80,'ESP') for k in MET)
    lb=max(x[k+'_lo'] for x in rows(147,'PME') for k in MET)
    assert ub<lb
    # Even under perturbation to the second reference, the winning settings pass
    # and there are no faster feasible candidates at either end of each interval.
    for lower,upper,best in [(1.323e-5,1.336e-5,[('1e-05','72'),('1e-05','80')]),
                             (8.35e-5,1.10e-4,[('0.0001','54'),('3e-05','54')])]:
        for index,keys in enumerate((MET[:1],MET)):
            for bound,tau in (('_hi',lower),('_lo',upper)):
                ok=[]
                for m,s,t,z in sweep():
                    data=[v for v in screen_data() if v['study']=='mesh' and v['method']==m
                          and v['grid' if m=='ESP' else 'ewald_input']==s]
                    assert len(data)==5
                    if max(v[k+bound] for k in keys for v in data)<=tau:ok.append((m,t['mean'],s))
                assert tuple(min((t,s) for method,t,s in ok if method==m)[1] for m in ('PME','ESP'))==best[index]
    p=json.loads((DIR/'fit_summary.json').read_text())['AMOEBA_window']['selected']['metrics']
    p=np.array(p['alias_power_per_ordered_rank_pair'])+np.array(p['omitted_power_per_ordered_rank_pair_q128'])
    np.testing.assert_allclose(100*p[[0,2],2]/p.sum(),[52.5444,.1121],rtol=0,atol=.0001)
    print('Reference change bounds',hi,lo,'joint error bounds for ESP 80 and PME 147',ub,lb)
def force_remainder():
    for r in read('scan_frames'):
        if r['study']!='mesh':continue
        a=float(r['total_force'])
        b=(float(r['affected_force'])*float(r['affected_force_ref_rms'])/float(r['total_force_ref_rms']))
        yield dict(method=r['method'],grid=r['grid'],frame=r['frame'],total=a,
                   multipole_over_total_reference=b,lower=abs(a-b),upper=a+b)

def leave_frames():
    """Common error interval that certifies the two choices using the refinement bounds."""
    raw=[r for r in screen_data() if r['study']=='mesh']
    for tau,force,joint in [(1e-4,(84,54),(112,54)),(1.33e-5,(147,72),(147,80))]:
        for omitted in [None,15,16,17,18,19]:
            quantities=[r for r in raw if int(r['frame'])!=omitted]
            lower,upper=0.,np.inf
            def time(n):
                choice,=[t['mean'] for m,s,t,v in sweep() if any(r['grid']==str(n) and r['method']==m
                     and r['ewald_input' if m=='PME' else 'grid']==s for r in quantities)]
                return choice
            for choice,keys in [(force,MET[:1]),(joint,MET)]:
                for method,grid in zip(['PME','ESP'],choice):
                    current=time(grid)
                    for n in sorted({int(v['grid']) for v in quantities if v['method']==method}):
                        z=[v for v in quantities if v['grid']==str(n) and v['method']==method]
                        assert len(z)==(5 if omitted is None else 4)
                        if n==grid:
                            lower=max(lower,max(v[k+'_hi'] for v in z for k in keys))
                        elif time(n)<current:
                            upper=min(upper,max(v[k+'_lo'] for v in z for k in keys))
            probe=84 if tau==1e-4 else 72
            rows=[v for v in quantities if v['grid']==str(probe)]
            yield dict(target=tau,omitted_frame=omitted or 'none',min_inclusive=lower,max_exclusive=upper,
                       decisions_certified=bool(lower<=tau<upper),
                       force_max_upper=max(v[MET[0]+'_hi'] for v in rows),
                       n_dipole_exclusions=sum(v[MET[1]+'_lo']>tau for v in rows),
                       n_initial_exclusions=sum(v[MET[1]]>tau for v in rows))
def verify_screen():
    from screen import select, catalog, METRICS
    breaks={q[k]['measured'] for q in catalog() for k in METRICS[:2]}
    assert len(breaks)==26
    for tau in sorted(breaks):
        for n,q in enumerate(scan_choices(tau),1):
            z=select(dict.fromkeys(METRICS[:n],tau))
            assert (q[-1]==z['time_ratio'] or
                    (q[-1] and z['time_ratio'] and math.isclose(q[-1],z['time_ratio'],rel_tol=1e-12)))
    for tau,expected in [(1e-4,[(84,54),(112,54),(112,54)]),
                         (1.33e-5,[(147,72),(147,80),(None,None)])]:
        for mode in ('measured','lower','upper'):
            for n,ans in enumerate(expected,1):
                z=select(dict.fromkeys(METRICS[:n],tau),mode)
                assert tuple(z[m]['N'] if z[m] else None for m in ('PME','ESP'))==ans
            z=select(dict(zip(METRICS,[tau,tau,1e-4])),mode)
            assert tuple(z[m]['N'] for m in ('PME','ESP'))==expected[1]
    subsets=list(leave_frames())
    assert len(subsets)==12
    assert [(v['target'],v['omitted_frame']) for v in subsets if not v['decisions_certified']]==[(1.33e-5,15)]
    assert all(v['n_initial_exclusions']==(5 if v['omitted_frame']=='none' else 4) for v in subsets)
    assert min(v['lower'] for v in force_remainder() if v['grid']=='256')>4.85e-5
    print('Verified direct selection from 65 frame records and all target breakpoints')
def main():
    import static_gaps
    static_gaps.check()
    verify_screen()
    check_decisions()
    from rigid_water import rigid
    rigid_rows=list(rigid())
    esp_rows=rigid_rows[:5]
    assert all(1.33e-4<x['molecular_force']<1.38e-4 and 5.8e-5<x['torque']<5.88e-5 for x in esp_rows)
    assert max(x['molecular_force'] for x in rigid_rows[5:])<1.51e-7
    assert all(.2419<x['phase_42']<.25 and -.0063<x['phase_90']<.0091 for x in esp_rows)
    assert all(abs(x[f'phase_{g}'])<.009 for x in rigid_rows[5:] for g in [42,90])
    x,o4,o5,c4,c5=cutoff_control()
    np.testing.assert_allclose([o4[-1],o5[-1],c4[-1],c5[-1]],[.015223408916,.073336020444,0,0],rtol=0,atol=2e-11)
    verify_global()
    check_hippo()
    import large_hippo
    large_hippo.verify()
    check_versions()
    check_profiles()
    check_pair_proxy()
    for c in list(R['amoeba_timing'])+H:
        for m in (['PME_0p7','PME_1p0','C5-hermite'] if c in H else ['PME','ESP']):
            meas=(R['hippo'][c]['timing'] if c in H else R['amoeba_timing'][c])[m]
            check_cost(c,m,meas)
        p,e=[records(c,m) for m in (['PME_0p7','C5-hermite'] if c in H else ['PME','ESP'])]
        pairs=sorted(p.keys() & e.keys())
        a=np.array([p[k] for k in pairs])
        b=np.array([e[k] for k in pairs])
        ratio=a.mean()/b.mean()
        # Delete one common run at a time. Ratio of means, not mean of ratios.
        loo=(a.sum()-a)/(b.sum()-b)
        se=np.std(loo)*np.sqrt(len(loo)-1)
        print(f'{c} matched {len(a)} ratio {ratio:.6f} jackknife SE {se:.6f} range {(a/b).min():.4f}-{(a/b).max():.4f}')
    for m,s,meas,v in sweep():
        if m=='PME': check_cost('A-21k',m+'@'+s,meas)
        print(m,s,meas['mean'],max(v[q] for q in MET)*1e4)
    fv=list(refinement())
    for c in ('L1','L1-c0.9'):
        for field in MET:
            v=[a for a in fv if a['method']=='ESP' and a['case']==c and a['group']=='protein' and a['metric']==field]
            print(c,field,'bounds',min(x['lower_bound'] for x in v),max(x['upper_bound'] for x in v))
            assert len(v)==5 and all(x['classification']==('fail' if c=='L1' else 'pass') for x in v)
    extras=read('other_frames')
    for c,m,s in set((x['case'],x['method'],x['setting']) for x in extras):
        q=[x for x in extras if (x['case'],x['method'],x['setting'])==(c,m,s)]
        ref=err(c,m) if c in H else R['pme_frontier']['errors'][c][s]
        assert len(q)==5
        for field in MET+['total_force']:
            np.testing.assert_allclose(max(float(x[field]) for x in q),ref[field],rtol=1e-7)
    for c in R['amoeba_static']:
        for m in ['ESP','PME']:
            for metric in MET+['total_force']:
                a=sub(c,m,metric)
                assert len(a)==5 and np.isclose(max(a),err(c,m)[metric],rtol=1e-9,atol=0)
            if c.startswith('L1'):
                for g in ['system','protein','water','ions']:
                    x=np.array([sub(c,m,q,g)*1e5 for q in MET])
                    print(c,m,g,x.max(axis=1).round(3),(x>10).sum(axis=1))
    for (arm,t,y,slope,fit),ref in zip(energy(),[.00057879814974]+[R['long_nve'][k]['drift_kJ_mol_ns_atom'] for k in ['A-21k C5','H-21k PME','H-21k C5']]):
        print(arm,slope)
        assert np.isclose(slope/1000,ref,rtol=1e-8,atol=1e-13)
    for case in ['A-21k','H-21k']:
        pairs=[x for x in read('diffusion_pairs_c5') if x['case']==case]
        diff=np.array([float(x['D_ESP_1e-5cm2_s'])-float(x['D_PME_1e-5cm2_s']) for x in pairs])
        print(case,'D differences',diff,diff_stats(diff))
    pairs=read('replica_pairs')
    assert {int(x['seed']) for x in pairs}==set(range(40)) and len(pairs)==40
    for key in ['skip20','full']:
        print(key,'14-7 drift',diff_stats([float(x['ESP_'+key])-float(x['PME_'+key]) for x in pairs]))
if __name__=='__main__': main()
