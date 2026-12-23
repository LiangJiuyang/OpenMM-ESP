"""Signed energy slopes at a common duration in Fig. S11. No dynamic simulations."""
from zipfile import ZipFile
import hashlib
import io
import json
import xml.etree.ElementTree as ET
import numpy as np
from audit_c5 import DIR,energy
from energy_windows import fits
from paired_energy import collect


def compare():
    seeds=collect()[0]
    for arm,t,y,full,_ in energy():
        case=arm[0]+'-21k'
        method=arm[2:]
        windows=next(d for k,d in fits(t,y) if k==2)
        assert len(windows)==48001
        short=[r for r in seeds if r['case']==case]
        assert len(short)==5
        est=np.array([r[method+'_whole'] for r in short])
        local=np.array([r[method+'_separate_intercepts'] for r in short])
        yield dict(case=case,method=method,n_windows=len(windows),long_50ns=full,
                   lo_window=windows.min(),hi_window=windows.max(),start_lo_ps=int(windows.argmin()),
                   start_hi_ps=int(windows.argmax()),lo_run=est.min(),hi_run=est.max(),
                   lo_segment_fit=local.min(),hi_segment_fit=local.max(),
                   above_window_max=int(sum(est>windows.max())),below_window_min=int(sum(est<windows.min())),
                   **{f"pair_{r['pair']}":v for r,v in zip(short,est)})


def quarter_ns():
    """250 ps fits with both endpoints. Adjacent intervals share elapsed endpoints.
    Long inputs are J/mol/atom relative to t=0. Each short part keeps its own restart sample.
    """
    short=collect()[2]
    for arm,t,y,_,_ in energy():
        case,method=arm[0]+'-21k',arm[2:]
        np.testing.assert_allclose(np.diff(t),.001,rtol=1e-9)
        dt=t[:251]-t[125]
        for i in range(200):
            v=y[250*i:250*i+251]
            rate=float((dt@(v-v.mean()))/(dt@dt))
            yield dict(case=case,method=method,series='50 ns',pair=None,segment=i,
                       start_ps=250*i,slope=rate,positive=int(rate>0))
        rows=[r for r in short if (r['case'],r['method'])==(case,method)]
        assert len(rows)==40
        for r in rows:
            rate=r['segment_slope']
            yield dict(case=case,method=method,series='2 ns',pair=r['pair'],segment=r['segment'],
                       start_ps=250*r['segment'],slope=rate,positive=int(rate>0))


def signs(records):
    for model in ['A-21k','H-21k']:
        for method in ['PME','ESP']:
            for series in ['50 ns','2 ns']:
                v=np.array([r['slope'] for r in records if (r['case'],r['method'],r['series'])==(model,method,series)])
                assert len(v)==(200 if series=='50 ns' else 40) and np.all(np.isfinite(v))
                yield dict(case=model,method=method,series=series,segments=len(v),
                           positive=int(sum(v>0)),zero=int(sum(v==0)),negative=int(sum(v<0)),
                           min_slope=v.min(),max_slope=v.max())


def initial_parts(records):
    """Compare each first 250 ps observation with every window of equal duration.
    This check precedes the first production restart for each short run.
    """
    x=np.arange(-125,126)/1000
    for arm,t,y,_,_ in energy():
        model,method=arm[0]+'-21k',arm[2:]
        assert len(y)==50001
        rates=np.correlate(y,x,mode='valid')/(x@x)
        assert len(rates)==49751
        lo,hi=int(rates.argmin()),int(rates.argmax())
        for start in [lo,hi]:
            test=np.polyfit(t[start:start+251],y[start:start+251],1)[0]
            np.testing.assert_allclose(test,rates[start],atol=1.e-10,rtol=0)
        first=[r for r in records if (r['case'],r['method'],r['series'],r['segment'])==(model,method,'2 ns',0)]
        assert sorted(r['pair'] for r in first)==list(range(5))
        for r in first:
            v=r['slope']
            yield dict(case=model,method=method,pair=r['pair'],first_250ps=v,
                       long_min=rates[lo],long_max=rates[hi],
                       min_start_ps=lo,max_start_ps=hi,windows=len(rates),
                       above=bool(v>rates[hi]),below=bool(v<rates[lo]))


def protocol():
    sha=lambda data:hashlib.sha256(data).hexdigest()
    with ZipFile(DIR/'hippo_nve_protocol.zip') as z:
        d=json.loads(z.read('protocol.json'))
        raw=z.read('energies.csv')
        assert sha(raw)==d['components_sha256']
        components=np.genfromtxt(io.BytesIO(raw),delimiter=',',names=True)
    state=(DIR/'h21_static'/'state.xml').read_bytes()
    assert sha(state)==d['initial_state_sha256']
    assert sha((DIR/'h21_static'/'system.xml').read_bytes())==d['system_sha256']
    vec=[[float(el.get(i)) for i in 'xyz'] for el in ET.fromstring(state).find('PeriodicBoxVectors')]
    volume=abs(np.linalg.det(vec))
    assert d['dof']==42960 and d['constraints']==d['n_atoms']==21480
    assert d['PME_initial_integrator']['constraint_tolerance']==1.e-8
    digests=json.loads((DIR/'record_sha256.json').read_text())
    for x in d['source_files']:
        assert x['energy_sha256']==digests[x['energy']]
    for key in ('ESP_readback','PME_extension'):
        a=d[key]
        assert a['dt_fs']==1 and a['precision']=='mixed' and a['cutoff_nm']==.7
    assert d['PME_extension_restore']['source']=='native_checkpoint'
    assert [r['step'] for r in d['ESP_resume'] if r['source']=='native_checkpoint']==[20000000,27600000]
    long=np.genfromtxt(DIR/'nve_1ps.csv.gz',delimiter=',',names=True)
    np.testing.assert_array_equal(components['time_ps'],long['time_ps'])
    with ZipFile(DIR/'diffusion_nve_parts.zip') as z:
        info=json.loads(z.read('manifest.json'))
    with ZipFile(DIR/'diffusion_temperature.zip') as z:
        for method in ['PME','ESP']:
            a=d['ESP_readback' if method=='ESP' else 'PME_extension']
            ek=components[method+'_kinetic']
            np.testing.assert_array_equal(ek+components[method+'_potential'],long['H_'+method])
            t=2*ek/(.00831446261815324*d['dof'])
            yield dict(series='50 ns',method=method,seed=None,obs=len(t),volume_nm3=volume,mean_K=t.mean(),
                       grid=a['coulomb_mesh'][0],dispersion=a['dispersion_mesh'][0],dt_fs=a['dt_fs'],
                       constraints=d['constraints'],state=d['initial_state_sha256'])
            for i in range(5):
                key=f'H-21k_pair{i}_{method}'
                s=np.genfromtxt(io.BytesIO(z.read(key+'.csv')),delimiter=',',names=True)
                parts=info[key]['parts']
                for r in parts:
                    assert r['xml_sha256']==d['system_sha256']
                    assert r['mesh']['electrostatics']['grid']==a['coulomb_mesh']
                    assert r['mesh']['dispersion']['grid']==a['dispersion_mesh']
                    assert r['constraints']==d['constraints'] and r['integrator']['constraint_tolerance']==1.e-8
                    if method=='ESP':assert r['libraries']['libOpenMMAmoebaCUDA.so']==d['ESP_plugin']
                assert np.ptp(s['volume_nm3'])<1.e-8 and len(s)==2001
                np.testing.assert_allclose(2*s['kinetic_energy_kJ_mol']/(.00831446261815324*d['dof']),s['temperature_K'],rtol=1e-7)
                yield dict(series='2 ns',method=method,seed=9200+i,obs=len(s),volume_nm3=s['volume_nm3'].mean(),
                           mean_K=s['temperature_K'].mean(),grid=a['coulomb_mesh'][0],dispersion=a['dispersion_mesh'][0],
                           dt_fs=parts[0]['integrator']['dt_fs'],constraints=parts[0]['constraints'],state=parts[0]['source'])


if __name__=='__main__':
    for r in compare():
        print(r['case'],r['method'],*[r[k] for k in ['lo_window','hi_window','lo_run','hi_run','above_window_max']])
    seg=list(quarter_ns())
    for r in signs(seg):print(r)
    for r in initial_parts(seg):print(r)
    for r in protocol():print(r['series'],r['method'],r['seed'],r['volume_nm3'],r['mean_K'])
