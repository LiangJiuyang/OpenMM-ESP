"""Offline temperature checks for Fig. 3f and Table S11, and descriptive drift statistics in Note S8."""
import hashlib
import io
import json
from zipfile import ZipFile
import numpy as np
from audit_c5 import DIR
from diffusion_replay import fits
from endpoint_energy import blocks


def temperatures():
    msd = json.loads((DIR / 'diffusion_msd.json').read_text())['files']
    with ZipFile(DIR / 'diffusion_temperature.zip') as z:
        meta = json.loads(z.read('manifest.json'))
        assert set(meta) == set(msd) and len(meta) == 20
        for case,first in [('A-21k',9100),('H-21k',9200)]:
            for i in range(5):
                result = dict(case=case,pair=i,prep_seed=first+i)
                shared, volume = set(), []
                for m in ('PME','ESP'):
                    k = f'{case}_pair{i}_{m}'
                    r = meta[k]
                    assert (r['case'],r['pair'],r['method'],r['seed']) == (case,i,m,first+i)
                    assert r['msd_sha256'] == msd[k]['sha256']
                    assert msd[k]['path'] == r['directory']+'/'+m+'_analysis/msd.csv'
                    assert r['nve_result_sha256'] == r['analysis_nve_sha256']
                    assert r['nvt_terminal'] == r['nve_source']
                    shared.add((r['nvt_job'],r['nvt_terminal'],r['nvt_result_sha256']))
                    raw = z.read(k+'.csv')
                    assert hashlib.sha256(raw).hexdigest() == r['samples_sha256'] == r['analysis_samples_sha256']
                    a = np.genfromtxt(io.BytesIO(raw),delimiter=',',names=True)
                    np.testing.assert_array_equal(a['step'],np.arange(100000,2100001,1000))
                    np.testing.assert_allclose(a['time_ps'],a['step']/1000,atol=5e-8,rtol=0)
                    v = a['volume_nm3']
                    assert np.ptp(v) < 1e-8
                    volume.append(v.mean())
                    mean = a['temperature_K'].mean()
                    np.testing.assert_allclose(mean,r['stored_mean_K'],atol=1e-10,rtol=0)
                    result[m+'_mean_K'] = mean
                    result[m+'_NVE_record_job'] = r['nve_record_job']
                assert len(shared)==1 and abs(volume[0]-volume[1])<1e-8
                result['NVT_job'],result['shared_state_sha256'],_ = shared.pop()
                yield dict(**result,volume_nm3=volume[0],samples_per_method=2001,
                           ESP_minus_PME_K=result['ESP_mean_K']-result['PME_mean_K'])


def spread():
    records = list(fits())
    for model in ['A-21k','H-21k']:
        for method in ['PME','ESP']:
            ds = np.array([r['D_1e_9_m2_per_s'] for r in records if r['case']==model and r['method']==method])
            assert len(ds)==5
            yield dict(case=model,method=method,n_pairs=5,min_D=ds.min(),max_D=ds.max(),mean_D=ds.mean(),
                       relative_range_pct=100*np.ptp(ds)/ds.mean(),CV_pct=100*ds.std(ddof=1)/ds.mean())


def drift_stats():
    rows = list(blocks())
    for k in ['A-21k','H-21k']:
        # Convert J to multiples of 1e-5 kJ. Use the signed ESP - PME slope.
        p,e = (100*np.array([x[m] for x in rows if x['model']==k]) for m in ('PME','ESP'))
        assert len(p)==len(e)==25
        for label,d in [('PME',p),('ESP',e),('ESP minus PME',e-p)]:
            # This describes the distribution of segment slopes, with no independence assumption.
            yield dict(case=k,series=label,blocks=25,unit='1e-5 kJ/mol/ns/atom',mean=d.mean(),
                       sample_SD=d.std(ddof=1),lag_one_Pearson=np.corrcoef(d[:-1],d[1:])[0,1])


if __name__ == '__main__':
    pairs = list(temperatures())
    for m in ('A-21k','H-21k'):
        v = [r['ESP_minus_PME_K'] for r in pairs if r['case']==m]
        print(m, 'within-pair temperature differences in K', min(v), max(v))
    print('Relative D ranges in percent', [r['relative_range_pct'] for r in spread()])
    for r in drift_stats():
        print(r['case'],r['series'],r['mean'],r['sample_SD'],r['lag_one_Pearson'])
