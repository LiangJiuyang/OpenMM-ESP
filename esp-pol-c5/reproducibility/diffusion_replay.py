"""Reconstruct Fig. 3f and Table S11 from the 20 saved oxygen MSD curves.

A column of diffusion_msd.csv recovers the corresponding unrounded
msd.csv in its original CSV representation. The saved curves already
include periodic unwrapping and subtraction of mean oxygen motion.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / 'source_data' / 'c5'


def curves():
    with (ROOT/'diffusion_msd.csv').open(newline='') as f:
        it = csv.reader(f)
        names = next(it)
        value = dict(zip(names, zip(*it)))
    assert len(value) == 22 and len(value['lag_ps']) == 2001
    return value


def fits():
    meta = json.loads((ROOT/'diffusion_msd.json').read_text())['files']
    series = curves()
    assert set(meta) == set(series)-{'lag_ps', 'n_origins'}
    t = np.array(series['lag_ps'], float)
    n = np.array(series['n_origins'], int)
    np.testing.assert_array_equal(n, 2001-np.arange(2001))
    np.testing.assert_allclose(t, np.arange(2001)*t[1], rtol=0, atol=1e-11)
    with (ROOT/'diffusion_pairs_c5.csv').open(newline='') as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 10
    for p in pairs:
        for method in ['PME', 'ESP']:
            name = f"{p['case']}_pair{p['pair']}_{method}"
            record = meta[name]
            ref = record['fit']
            # Rebuild the individual CRLF file before fitting to verify every digit.
            buf = io.StringIO(newline='')
            out = csv.writer(buf, lineterminator='\r\n')
            out.writerow(['lag_times_ps', 'msd_nm2', 'n_origins'])
            out.writerows(zip(series['lag_ps'], series[name], series['n_origins']))
            assert hashlib.sha256(buf.getvalue().encode()).hexdigest() == record['sha256']
            assert record['remove_drift'] is True
            assert (ref['start_ps'], ref['end_ps']) == (100., 500.)
            # The original fit tolerated a 1e-9 ps error on either end.
            keep = (t >= ref['start_ps']-1e-9) & (t <= ref['end_ps']+1e-9)
            np.testing.assert_array_equal(np.flatnonzero(keep), np.arange(100, 500))
            assert keep.sum() == ref['point_count'] == 400
            x = t[keep]
            y = np.array(series[name], float)[keep]
            dx = x-x.mean()
            slope = dx @ (y-y.mean()) / (dx @ dx)
            intercept = y.mean()-slope*x.mean()
            # D in 10^-9 m^2/s is numerically D in 10^-5 cm^2/s.
            D = slope*1000/6
            target = float(p[f'D_{method}_1e-5cm2_s'])
            np.testing.assert_allclose([slope, intercept, D, D],
                                       [ref['slope_nm2_ps'], ref['intercept_nm2'],
                                        record['D_cm2_s']*1.e5, target], rtol=0, atol=1e-12)
            yield dict(case=p['case'], pair=int(p['pair']), method=method,
                       start_index=100, last_index=499, n_lags=len(y),
                       slope_nm2_ps=slope, intercept_nm2=intercept, D_1e_9_m2_per_s=D,
                       stored_1e_9_m2_per_s=target, source_sha256=record['sha256'])


def paired_interval(x):
    """Mean ESP - PME and marginal 95% interval for one set of five paired runs."""
    d = np.asarray(x, dtype=float)
    if d.shape != (5,) or not np.all(np.isfinite(d)):
        raise ValueError("Expected five finite within-pair differences for one model")
    mean = d.mean()
    se = d.std(ddof=1) / np.sqrt(len(d))
    # Student t with four degrees of freedom, quantile at 0.975.
    critical = 2.7764451051977987
    width = critical * se
    return dict(n_pairs=len(d), df=len(d)-1, mean=mean, paired_SE=se,
                t975=critical, lower95=mean-width, upper95=mean+width)


def uncertainty():
    with (ROOT/'diffusion_pairs_c5.csv').open(newline='') as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 10
    for c in ['A-21k','H-21k']:
        group = sorted((r for r in pairs if r['case']==c), key=lambda r:int(r['pair']))
        assert [int(r['pair']) for r in group] == list(range(5))
        diff = [1000*(float(r['D_ESP_1e-5cm2_s'])-float(r['D_PME_1e-5cm2_s'])) for r in group]
        omitted = {f'mean_omit_{i}':np.delete(diff,i).mean() for i in range(5)}
        yield dict(case=c,unit='1e-12 m^2/s',**paired_interval(diff),**omitted)


def check():
    rows = list(fits())
    assert len({(r['case'], r['pair'], r['method']) for r in rows}) == 20
    for c in ['A-21k', 'H-21k']:
        data = {(r['pair'], r['method']):r['D_1e_9_m2_per_s'] for r in rows if r['case'] == c}
        delta = np.array([data[i,'ESP']-data[i,'PME'] for i in range(5)])
        pct = np.array([100*delta[i]/data[i,'PME'] for i in range(5)])
        def estimate(d):
            return d.mean(), d.std(ddof=1)/np.sqrt(5)
        print(c, 'mean difference and paired SE in 1e-12 m2/s', *estimate(delta*1000))
        print(c, 'relative differences, mean percent and paired SE', *estimate(pct))
        ref = next(r for r in uncertainty() if r['case']==c)
        np.testing.assert_allclose([ref['mean'],ref['paired_SE']],estimate(delta*1000),rtol=0,atol=1e-9)
        print(c, 'marginal 95% paired t interval', ref['lower95'],ref['upper95'])
    print('Maximum absolute difference from archived D in 1e-9 m2/s',
          max(abs(r['D_1e_9_m2_per_s']-r['stored_1e_9_m2_per_s']) for r in rows))


if __name__ == '__main__':
    check()
