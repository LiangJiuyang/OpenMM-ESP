"""Recompute Table S8 from both preparations and compare equal 2 ns intervals of Fig. 3.

All slopes below use J per mol per ns per atom. A block shares its last sample
with the following block. The 25 comparisons summarize two trajectories per
model, without assigning independent sampling errors to their blocks.
"""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import json
import numpy as np
from audit_c5 import DIR, R, energy


def line(x, y):
    xc = x - x.mean()
    slope = xc @ (y - y.mean()) / (xc @ xc)
    intercept = y.mean() - slope * x.mean()
    rms = np.sqrt(np.mean((y - slope * x - intercept)**2))
    return slope, intercept, rms


def preparation():
    """Trace both long A-21k simulations to the same pre-equilibration PME NPT endpoint."""
    r=json.loads((DIR/'a21_nve_preparation.json').read_text())
    p,e,h=r['PME'],r['ESP'],r['preparation']
    with ZipFile(DIR/'npt_endpoint_nve.zip') as z:
        old=json.loads(z.read('manifest.json'))
        a,c=[next(w for w in old if w['arm']==k) for k in ['A_PME','A_ESP']]
        observed=np.loadtxt(BytesIO(z.read(a['file'])),delimiter=',',skiprows=1)
    assert a['nve_job']==str(p['job'])==str(h['parent_job'])
    assert a['nve_result_sha256']==p['result_sha256']==h['PME_result_sha256']
    assert p['system']==a['system_sha256']==h['system']
    assert e['manifest_sha256']==h['sha256'] and not p['velocities_redrawn']
    assert p['state']==h['state']==a['npt_final']==a['nve_source']!=c['nve_source']
    assert p['mapping']==e['mapping'] and h['common_box_nm']==p['mapping']['target_box_nm']
    assert e['completed_steps']==e['total_steps']==50100000 and e['grid']==[60]*3
    assert p['equil_steps']==e['equil_steps']==100000
    assert e['energy_sha256']==json.loads((DIR/'record_sha256.json').read_text())[e['energy_record']]
    volume=abs(np.linalg.det(h['common_box_nm']))
    np.testing.assert_allclose(volume,observed[:,2],rtol=0,atol=1.e-8)
    assert any('context.setVelocities(source.getVelocities())' in v for v in r['sources'][1]['lines'].values())
    for method,v in [('PME',p),('ESP',e)]:
        yield dict(method=method,source='PME NPT endpoint',state_sha256=p['state'] if method=='PME' else h['state'],
                   equil_ps=v['equil_steps']/1000,volume_nm3=volume,edge_nm=h['common_box_nm'][0][0],
                   basis='initial 2 ns' if method=='PME' else '50 ns record',record=v['record'],
                   result_sha256=v['result_sha256'],preparation_sha256=v.get('manifest_sha256'))


def endpoints():
    fits, joins = [], []
    long = {key:y[:2001] for key, _, y, _, _ in energy()}
    with ZipFile(DIR / 'npt_endpoint_nve.zip') as archive:
        runs = json.loads(archive.read('manifest.json'))
        assert [v['arm'] for v in runs] == ['A_PME','A_ESP','H_PME','H_ESP']
        assert len(archive.namelist()) == 5
        for r in runs:
            key = r['arm']
            method = r['method']
            assert key == r['case'][0] + '_' + method
            assert r['npt_final'] == r['nve_source'] and not r['draw_velocities']
            assert r['equil_ps'] == 100 and r['samples'] == 2001
            data = archive.read(r['file'])
            assert sha256(data).hexdigest() == r['sha256']
            step, ps, vol, _, temp, potential, kinetic = np.loadtxt(
                BytesIO(data), delimiter=',', skiprows=1, unpack=True)
            np.testing.assert_array_equal(step, np.arange(100000, 2100001, 1000))
            x = (step - step[0]) * 1e-6
            np.testing.assert_allclose(ps, step * 1e-3, atol=5e-8, rtol=0)
            assert np.ptp(vol) < 1e-8
            total = potential + kinetic
            y = total - total[0]
            slope, intercept, rms = line(x, y)
            d = R[key[0].lower() + '21_segments']['NVE']['drift_' + method]
            np.testing.assert_allclose([slope / 21480, intercept / 21480, rms, y[-1]],
                [d['drift_kJ_mol_ns_atom'], d['intercept_minus_first_kJ_mol_atom'],
                 d['detrended_rms_kJ_mol'], d['endpoint_change_kJ_mol']], atol=2e-9, rtol=0)
            prefix = np.allclose(y / 21.48, long[key], atol=1e-8, rtol=0)
            assert prefix == (key == 'A_PME')

            # Merged series keep the preceding endpoint. As a sensitivity check,
            # replace each repeated time by the reading just after the restart.
            alternate = total.copy()
            pieces = r['parts']
            assert len(pieces) == (8 if method == 'ESP' else 0)
            previous = r['nve_source']
            for j, piece in enumerate(pieces):
                assert piece['index'] == j and piece['source_state'] == previous
                previous = piece['final_state']
                row = np.array(piece['first_row'].split(','), dtype=float)
                if not j:
                    assert row[0] == step[0] and row[-2]+row[-1] == total[0]
                    continue
                ix = 250 * j
                assert row[0] == 0 and row[1] == 0
                alternate[ix] = row[-2] + row[-1]
                joins.append(dict(arm=key, time_ps=ix, job=piece['job'],
                                  prior_kJ_mol=total[ix], restart_kJ_mol=alternate[ix],
                                  difference_kJ_mol=alternate[ix]-total[ix]))
            if pieces:
                assert previous == r['nve_final']
            drift = slope / 21.48
            changed = line(x, alternate - alternate[0])[0] / 21.48
            assert abs(changed-drift) < 5e-6
            fits.append(dict(arm=key, npt_job=r['npt_job'], nve_job=r['nve_job'],
                             samples=len(y), mean_K=temp.mean(), volume_nm3=vol.mean(),
                             slope_J_mol_ns_atom=drift, rms_cell_kJ_mol=rms,
                             prefix_50ns=prefix, restarts=max(0,len(pieces)-1),
                             alternate_slope=changed if pieces else None, sha256=r['sha256']))
    for i in [0,2]:
        assert runs[i]['system_sha256'] == runs[i+1]['system_sha256']
        assert runs[i]['nve_source'] != runs[i+1]['nve_source']
        assert abs(fits[i]['volume_nm3'] - fits[i+1]['volume_nm3']) < 1e-8
    return fits, joins


def blocks():
    traces = {a:(t,y) for a,t,y,_,_ in energy()}
    for k in ['A','H']:
        for left in range(0,50000,2000):
            region = slice(left,left+2001)
            a,b = [line(t[region], y[region])[0]
                   for t,y in (traces[k+'_PME'],traces[k+'_ESP'])]
            yield dict(model=k+'-21k', start_ns=left/1000, end_ns=left/1000+2,
                       PME=a, ESP=b, abs_ESP_minus_abs_PME=abs(b)-abs(a),
                       ESP_greater_absolute=bool(abs(b)>abs(a)))


if __name__ == '__main__':
    for start in preparation():print(start['method'],start['state_sha256'],start['edge_nm'])
    results, joins = endpoints()
    windows = list(blocks())
    assert len(joins)==14 and len(windows)==50
    for q in results:
        print(q['arm'],q['nve_job'],q['slope_J_mol_ns_atom'],q['alternate_slope'])
    for key, expected in [('A-21k',14),('H-21k',3)]:
        count = sum(r['ESP_greater_absolute'] for r in windows if r['model']==key)
        assert count == expected
        print(key, count, 'of 25 intervals with larger absolute drift for ESP')
