"""Rebuild Supplementary Table S9 from six stored 100 ps energy traces."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import csv
import io
import json
import numpy as np

D = Path(__file__).resolve().parent / 'source_data'
UNITS = 'drift_kJ_mol_ns_atom'


def short_fits():
    with (D / 'nve_drift.csv').open() as f:
        legacy = {v['case']:float(v[UNITS]) for v in csv.DictReader(f) if v['method']=='PME' and float(v['duration_ps'])==100 and v['case'] in ('A-21k','L1')}
    with (D / 'hippo_p5' / 'short_nve_energy.csv').open() as f:
        earlier = [v for v in csv.DictReader(f) if v['variant']=='PME_0p7']
    summary = json.loads((D/'c5'/'c5_results.json').read_text())
    provenance = json.loads((D/'provenance.json').read_text())['source_documents']
    with ZipFile(D/'c5'/'short_nve.zip') as z:
        rows = json.loads(z.read('manifest.json'))
        assert len(rows)==6 and len(z.namelist())==7
        for case in ['A-21k','H-21k','L1']:
            runs = [r for r in rows if r['case']==case]
            assert [r['method'] for r in runs]==['PME','ESP']
            for k in ['start_sha256','system_sha256']:
                assert runs[0][k]==runs[1][k] and len(runs[0][k])==64
            if case=='H-21k':
                assert runs[0]['state_path']==runs[1]['state_path']
                assert all(r['constraint_tolerance']==1e-8 and r['projection'] for r in runs)
            atoms = 34255 if case=='L1' else 21480
            for r in runs:
                method = r['method']
                blob = z.read(r['file'])
                assert sha256(blob).hexdigest()==r['sha256']
                arr = np.loadtxt(io.BytesIO(blob), delimiter=',', skiprows=1)
                t, u, k, e = arr.T if case=='H-21k' else arr[:,1:5].T
                assert len(t)==(501 if case=='L1' else 1001)
                assert len(t)==r['steps']//100+1 and r['duration_ps']==100
                np.testing.assert_allclose(t,np.linspace(0,100,len(t)),rtol=0,atol=2e-8)
                np.testing.assert_allclose(u+k,e,rtol=1e-12)
                centred = t-t.mean()
                slope = 1000*np.dot(centred,e-e.mean())/(atoms*np.dot(centred,centred))
                np.testing.assert_allclose(slope,r['reported_kJ_mol_ns_atom'],rtol=0,atol=2e-13)
                if case=='H-21k':
                    if method=='PME':
                        assert len(earlier)==len(t) and all(v['source']==r['source'] for v in earlier)
                        np.testing.assert_allclose(t,[float(v['time_ps']) for v in earlier],rtol=0,atol=1e-12)
                        np.testing.assert_allclose((e-e[0])/atoms,[float(v['delta_energy_kJ_mol_atom']) for v in earlier],rtol=0,atol=1.e-13)
                        with (D/'hippo_p5'/'short_nve_statistics.csv').open() as f:
                            v, = [s for s in csv.DictReader(f) if s['variant']=='PME_0p7']
                        target = float(v[UNITS])
                    else:
                        obs = summary['hippo']['H-21k']['package']['nve']
                        assert r['sha256']==obs['analysis']['energy_sha256']
                        target = 1000*obs['energy_slope_per_atom_kJ_mol_ps']
                elif method=='PME':
                    assert r['result_sha256']==provenance[{'A-21k':'s048','L1':'s052'}[case]]['sha256']
                    target = legacy[case]
                else:
                    target = summary['nve100'][case][UNITS]
                np.testing.assert_allclose(slope,target,rtol=0,atol=2e-13)
                if method=='PME':
                    baseline = slope
                yield dict(case=case,method=method,atoms=atoms,samples=len(t),sample_ps=100/(len(t)-1),
                           initial_kinetic_kJ_mol=k[0],drift_kJ_mol_ns_atom=slope,
                           ESP_minus_PME_kJ_mol_ns_atom=None if method=='PME' else slope-baseline,
                           drift_J_mol_ns_atom=1000*slope, job=r['job'],source=r['source'],sha256=r['sha256'],
                           start_sha256=r['start_sha256'],system_sha256=r['system_sha256'])


if __name__=='__main__':
    for v in short_fits():
        print(v['case'], v['method'], v['samples'], v[UNITS], v['ESP_minus_PME_kJ_mol_ns_atom'])
