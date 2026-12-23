"""Audit existing L1 temperature series and paired A-21k energy records.

The scheduler history, file timestamps and selected run metadata were
transcribed from the archive. They do not identify an exact failure step.
"""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import csv
import io
import json
import numpy as np

DATA = Path(__file__).resolve().parent / 'source_data' / 'c5'
META = json.loads((DATA / 'trajectory_records.json').read_text())


def read(archive, r, steps_per_ps):
    data = archive.read(r['file'])
    assert sha256(data).hexdigest() == r['energy_sha256']
    columns = b'step,time_ps,potential_energy_kJ_mol,kinetic_energy_kJ_mol'
    if steps_per_ps == 500:
        columns += b',temperature_K'
    assert data.splitlines()[0] == columns
    a = np.loadtxt(io.BytesIO(data), delimiter=',', skiprows=1)
    assert len(a) == r['committed_rows'] and np.isfinite(a).all()
    assert a[-1, 0] == r['completed_steps']
    np.testing.assert_array_equal(a[:, 0], np.arange(len(a))*steps_per_ps)
    np.testing.assert_allclose(a[:, 1], np.arange(len(a)), rtol=0, atol=2e-6)
    return a


def l1():
    jobs = {j['job']: j for j in META['jobs']}
    assert [j for j in jobs if jobs[j]['nan_message']] == [7654719]
    for job, method, rep, constrained in [(7654719,'ESP',1,False),(7663554,'ESP',1,True),
                                          (7654079,'PME',2,False),(7663555,'PME',2,True)]:
        x = jobs[job]
        assert (x['method'], x['replica'], x['restricted']) == (method, rep, constrained)
    chunks = META['segments']
    assert [t for c in chunks for t in c['time_ps']] == list(range(810,1601,10))
    old, new = [c['mtime'][:19].replace(' ', 'T') for c in chunks[1:3]]
    starts = [j['start'] for j in META['history'] if j['job'] == 7663554]
    assert old < jobs[7654719]['start_last'] < jobs[7654719]['end_last'] < min(starts) < new
    with (DATA/'l1_protein_c5.csv').open() as f:
        protein = list(csv.DictReader(f))
    assert len(protein) == 6 * 2001
    seen = set()
    with ZipFile(DATA/'trajectory_energy.zip') as archive:
        for r in META['L1']:
            a = read(archive, r, 500)
            T = a[:,4]
            key = r['method'], r['replica']
            assert r['degrees_of_freedom'] == 102762
            np.testing.assert_allclose(T, 2*a[:,3]/(102762*0.00831446261815324), rtol=1e-12)
            retained = r['retained']
            report = [None] * 4
            if retained:
                assert key not in seen and r['status']=='completed' and len(T)==20001
                seen.add(key)
                rows = [x for x in protein if (x['method'], x['replica']) == (key[0], 'replica'+str(key[1]))]
                np.testing.assert_allclose([float(x['time_ns']) for x in rows], np.arange(2001)/100)
                report = [float(T[5000:].mean())] + [float(np.mean([float(x[k]) for x in rows[500:]]))
                              for k in ['rmsd_nm','rg_nm','native_contact_fraction_Q']]
            else:
                assert key == ('PME',2) and len(T)==1401
            yield dict(method=key[0], replica=key[1], retained=retained, resumes=r['resumes'],
                       samples=len(T), min_K=T.min(), max_K=T.max(), first_K=T[0], at_1ps_K=T[1],
                       last_K=T[-1], mean_K_1001_1200ps=T[1001:1201].mean(),
                       mean_K_1201_1400ps=T[1201:1401].mean(), mean_K_5_20ns=report[0],
                       RMSD_nm_5_20ns=report[1], Rg_nm_5_20ns=report[2], Q_5_20ns=report[3],
                       raw_file=r['file'], sha256=r['energy_sha256'])
    assert len(seen)==6


def leave_one_pair():
    """Compare 5–20 ns mean structure with all pairs and after each single omission."""
    kept={(r['method'],r['replica']):r for r in l1() if r['retained']}
    for field,unit in [('RMSD','nm'),('Rg','nm'),('Q','fraction')]:
        name=field+('_nm' if unit=='nm' else '')+'_5_20ns'
        for omitted in [None,0,1,2]:
            group=[j for j in range(3) if j!=omitted]
            p,e=[np.mean([kept[method,i][name] for i in group]) for method in ['PME','ESP']]
            yield dict(metric=field,units=unit,omit_pair=omitted,n_pairs=len(group),
                       frames_per_run=1501,PME=p,ESP=e,ESP_minus_PME=e-p)


def paired():
    p = META['arm_settings']
    e = p['ESP']['proof']
    assert e['electrostatic']['electrostatic_grid'] == [60]*3
    assert e['vdw']['tail']=='explicit_periodic' and e['vdw']['grid']==[48]*3
    assert p['PME']['pme_grid']==[147]*3
    code = META['scripts']['amoeba_c5_validation/coulomb/dt_scan.py']['selected_lines']
    assert 'vdw.setUseDispersionCorrection(True)' in code['115']
    assert 'electro.setPMEParameters(' in code['117']
    with (DATA/'replica_pairs.csv').open() as f:
        pairs = {int(row['seed']): row for row in csv.DictReader(f)}
    seen = set()
    with ZipFile(DATA/'trajectory_energy.zip') as archive:
        for r in META['paired']:
            m, seed = r['method'], r['seed']
            assert (m,seed) not in seen and seed == r['velocities']['seed']
            seen.add((m,seed))
            assert r['dt_fs']==1 and r['status']=='completed'
            assert r['energy_sha256']==pairs[seed][m+'_energy_sha256']
            a = read(archive, r, 1000)
            assert len(a)==2001
            x, y = a[:,1]/1000, (a[:,2]+a[:,3])/21480
            slopes = {}
            for label, n in [('full',0),('skip20',20)]:
                t = x[n:]-x[n:].mean()
                slope = np.dot(t, y[n:]-y[n:].mean()) / np.dot(t,t)
                np.testing.assert_allclose(slope, float(pairs[seed][m+'_'+label]), rtol=0, atol=2e-13)
                slopes[label+'_kJ_mol_ns_atom'] = slope
            yield dict(seed=seed, method=m, samples=len(a), resumes=r['resumes'],
                       scale=r['velocities']['rescale'], **slopes, raw_file=r['file'], sha256=r['energy_sha256'])
    assert seen == {(m,s) for m in ['ESP','PME'] for s in range(40)}


if __name__ == '__main__':
    rows = list(l1())
    good = [r for r in rows if r['retained']]
    print('L1 retained temperatures (K)', min(r['min_K'] for r in good), max(r['max_K'] for r in good))
    for r in good:
        print(r['method'],r['replica'],r['mean_K_5_20ns'],r['RMSD_nm_5_20ns'])
    for obs in leave_one_pair():print(obs)
    runs = {(r['method'],r['seed']):r for r in paired()}
    for name in ['skip20','full']:
        k = name+'_kJ_mol_ns_atom'
        values = np.array([[runs[m,i][k] for i in range(40)] for m in ['ESP','PME']])
        delta = values[0]-values[1]
        print(name, 'ESP minus PME (kJ/mol/ns/atom), mean, SE', delta.mean(), delta.std(ddof=1)/np.sqrt(len(delta)))
