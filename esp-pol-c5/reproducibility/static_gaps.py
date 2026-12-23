"""Compare potential differences on the same five archived configurations.

All energies refer to a mole of simulation boxes. Nothing here advances the
dynamics or changes which parameters qualify. Only scalar potentials are
cross-referenced between the two solution cutoffs.
"""
import csv
import json
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'source_data' / 'c5'
FRAMES = range(15, 20)
DISPLAY = ('A-21k', 'A-21k-N80', 'L1', 'L1-c0.9')


def inputs():
    rows = json.loads((DATA / 'static_potentials.json').read_text())
    return {r['case']: r for r in rows}


def check_inputs(rows):
    pins = json.loads((DATA / 'record_sha256.json').read_text())
    rev = json.loads((ROOT / 'replay' / 'revisions.json').read_text())
    def load(name):
        with (DATA / (name + '.csv')).open() as f:
            yield from csv.DictReader(f)
    measured = {(r['case'], r['method'], int(r['frame']), r['metric']): float(r['relative_rms'])
                for r in load('static_frames') if r['group'] == 'system'}
    change = {(r['case'], int(r['frame']), r['metric']): float(r['relative_change'])
              for r in load('reference_frames') if r['group'] == 'system'}
    auto = {int(r['frame']): r for r in load('scan_frames')
            if r['study'] == 'mesh' and r['method'] == 'PME' and r['grid'] == '147'}
    assert len(rows) == len({r['job'] for r in rows.values()}) == 10
    for c, r in rows.items():
        assert r['sha256'] == pins[r['source']]
        solution = c.startswith('L1')
        h = rev['L1_input' if solution else 'A_input']
        for key in ('state', 'system', 'snapshots'):
            name = ('system_07' if c == 'L1' else 'system_09') if key == 'system' else key
            assert r[key] == h[name if solution else key + '_sha256']
        assert r['atoms'] == (34255 if solution else 21480)
        assert r['cutoff_nm'] == (.7 if c == 'L1' else .9)
        layers = r['streams']
        assert len(layers) == (3 if c == 'A-21k-auto' else 4)
        for role, stream in layers.items():
            ref = role in ('baseline', 'tighter')
            assert stream['precision'] == ('double' if ref else 'mixed')
            assert stream['device'] == layers['PME']['device']
            assert [f['frame'] for f in stream['frames']] == list(FRAMES)
            for i, f in enumerate(stream['frames']):
                assert abs(f['time_ps'] - (36 + i)) < 1e-7
                if role == 'baseline':
                    continue
                for group in ('total', 'affected'):
                    key = group + '_kj_mol'
                    u0 = layers['baseline']['frames'][i][key]
                    delta = f[group + '_difference_per_atom_kj_mol']
                    assert abs(f[key] - u0 - r['atoms'] * delta) < 1e-9
                for k in ('affected_force', 'induced_dipoles', 'total_force'):
                    j = f['frame']
                    if c == 'A-21k-auto':
                        a = auto[j]
                        assert r['source'] == a['source']
                        value = float(a[k + '_change' if ref else k])
                    else:
                        value = change[c,j,k] if ref else measured[c,role,j,k]
                    assert abs(value - f[k]) < 1e-16, (c, role, j, k, value, f[k])


def metadata(row, role):
    layer = row['streams'][role]
    return dict(case=row['case'], job=row['job'], cutoff_nm=row['cutoff_nm'],
                role=role, grid=layer['grid'], device=layer['device'], precision=layer['precision'],
                input_tolerance=layer['input_tolerance'], mutual=layer['mutual'])


def energies():
    for row in inputs().values():
        for role, layer in row['streams'].items():
            for f in layer['frames']:
                yield dict(**metadata(row, role), frame=f['frame'], time_ps=f['time_ps'],
                           total_kJ_mol=f['total_kj_mol'], multipoles_kJ_mol=f['affected_kj_mol'],
                           source=row['source'], sha256=row['sha256'])


def residuals(rows, case, group='total', alternative=False):
    row = rows[case]
    if case.startswith('L1'):
        base, level = rows['L1' if alternative else 'L1-c0.9'], 'tighter'
    else:
        base, level = row, ('baseline' if alternative else 'tighter')
    def values(r, k):
        return np.array([f[group + '_kj_mol'] for f in r['streams'][k]['frames']])
    ref = values(base, level)
    err = {k: values(row, k) - ref for k in ('PME', 'ESP') if k in row['streams']}
    return err, base['job'], base['streams'][level]['grid']


def pairs():
    rows = inputs()
    for case, row in rows.items():
        if 'ESP' not in row['streams']:
            continue
        e, job, n = residuals(rows, case)
        for i, j in combinations(range(5), 2):
            p, s = (abs(e[k][j] - e[k][i]) for k in ('PME', 'ESP'))
            yield dict(case=case, job=row['job'], ref_job=job, ref_grid=n,
                       first=FRAMES[i], second=FRAMES[j], PME_kJ_mol=p, ESP_kJ_mol=s,
                       ESP_smaller=s < p)


def summary():
    rows = inputs()
    for case, row in rows.items():
        for group in ('total', 'affected'):
            for alt in (False, True):
                e, job, n = residuals(rows, case, group, alt)
                for role, v in e.items():
                    peak = max(abs(v[i]-v[j]) for i, j in combinations(range(5), 2))
                    assert peak == np.ptp(v)
                    yield dict(**metadata(row, role), component='multipoles' if group=='affected' else group,
                               alternate_ref=alt, ref_job=job, ref_grid=n,
                               mean_offset_kJ_mol=np.mean(v), max_gap_error_kJ_mol=peak,
                               **{'omit_' + str(f): np.ptp(np.delete(v, i)) for i, f in enumerate(FRAMES)})


def check():
    rows = inputs()
    check_inputs(rows)
    assert len(list(energies())) == 195
    pts = list(pairs())
    assert len(pts) == 90
    sums = list(summary())
    assert len(sums) == 76
    for case, count, smaller in zip(DISPLAY, (8, 8, 3, 8), (True, True, False, True)):
        assert sum(v['ESP_smaller'] for v in pts if v['case'] == case) == count
        for alt in (False, True):
            p, s = [t for t in sums if t['case']==case and t['component']=='total' and t['alternate_ref']==alt]
            for k in ['max_gap_error_kJ_mol'] + ['omit_' + str(i) for i in FRAMES]:
                assert (s[k] < p[k]) == smaller
    a, b = [rows[c]['streams']['tighter']['frames'] for c in DISPLAY[2:]]
    assert np.ptp([x['total_kj_mol'] - y['total_kj_mol'] for x, y in zip(a, b)]) < .0024


if __name__ == '__main__':
    check()
    for t in summary():
        if not t['alternate_ref'] and t['component'] == 'total':
            print(t['case'], t['role'], t['grid'], round(t['mean_offset_kJ_mol'], 6),
                  round(t['max_gap_error_kJ_mol'], 6))
