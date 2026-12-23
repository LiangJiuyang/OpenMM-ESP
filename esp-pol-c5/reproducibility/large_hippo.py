"""Replay the archived HIPPO inputs and test sensitivity to reference choice.

Only the reference vectors and the original scalar errors are used. Candidate
vectors were not retained in these two large systems. Repeating the cell
preserves relative norms. No library other than NumPy is required.
"""
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parent / 'source_data' / 'c5'
DATA = ROOT / 'h171_static'
CASES = ('H-171k', 'H-1375k-periodic-clone')
KEYS = ('total_force', 'affected_force', 'induced_dipoles')
TAGS = ('R0', 'R1', 'R2')
N = 171840
FRAMES = tuple(range(15, 20))


def read(name):
    with (ROOT / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def digest(name):
    h = hashlib.sha256()
    opener = gzip.open if name.endswith('.gz') else open
    with opener(DATA / name, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def streams(box, positions, frame, time, arrays, copies):
    """Hash the original HIPPOAD1 encoding one tile at a time."""
    shifts = tuple(itertools.product(range(copies), repeat=3))
    h = hashlib.sha256(struct.pack('<8s4I', b'HIPPOAD1', 1, N * len(shifts), 5, 1))
    for i in range(5):
        h.update(struct.pack('<Id9d', frame[i], time[i], *(copies * box[i]).ravel()))
        for shift in shifts:
            tile = positions[i] if copies == 1 else positions[i] + np.asarray(shift) @ box[i]
            h.update(np.ascontiguousarray(tile, dtype='<f8'))
        for key in KEYS:
            vector = np.ascontiguousarray(arrays[key][i], dtype='<f8')
            for _ in shifts:
                h.update(vector)
    return h.hexdigest()


def verify():
    meta = json.loads((DATA / 'provenance.json').read_text())
    known = json.loads((ROOT / 'h21_static' / 'provenance.json').read_text())[CASES[0]]
    assert meta['reference_report_sha256'] == known['report_sha256']
    for name, value in meta['system_inputs'].items():
        assert digest(name + '.gz') == value
    for name, value in meta['profiles'].items():
        assert digest(name) == value
    records = json.loads((ROOT / 'record_sha256.json').read_text())
    errors, pins = {}, {}
    summary = read('other_frames')
    for source, result in meta['records'].items():
        assert result['sha256'] == records[source]
        c, m = result['case'], result['method']
        assert c in CASES and c in source and m in ('ESP', 'PME')
        if m == 'PME':
            pins[c] = result['reference_sha256']
            assert [r['frame'] for r in result['frames']] == list(FRAMES)
        table = [r for r in summary if (r['case'], r['method']) == (c, m)]
        assert [int(r['ordinal']) for r in table] == list(range(1, 6))
        assert len(result['frames']) == 5
        for k in KEYS:
            x = np.array([r[k] for r in result['frames']])
            np.testing.assert_array_equal(x, [float(r[k]) for r in table])
            errors[c, m, k] = x
    assert pins[CASES[0]] == known['c5_input_sha256']
    with np.load(DATA / 'geometry.npz', allow_pickle=False) as z:
        coords = {k: z[k] for k in ('frame', 'time', 'box', 'positions')}
    assert coords['positions'].shape == (5, N, 3)
    np.testing.assert_array_equal(coords['frame'], FRAMES)
    for tag in TAGS:
        name = tag + '.npz'
        assert digest(name) == known['raw_sha256'][tag]
        with np.load(DATA / name, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['source_indices'], FRAMES)
            np.testing.assert_array_equal(z['times_ps'], coords['time'])
            if tag == 'R2':
                arrays = {k: z[k] for k in KEYS}
                for copies, case in enumerate(CASES, 1):
                    assert streams(**coords, arrays=arrays, copies=copies) == pins[case]
                del arrays
    del coords
    changes, intervals = [], []
    published = read('hippo_changes')
    for k in KEYS:
        data = {}
        for tag in TAGS:
            with np.load(DATA / (tag + '.npz'), allow_pickle=False) as z:
                data[tag] = z[k]
                assert data[tag].shape == (5, N, 3)
        def norm(a):
            return np.linalg.norm(a.reshape(5, -1), axis=1)
        for x, y in itertools.combinations(TAGS, 2):
            pair = x + '_to_' + y
            rows = [r for r in published if r['case'] == CASES[0] and r['pair'] == pair]
            assert [int(r['index']) for r in rows] == list(FRAMES)
            scale = norm(data[y]) / norm(data[x])
            distance = norm(data[y] - data[x]) / norm(data[x])
            np.testing.assert_allclose(distance, [float(r[k]) for r in rows],
                                       rtol=3e-9, atol=2e-16)
            for i, frame in enumerate(FRAMES):
                changes.append(dict(case=CASES[0], frame=frame, metric=k, pair=pair,
                                    norm_Y_over_X=scale[i], difference_over_X=distance[i]))
                if y != 'R2':
                    continue
                # For each vector a, a-X = (a-R2) + (R2-X). The norm
                # of a-R2 is known even though its direction is unavailable.
                for c, m in itertools.product(CASES, ('PME', 'ESP')):
                    e = errors[c, m, k][i]
                    a, b = e * scale[i], distance[i]
                    intervals.append(dict(case=c, method=m, frame=frame, metric=k,
                                          reference=x, error_R2=e, R2_over_X=scale[i],
                                          change_over_X=b, lower=abs(a-b), upper=a+b))
        del data
    assert len(changes) == 45 and len(intervals) == 120
    assert max(v['upper'] for v in intervals) < 1e-4
    return changes, intervals


if __name__ == '__main__':
    changes, intervals = verify()
    print('Both input hashes and all 45 reference changes verified.')
    for case, method in itertools.product(CASES, ('PME', 'ESP')):
        rows = [r for r in intervals if (r['case'], r['method']) == (case, method)]
        print(case, method, 'peak vs R2 and upper limits vs R0 and R1',
              max(r['error_R2'] for r in rows),
              *(max(r['upper'] for r in rows if r['reference'] == t) for t in TAGS[:2]))
