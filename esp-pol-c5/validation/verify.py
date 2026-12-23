"""Independent reductions for the paper's paired timing and accuracy data."""
import csv
import json
import math
import statistics
import tempfile
from pathlib import Path
from contextlib import redirect_stdout
import io

METHODS = ('PME', 'ESP')
CHANNELS = ('F', 'mu', 'total')


def require(test, why):
    if not test:
        raise ValueError(why)


def close(x, y, why):
    require(math.isclose(float(x), float(y), rel_tol=3e-12, abs_tol=1e-18), why)


def rows(directory, name):
    with (directory / name).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def verify_tables(directory):
    data = json.loads((directory / 'summary.json').read_text())
    require(data['grids'] == {'ESP': 80, 'PME': 147, 'R7': 441, 'R8': 750}, 'Grid mismatch')
    pairs = rows(directory, 'timing.csv')
    require([r['block'] for r in pairs] == list('12345'), 'Missing or repeated timing block')
    require([r['first'] for r in pairs] == ['ESP','PME','PME','ESP','PME'], 'Timing order')
    averages = []
    for method in METHODS:
        key = method + '_ms'
        times = [float(r[key]) for r in pairs]
        require(all(math.isfinite(x) and x > 0 for x in times), 'Invalid timing')
        avg = statistics.mean(times)
        averages.append(avg)
        close(avg, data['timing'][key], key)
        close(statistics.stdev(times), data['timing'][method+'_sd_ms'], 'Sample SD')
        close(86.4/avg, data['timing'][method+'_ns_day'], 'Throughput at 1 fs')
    for row in pairs:
        close(float(row['PME_ms'])/float(row['ESP_ms']), row['ratio'], 'Timing pair')
    ratio = averages[0]/averages[1]
    close(ratio, data['timing']['ratio'], 'Use ratio of mean step times')
    require(round(ratio, 3) == 1.524, 'Reported speedup')
    accuracy = rows(directory, 'accuracy.csv')
    require(len(accuracy) == 120, 'Incorrect comparison count')
    previous = None
    for phase, n in [('before', 25), ('after', 35)]:
        for ref in ('R7','R8'):
            sample = [r for r in accuracy if (r['phase'], r['ref']) == (phase, ref)]
            require(len(sample) == n, f'Wrong count in {phase} {ref}')
            keys = [(r['id'],r['digest']) for r in sample]
            require(all(len(set(column)) == n for column in zip(*keys)), 'Repeated configuration')
            if previous is not None:
                require(keys[:len(previous)] == previous, 'Configuration order changed')
            previous = keys
            require([r['group'] for r in sample] == (['screen']*5+['later']*20+['end']*10)[:n], 'Group order')
            stats = data['groups'][phase+'-'+ref+'-all']
            for method in METHODS:
                for r in sample:
                    f, mu, total = [float(r[method+'_'+k]) for k in CHANNELS]
                    require(all(math.isfinite(x) and x >= 0 for x in (f, mu, total)), 'Invalid error')
                    close(max(f,mu), r[method+'_J'], f'Joint error at {r["id"]}')
                values = [float(r[method+'_J']) for r in sample]
                close(max(values), stats[method]['peak']['J'], 'Peak error')
                require(all(x <= 1.e-4 for x in values), 'Joint accuracy target')
                require(sum(x <= 1.3e-5 for x in values) == stats[method]['pass1_30e5'], 'Secondary threshold')
            require(all(float(r['ESP_J']) < float(r['PME_J']) for r in sample), 'Joint error ordering')
            if phase == 'after':
                counts = [sum(float(r['ESP_'+k]) < float(r['PME_'+k]) for r in sample) for k in CHANNELS]
                require(counts == {'R7':[20,35,15], 'R8':[35,35,16]}[ref], 'Channel ordering')
    print(f'5 pairs. PME {averages[0]:.3f} ms, ESP {averages[1]:.3f} ms, '
          f'ratio {ratio:.5f}, {100*(1-(80/147)**3):.1f}% fewer points.')
    print('35 unique positions. Peak J against double-precision PME on 750^3: '
          + ', '.join(f"{m} {stats[m]['peak']['J']:.5g}" for m in METHODS))
    return ratio


def compare_output(actual, expected, label):
    """Permit only last-digit arithmetic variation across NumPy builds."""
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), label)
        for k in expected:
            compare_output(actual[k], expected[k], label+'/'+k)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), label)
        for i, (a,b) in enumerate(zip(actual,expected)):
            compare_output(a, b, label+'/'+str(i))
    elif isinstance(expected, float):
        close(actual, expected, label)
    elif isinstance(expected, str) and expected != actual:
        # CSV numerical columns arrive as strings. IDs must match exactly.
        close(actual, expected, label)
    else:
        require(actual == expected, label)


def verify_raw(root):
    import numpy as np
    from .protocol.analyze import analyze
    raw = root/'validation/raw'
    target = root/'validation/results'
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        with redirect_stdout(io.StringIO()):
            analyze(raw, root/'reproducibility', work)
        for filename in ['summary.json', 'accuracy.csv', 'timing.csv', 'reference_checks.csv', 'endpoint_checks.csv']:
            def read(folder):
                if filename.endswith('.json'):
                    return json.loads((folder/filename).read_text())
                return rows(folder, filename)
            compare_output(read(work), read(target), filename)
            article = root/'Article/validation'/filename
            if (root/'Article').exists():
                require(article.read_bytes() == (target/filename).read_bytes(), 'Paper input mismatch: '+filename)
    # Second implementation: one flattened Euclidean norm per output per configuration.
    # It uses neither the summary reducer nor its array slicing.
    archive = rows(target, 'accuracy.csv')
    count = 0
    for phase in ['before','after']:
        for ref in ['R7','R8']:
            expected = [r for r in archive if (r['phase'],r['ref']) == (phase,ref)]
            with np.load(raw/f'{phase}-{ref}.npz',allow_pickle=False) as z:
                reference = z['vectors']
                ids = z['ids'].tolist()
                require(ids == [r['id'] for r in expected], 'Reference frame mismatch')
            for method in METHODS:
                with np.load(raw/f'{phase}-{method}.npz',allow_pickle=False) as z:
                    require(z['ids'].tolist() == ids, 'Method frame mismatch')
                    observations = z['vectors']
                for i, row in enumerate(expected):
                    for j, name in enumerate(CHANNELS):
                        r = reference[i,j].ravel()
                        error = np.linalg.norm(observations[i,j].ravel()-r)/np.linalg.norm(r)
                        close(error, row[method+'_'+name], row['id']+'/'+method+'/'+name)
                        count += 1
                del observations
            del reference
    require(count == 720, 'Channel count')
    print('Verified all five outputs from job records and arrays. 720 independent norm checks passed.')

