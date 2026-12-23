"""Portable inputs and opt-in CUDA replay for the 80^3 vs 147^3 experiment.

Default operation is CPU-only and does not import OpenMM. The original
driver and analyzer are preserved under protocol/ to verify historical data.
"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np

from .protocol.analyze import known, sha, digest
from .regression import deadline, summarize
from .verify import require

HOME = Path(__file__).resolve().parent
DATA = HOME.parent / 'reproducibility'
XML = DATA / 'replay/A21'
HOLD = DATA / 'source_data/c5/joint/holdout.npz'
PROFILE = DATA / 'source_data/c5/profiles/A21_C5_C5_P5_N60.profile'


def inputs():
    with (HOME/'raw/records.jsonl').open() as records:
        log = json.loads(next(records))
    for f in [XML/'system.xml', XML/'state.xml', HOLD, PROFILE]:
        require(sha(f) == log['sources'][f.name], f'Unexpected input: {f.name}')
    names = known(DATA)
    frames = []
    for path in [XML/'frames.npz', HOLD]:
        with np.load(path, allow_pickle=False) as archive:
            for box, positions, t in zip(archive['box_vectors_nm'], archive['positions_nm'], archive['times_ps']):
                key, expected = names[len(frames)]
                require(expected == digest(box, positions), f'Frame mismatch: {key}')
                frames.append((key, positions, box, float(t), expected))
    require(len(frames)==25, 'Expected 25 archived configurations')
    with (HOME/'results/accuracy.csv').open(newline='') as table:
        import csv
        expected = [(r['id'], r['digest']) for r in csv.DictReader(table)
                    if r['phase']=='before' and r['ref']=='R8']
    require(names == expected, 'Different input coordinates or order')
    return frames


def loaded_libraries(lib, plugin):
    paths = {Path(line.split()[-1]).resolve() for line in Path('/proc/self/maps').read_text().splitlines()
             if '/libOpenMM' in line and '.so' in line}
    require(plugin in paths and all(lib in p.parents for p in paths), 'Mixed OpenMM installations')
    return {p.name:sha(p) for p in sorted(paths)}


def replay(frames, prefix, out):
    # A new build has a new digest, which must remain identical across contexts.
    stop = deadline(os.environ.get('ESP_POL_JOB_END'))
    lib = (prefix/'lib').resolve()
    plugin = (lib/'plugins/libOpenMMAmoebaCUDA.so').resolve(strict=True)
    os.environ['OPENMM_PLUGIN_DIR'] = str(lib/'plugins')
    from .protocol import same80 as driver

    require(driver.mm.__version__.startswith('8.5'), 'Use OpenMM 8.5 bindings from the AMOEBA tree')
    driver.XML, driver.PROF, driver.PLUG = XML, PROFILE, plugin
    driver.EXPECT = {p:sha(p) for p in (plugin, PROFILE, XML/'system.xml', XML/'state.xml', XML/'frames.npz', HOLD)}
    driver.libraries = lambda: loaded_libraries(lib, plugin)
    driver.STATE = driver.mm.XmlSerializer.deserialize((XML/'state.xml').read_text())
    for key in driver.SPECS:
        driver.source(key)
    gpu = driver.device()
    driver.START = time.monotonic()
    driver.STOP = stop
    driver.remaining(160)
    driver.OUT = out
    out.mkdir(parents=True)
    driver.log('begin', device=gpu, version=driver.mm.__version__,
               seed=driver.SEED, order=driver.ORDER, sources={p.name:s for p,s in driver.EXPECT.items()},
               wrapper=sha(Path(__file__)), protocol=sha(Path(driver.__file__)))
    for method in ('PME','ESP','R7','R8'):
        driver.static(method, frames, 'before')
    endpoints = []
    for i, first in enumerate(driver.ORDER, 1):
        for j, method in enumerate((first,'ESP' if first=='PME' else 'PME'), 1):
            row, velocity, vectors = driver.timed(method, i, j)
            endpoints.append((row, velocity, vectors))
            if row[-1] not in {f[-1] for f in frames}:
                frames.append(row)
    driver.write_npz('endpoints', ids=[r[0] for r,_,_ in endpoints],
                     digests=[r[4] for r,_,_ in endpoints], positions_nm=[r[1] for r,_,_ in endpoints],
                     box_vectors_nm=[r[2] for r,_,_ in endpoints], times_ps=[r[3] for r,_,_ in endpoints],
                     velocities_nm_ps=[v for _,v,_ in endpoints], vectors=[y for _,_,y in endpoints])
    for method in ('ESP','PME','R7','R8'):
        driver.static(method, frames, 'after')
    require(driver.device()==gpu and loaded_libraries(lib, plugin)==driver.new.previous, 'Device or library changed')
    driver.log('complete', device=gpu, unique=len(frames), timed=10)
    report = json.dumps(summarize(out), indent=2, allow_nan=False)
    with (out/'report.json').open('x') as f:
        f.write(report+'\n')
    print(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-cuda', type=Path, metavar='NEW_DIR', help='opt in to a fresh H100 PCIe comparison')
    p.add_argument('--prefix', type=Path, help='install prefix of the matching Linux AMOEBA build')
    a = p.parse_args()
    if not __debug__:
        p.error('Run with assertions enabled')
    if (a.run_cuda is None) != (a.prefix is None):
        p.error('Supply --prefix and --run-cuda together')
    if a.run_cuda and (a.run_cuda.exists() or a.run_cuda.is_symlink()):
        p.error('Use a fresh output directory')
    frames = inputs()
    print('Input hashes and 25 coordinates verified.')
    if a.run_cuda:
        from esp import manifest
        for name in ('code-files.json','data-files.json'):
            manifest(HOME.parent,name)
        replay(frames, a.prefix, a.run_cuda)


if __name__ == '__main__':
    main()

