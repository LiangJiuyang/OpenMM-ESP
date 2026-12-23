"""H-21k offline R2 checks, or two opt-in paired blocks in fresh CUDA processes."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .evidence import paired
from .regression import ROOT, DATA, PLUGIN, deadline
from .verify import require

GRIDS = {'Hesp': (90,42), 'Hpme': (192,96)}
ORDER = ('Hesp','Hpme','Hpme','Hesp')
SOURCE = DATA/'source_data/c5/h21_static'
CHANNELS = ('affected_force','induced_dipoles','total_force')


def check_receipt(text, key, plugin, timed):
    rows = [json.loads(s.split(' ',1)[1]) for s in text.splitlines()
            if s.startswith('REPLAY_CONFIGURATION ')]
    require(len(rows)==1,'Expected one configuration receipt')
    info = rows[0]
    first,second = GRIDS[key]
    require(info['key']==key and info['method']==key[1:].upper()
            and info['electrostatics']==[first]*3 and info['dispersion']==[second]*3
            and info['cuda_plugin_sha256']==plugin, 'Wrong H-21k replay configuration')
    values = [float(s.split()[-1]) for s in text.splitlines()
              if s.startswith('New complete-step timing (ms) ')]
    require(len(values)==int(timed) and all(math.isfinite(t) and t>0 for t in values),
            'Unexpected or invalid HIPPO timing')
    return values[0] if values else None


def evaluate(candidate):
    import numpy as np
    result = {}
    with np.load(SOURCE/'R2.npz',allow_pickle=False) as ref:
        require(list(ref['source_indices'])==list(range(15,20)), 'Wrong R2 frames')
        for channel in CHANNELS:
            r,x = ref[channel],candidate[channel]
            require(x.shape==r.shape==(5,21480,3) and np.isfinite(x).all()
                    and np.isfinite(r).all(), 'Invalid '+channel)
            den = np.linalg.norm(r,axis=(1,2))
            require((den>0).all(), 'Zero reference norm')
            errors = np.linalg.norm(x-r,axis=(1,2))/den
            require(np.isfinite(errors).all(),'Non-finite relative error')
            result[channel] = errors.tolist()
    result['all_channels_under_target'] = all(max(result[k])<=1e-4 for k in CHANNELS)
    return result


def gpu(out, prefix, end):
    import numpy as np
    from esp import sha256
    lib = (prefix/'lib').resolve(strict=True)
    plugin = (lib/'plugins'/PLUGIN).resolve(strict=True)
    os.environ['OPENMM_PLUGIN_DIR'] = str(lib/'plugins')
    from .protocol.same80 import device
    from .paired import loaded_libraries
    gpu_id = device()
    libs = loaded_libraries(lib,plugin)
    out = out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report = {'device':gpu_id,'libraries':libs,'accuracy':{},'timing_order':ORDER}
    times = {k:[] for k in GRIDS}
    for i,key in enumerate((*GRIDS,*ORDER)):
        timed = i>=2
        cmd = [sys.executable, str(DATA/'replay/query.py'),key,str(out)]
        if timed:
            cmd.append('--timing')
        remaining = end-time.time()-90
        require(remaining>60, 'Insufficient time for another HIPPO process')
        path = out/f'{i}-{key}.log'
        with path.open('x') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=remaining,check=True)
        ms = check_receipt(path.read_text(),key,sha256(plugin),timed)
        if timed:
            times[key].append(ms)
        else:
            with np.load(out/(key+'.npz'),allow_pickle=False) as vectors:
                report['accuracy'][key] = evaluate(vectors)
    require(device()==gpu_id and loaded_libraries(lib,plugin)==libs,'Device or library changed')
    report['timing'] = paired(times['Hpme'],times['Hesp'])
    with (out/'report.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report['timing'],allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-cuda',type=Path,metavar='NEW_DIR')
    parser.add_argument('--prefix',type=Path,help='dedicated HIPPO installation')
    args = parser.parse_args()
    if not __debug__ or (args.prefix is None)!=(args.run_cuda is None):
        parser.error('Use assertions and supply --prefix with --run-cuda, or neither')
    if args.run_cuda:
        if args.run_cuda.exists() or args.run_cuda.is_symlink():
            parser.error('Use a fresh output directory')
        end = deadline(os.environ.get('ESP_POL_JOB_END'))
    from esp import manifest
    manifest(ROOT,'code-files.json')
    manifest(ROOT,'data-files.json')
    sys.path.insert(0,str(DATA))
    from audit_c5 import check_hippo
    check_hippo()
    if args.run_cuda:
        gpu(args.run_cuda,args.prefix,end)
    else:
        print('Archived H-21k ESP and R2 verified. No new PME vectors or timings.')


if __name__=='__main__':
    main()
