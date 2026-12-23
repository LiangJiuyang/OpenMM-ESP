"""Audit the four profile checks on CPU, including the peak error for each output."""
import argparse
import json
from pathlib import Path

import numpy as np

from esp import ROOT, manifest, sha256
from esp_pol import preset
from .select_md import samples, fingerprint, A, H
from .regression import PLUGIN
from .verify import require


def reduce_case(folder, model, smoothness, ref):
    spec=preset(model,smoothness)
    log=json.loads((folder/'report.json').read_text())
    require((log['model'],log['smoothness'],log['build'])==(model,smoothness,spec['build']),
            'Wrong model or profile')
    require((log['steps'],log['step_fs'],log['frames'],log['platform'],log['precision'])==
            (10,1,5,'CUDA','mixed') and np.isfinite(log['potential_kJ_mol']),
            'Incomplete or invalid integration')
    system=A if model=='amoeba' else H
    require(log['system_sha256']==sha256(system/'system.xml') and
            log['state_sha256']==sha256(system/'state.xml'),'Wrong System or State')
    require(log['reference']==('R8' if model=='amoeba' else 'R2'),'Wrong reference')
    n=int(smoothness[-1])
    for i,(item,p) in enumerate(zip(log['profiles'],spec['profiles'],strict=True)):
        require(item['scalar_smoothness']==item['window_endpoint_order']==n and
                item['loaded_file_fingerprint']==fingerprint(p) and item['sha256']==sha256(p)
                and item['profile']==p.name and item['P_charge']==5, 'Wrong profile readback')
        require(item['electrostatic_grid']==[spec['meshes'][0]]*3,'Wrong grid')
        if model=='hippo':
            require(item['P_disp']==5 and item['dispersion_grid']==[42]*3, 'Wrong dispersion setup')
        else:
            require(item['readback_exact'] is True,'Missing coefficient check')
        require(item.get('evaluator')=='hermite' if i else item['near_mode']==spec['near'],
                'Wrong near-field evaluator')
    path=folder/'vectors.npz'
    require(sha256(path)==log['vectors_sha256'],'Corrupt vector array')
    with np.load(path,allow_pickle=False) as z:
        observed=z['vectors']
    require(observed.shape==ref.shape==(5,3,21480,3) and np.isfinite(observed).all(),
            'Incomplete static comparison')
    # Compute each relative norm directly, independently of the CUDA worker.
    e=np.array([[np.linalg.norm((x-y).ravel()) / np.linalg.norm(y.ravel())
                 for x,y in zip(row,base,strict=True)] for row,base in zip(observed,ref,strict=True)])
    e=np.column_stack((e,e[:,:2].max(axis=1)))
    require(log['channels']==['force','dipole','total','joint'],'Wrong column order')
    require(log['all_under_target']==bool((e<=1e-4).all()),'Inconsistent threshold result')
    np.testing.assert_allclose(e,log['errors'],rtol=3e-12,atol=1e-18)
    np.testing.assert_allclose(e.max(axis=0),[log['peaks'][c] for c in log['channels']],
                               rtol=3e-12,atol=1e-18)
    return e.max(axis=0),log['libraries'][PLUGIN]


def audit(root):
    seen={}
    for model in ('amoeba','hippo'):
        ref=samples(model)[-1]
        for smoothness in ('C3','C5'):
            result,plugin=reduce_case(root/(model+'-'+smoothness),model,smoothness,ref)
            build=preset(model,smoothness)['build']
            require(seen.setdefault(build,plugin)==plugin,'Inconsistent plugin for '+build)
            print(model,smoothness,'peak errors (force, dipole, total, joint)',
                  ' '.join(f'{e:.7g}' for e in result))
    require(len(set(seen.values()))==2,'Expected the two separate OpenMM installations')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir',type=Path,help='audit the four ten-step --check outputs in a new folder')
    args=cli.parse_args()
    require(__debug__,'Use Python with assertions enabled')
    for name in ('code-files.json','data-files.json'):
        manifest(ROOT,name)
    if not args.run_dir:
        manifest(ROOT,'h100-files.json')
    audit(args.run_dir or ROOT/'validation/options')

