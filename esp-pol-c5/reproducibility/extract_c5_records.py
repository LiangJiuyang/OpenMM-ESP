"""Reduce existing run records. Optional --root points to the original experiment tree.
The distribution already contains the reduced records, so this is not needed to plot.
"""
from pathlib import Path
import argparse, csv, gzip, hashlib, io, json, tarfile
import numpy as np

out = Path(__file__).resolve().parent/'source_data/c5'
args = argparse.ArgumentParser()
src = args.add_mutually_exclusive_group(required=True)
src.add_argument('--root',type=Path)
src.add_argument('--archives',nargs='+')
opt = args.parse_args()
index = {}
if opt.root:
    for directory in ['timing','hippo','pme_frontier']:
        for f in (opt.root/'esp_pol_c5/results'/directory).rglob('*.json'):
            index[str(f.relative_to(opt.root))] = f
else:
    for a in opt.archives:
        t = tarfile.open(a)
        for fn in t.getnames():
            index[('esp_pol_c5/' if fn.startswith(('results/long/','results/timing/','results/hippo/','results/pme_frontier/','results/static/','results/response/')) else '')+fn] = (t,fn)
hashes = {}
def get(fn):
    if opt.root:
        b=(opt.root/fn).read_bytes()
    else:
        t,f=index[fn]
        b=t.extractfile(f).read()
    hashes[fn]=hashlib.sha256(b).hexdigest()
    return b
def save(fn, rows):
    with (out/fn).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

r=json.loads((out/'c5_results.json').read_text())
rows=[]
refs=[]
for case,st in r['amoeba_static'].items():
    record=json.loads(get(st['source']))
    for bt,fr in zip(record['reference']['baseline']['frames'],record['reference']['tighter']['frames']):
        for metric in ('affected_force','induced_dipoles','total_force'):
            assert bt['reference_rms'][metric]==fr[metric]['reference_rms']
            for group,v in {'system':fr[metric],**fr[metric].get('groups',{})}.items():
                refs.append(dict(case=case,frame=fr['source_index'],group=group,metric=metric,
                  baseline_rms=v['reference_rms'],change_rms=v['absolute_rms'],relative_change=v['relative_rms'],
                  mesh0=bt['actual_reciprocal_parameters'][0]['electrostatic']['grid'][0],
                  mesh1=fr['actual_reciprocal_parameters'][0]['electrostatic']['grid'][0]))
    for c in record['configurations']:
        for fr in c['frames']:
            for metric in ['affected_force','induced_dipoles','total_force']:
                result=fr[metric]
                for group,v in {'system':result,**result.get('groups',{})}.items():
                    rows.append(dict(case=case,method=c['method'],frame=fr['source_index'],group=group,metric=metric,
                       **{k:v[k] for k in ('count','reference_rms','absolute_rms','relative_rms','absolute_norm_p95','absolute_norm_p99','absolute_norm_max')}))
save('static_frames.csv',rows)
save('reference_frames.csv',refs)
extras=[]
def add(frames,case,m,setting):
    assert len(frames)==5
    for i,x in enumerate(frames):
        extras.append(dict(case=case,method=m,setting=setting,ordinal=i+1,
            **{k:x[k]['relative_rms'] if isinstance(x[k],dict) else x[k] for k in ('affected_force','induced_dipoles','total_force')}))
for s in json.loads(get('esp_pol_c5/results/pme_frontier/A-21k/block0/7654057_r0/calibration/result.json'))['configurations']:
    if s['method']=='PME':
        assert [x['source_index'] for x in s['frames']]==list(range(15,20))
        add(s['frames'],'A-21k','PME',str(s['tolerance']))
for c,v in r['hippo'].items():
    add(json.loads(get(v['pme_static']['source']))['frames'],c,'PME','0.7 nm')
    if c=='H-21k': add(v['package']['static']['frames'],c,'ESP','C5')
    else: add(json.loads(get(v['static_source']))['accuracy']['frames'],c,'ESP','C5')
save('other_frames.csv',extras)
if opt.root:
    seeds=[]
    for i in range(40):
        v=[json.loads(get(f'amoeba_c5_validation/coulomb/joint_c5/replica_scan/results/7645792/dt1/seed{i}/{key}/result.json')) for key in ('c5','pme')]
        assert all(x['seed']==i and x['status']=='completed' for x in v)
        seeds.append(dict(seed=i,**{name+'_'+label:x[key]['drift_kJ_mol_ns_atom']
                            for key,label in [('fit_skip','skip20'),('fit','full')] for x,name in zip(v,['ESP','PME'])},
                            ESP_energy_sha256=v[0]['energy_sha256'],PME_energy_sha256=v[1]['energy_sha256']))
    save('replica_pairs.csv',seeds)

rows=[]
details=[]
for f in sorted(index):
    if not f.startswith('esp_pol_c5/results/'): continue
    p=Path(f)
    kind=p.parts[2]
    if (kind,p.name) not in [('timing','block.json'),('pme_frontier','frontier.json'),('hippo','pme.json'),('hippo','c5-hermite.json')]: continue
    a=json.loads(get(f))
    if kind=='hippo':
        arm=a.get('timing',a)
        rawtime=arm['ms_per_step']
        times=rawtime if p.name=='pme.json' else {'C5-hermite':rawtime}
        parent=p.parents[1]
    else:
        arms={v['method']:v for v in a['rows'] if v['returncode']==0 and v.get('ms_per_step') and (kind=='timing' or v['method'].startswith('PME@'))}
        times={m:v['ms_per_step'] for m,v in arms.items()}
        parent=p.parent
    for i,(m,v) in enumerate(times.items()):
        src=f
        gpu=a['gpu']
        attr=dict(grid='',alpha_inv_nm='',rc_nm='',vdw_rc_nm='',mutual_tol='',ewald_input='',
                  system_sha256='',state_sha256='',dt_fs='',precision='',warmup='',steps='',driver_sha256='',profile='')
        reuse=False
        if kind!='hippo':
            entry=arms[m]
            gpu=entry.get('gpu',gpu)
            src='esp_pol_c5/results/'+entry['output'].split('/esp_pol_c5/results/')[-1]+'/result.json'
            parent=Path(src).parents[1]
            reuse=entry.get('reused_from_earlier_attempt',False)
            if reuse:
                old=json.loads(get(str(parent/'block.superseded.json')))
                gpu=old['gpu']
                assert any(x.get('ms_per_step')==v and x['method']==m for x in old['rows'])
            arm=json.loads(get(src))
            assert arm['status']=='complete' and arm['ms_per_step']==v
            forces={x['type']:x for x in arm['system']['forces']}
            ff=forces['AmoebaMultipoleForce']
            prm=arm['actual_reciprocal_parameters'][0]['electrostatic']
            assert len(set(prm['grid']))==1
            attr.update(grid=prm['grid'][0],alpha_inv_nm=prm['alpha_per_nm'],rc_nm=ff['cutoff_nm'],
                vdw_rc_nm=forces['AmoebaVdwForce']['cutoff_nm'],mutual_tol=ff['mutual_induced_target_epsilon'],
                ewald_input=ff['ewald_tolerance'] if m!='ESP' else '',system_sha256=arm['baseline_system_sha256'],
                state_sha256=arm['initial_state_sha256'],dt_fs=arm['integrator']['dt_fs'],
                precision=arm['platform_properties']['Precision'],warmup=arm['warmup_steps'],steps=arm['steps'])
        elif p.name=='pme.json':
            attr['driver_sha256']=a['driver_sha256']
        else:
            attr.update(profile=Path(arm['profile']).name,warmup=arm['warmup_steps'],steps=arm['timed_steps'],dt_fs=arm['dt_fs'])
        x=dict(study=kind,case=p.parts[3],method=m,ms_per_step=v,run=str(parent.relative_to('esp_pol_c5/results')),
             gpu=gpu[0],device_id=hashlib.sha256(gpu[1].encode()).hexdigest()[:12],driver=gpu[2],
             order=i+1 if kind!='hippo' else '',record=f)
        rows.append(x)
        details.append(dict(case=x['case'],method=m,run=x['run'],device_id=x['device_id'],reused=bool(reuse),
                            **attr,source=src,sha256=hashes[src]))
save('timing_runs.csv',rows)
save('timing_metadata.csv',details)
# Unrounded measurements, mesh readbacks and reference changes for the two AMOEBA scans.
fields=['affected_force','induced_dipoles','total_force']
measurements=[]
def add_scan(name,case,cfg,path,before=None):
    obj=json.loads(get(path))
    if before: assert hashes[path]==before
    tighter=obj['reference']['tighter']['frames']
    for variant in obj['configurations']:
        m=variant['method']
        if name=='mesh' and m!=cfg: continue
        for j,frame in enumerate(variant['frames']):
            assert frame['source_index']==tighter[j]['source_index']==15+j
            q=frame['actual_reciprocal_parameters'][0]['electrostatic']
            assert len(set(q['grid']))==1
            measures=dict(study=name,case=case,method=m,frame=j+15,grid=q['grid'][0],
                alpha_inv_nm=q['alpha_per_nm'],ewald_input=variant['tolerance'] if m=='PME' else '',
                mutual_tol=variant['system']['evaluated_response']['mutual_target_epsilon'])
            for channel in fields:
                r0=frame[channel]
                delta=tighter[j][channel]
                measures[channel]=r0['relative_rms']
                measures[channel+'_ref_rms']=r0['reference_rms']
                measures[channel+'_change']=delta['absolute_rms']/r0['reference_rms']
            measurements.append(dict(**measures,source=path,sha256=hashes[path]))
add_scan('mesh','A-21k','PME','esp_pol_c5/results/pme_frontier/A-21k/block0/7654057_r0/calibration/result.json')
for case,obs in r['amoeba_static'].items():
    if case.startswith('A-21k'):
        add_scan('mesh','A-21k','ESP',obs['source'])
for case,run in [('A-21k','7659094_r0'),('L1','7654717_r0')]:
    response=json.loads(get('esp_pol_c5/results/response/'+case+'/'+run+'/response/result.json'))
    for variant in response['variants']:
        name='esp_pol_c5/results/'+variant['calibration_path'].split('/esp_pol_c5/results/')[-1]
        add_scan('solver',case,None,name,variant['calibration_sha256'])
save('scan_frames.csv',measurements)
profiles=out/'profiles'
profiles.mkdir(exist_ok=True)
for f in ['amoeba_c5_validation/coulomb/joint_c5/A21_C5_C5_P5_N60.profile',
          'hippo_c5_joint/window_refit/H21-C5-N90-C12.024-Q32-W14.profile',
          'hippo_c5_joint/dispersion_optimization/H21-C5-D6-N42-cs11.5-B96.profile']:
    (profiles/Path(f).name).write_bytes(get(f))

series={
 'A_PME':['results/T6_A21_from_MD_7424655/segments/NVE/A-21k/PME/samples.csv',
          'amoeba_pme20_retry/results/gpu_7515616/extension.csv','amoeba_nve50/results/gpu_7522244/extension.csv'],
 'A_ESP':['esp_pol_c5/results/long/A-21k-C5-coulomb/energy.csv'],
 'H_PME':['results/HIPPO_c3_nve_7449118/nve/H-21k/PME/md/energies.csv',
          'hippo_p5_production/nve100/results/pme_7515565/extension.csv'],
 'H_ESP':['esp_pol_c5/results/long/H-21k-C5-hermite/energy.csv']}
columns=[]
for arm,parts in series.items():
    start=100000 if arm.startswith('A') else 0
    energy={}
    for f in parts:
        for v in csv.DictReader(io.StringIO(get(f).decode())):
            step=int(v['step'])-start
            if 0<=step<=50000000 and step%1000==0:
                total=float(v['potential_energy_kJ_mol'])+float(v['kinetic_energy_kJ_mol'])
                if step in energy: assert abs(energy[step]-total)<1e-6
                energy[step]=total
    columns.append([energy[step] for step in range(0,50000001,1000)])
b=io.StringIO()
w=csv.writer(b,lineterminator='\n')
w.writerow(['time_ps',*series])
w.writerows(zip(range(50001),*columns))
(out/'nve_1ps.csv.gz').write_bytes(gzip.compress(b.getvalue().encode(),mtime=0))
(out/'record_sha256.json').write_text(json.dumps(hashes,indent=2,sort_keys=True)+'\n')
