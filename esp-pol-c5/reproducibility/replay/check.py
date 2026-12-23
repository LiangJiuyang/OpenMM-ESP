"""Check archived inputs, regenerated source files and optional, newly replayed vectors."""
import csv, json, hashlib, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
D=HERE.parent/'source_data/c5'
I=D/'implementation'
load=lambda p: json.loads(p.read_text())
REV=load(HERE/'revisions.json')
PORTABLE=load(HERE/'portable_sources.json')
def portable(digest):
    return PORTABLE.get(digest,{}).get('portable',digest)
REV['A_overlay']={k:portable(v) for k,v in REV['A_overlay'].items()}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def solution_system(rc):
    L=HERE/'L1'
    before=(L/'system07.xml').read_bytes()
    assert rc in ('07','09')
    if rc=='09':
        a,b=(L/'system09.diff').read_bytes().splitlines()[3:5]
        assert before.count(a[1:])==1 and a[1:].replace(b'cutoffDistance=".7"',b'cutoffDistance=".9"').replace(b'version="5"',b'version="4"')==b[1:]
        before=before.replace(a[1:],b[1:])
    assert hashlib.sha256(before).hexdigest()==REV['L1_input']['system_'+rc]
    return before.decode()
def verify():
    L=HERE/'L1'
    for rc in ('07','09'):solution_system(rc)
    for file in ['state.xml','frames.npz']:
        assert sha(L/file)==REV['L1_input'][Path(file).stem]
    with np.load(L/'frames.npz') as inputs:
        assert inputs['positions_nm'].shape==(5,34255,3) and list(inputs['indices'])==list(range(15,20))
        groups=[inputs[k] for k in ('protein','ions','water')]
        assert list(map(len,groups))==[1055,2,33198]
        assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(34255))
    print('1EZG systems, coordinates, state and group partition verified')
    assert sha(HERE/'mixed.patch')==portable(load(D/'h21_static/provenance.json')['reference_build']['primary_source_patch_sha256'])
    for k,name in [('system','system.xml'),('state','state.xml'),('frames_archive','frames.npz')]:
        assert sha(HERE/'A21'/name)==REV['A_input'][k+'_sha256']
    with np.load(HERE/'A21/frames.npz',allow_pickle=False) as f:
        assert f['positions_nm'].shape==(5,21480,3) and list(f['indices'])==list(range(15,20))
        assert f['box_vectors_nm'].shape==(5,3,3) and np.all(np.linalg.det(f['box_vectors_nm'])>0)
    for key,folder in [('hippo_c5_joint/window_refit/near_table/build','H21'),('esp_pol_c5/hippo_install_hermite','Hlarge')]:
        filehash=load(I/key/'manifest.json')['sources']
        for f,digest in filehash.items():
            if f=='commands.json':continue
            p=HERE/folder/f
            assert sha(p if p.is_file() else HERE/'H21'/f)==portable(digest),f
        print(folder, 'checked source files after the changes listed in portable_sources.json',sum(k!='commands.json' for k in filehash))
    print('Primary HIPPO patch and A-21k inputs verified')
def check_tree(tree):
    for path,digest in REV['A_overlay'].items():
        assert sha(tree/path)==portable(digest),path
    for path,digest in load(I/'esp_pol_c5/amoeba_build.json')['rendered'].items():
        if '/' in path:assert sha(tree/path)==portable(digest),path
    print('AMOEBA checked against fourteen final files and pre-embedding digests after the changes listed in portable_sources.json')
def solution_errors(out):
    with (D/'static_frames.csv').open() as f:obs=list(csv.DictReader(f))
    with np.load(HERE/'L1/frames.npz') as ar:
        groups={k:ar[k] for k in ('protein','ions','water')}
        groups['system']=np.arange(34255)
    for cut,case in [('07','L1'),('09','L1-c0.9')]:
        for method in ('ESP','PME'):
            test=out/('L'+cut+method+'.npz')
            if not test.is_file():continue
            with np.load(test) as t,np.load(out/('L'+cut+'ref.npz')) as r:
                for k in ['affected_force','induced_dipoles','total_force']:
                    y,z=t[k],r[k]
                    for name,g in groups.items():
                        norm=lambda x:np.linalg.norm(x[:,g].reshape(5,-1),axis=1)
                        err=norm(y-z)/norm(z)
                        prev=[v for v in obs if (v['case'],v['method'],v['metric'],v['group'])==(case,method,k,name)]
                        assert [int(v['frame']) for v in prev]==list(range(15,20))
                        diff=np.max(abs(err-np.array([float(v['relative_rms']) for v in prev])))
                        print(cut,method,k,name,'max',max(err),'max change from archive',diff)
def water_settings():
    """Return the methods and measured parameter grid from the archived two-sided scan."""
    with (D/'scan_frames.csv').open() as f: data=list(csv.DictReader(f))
    water={}
    for row in data:
        if row['study']!='mesh':continue
        key='A'+row['grid']
        tol=float(row['ewald_input']) if row['method']=='PME' else 1e-5
        values=(row['method'],tol,'mixed',int(row['grid']))
        if water.setdefault(key,values)!=values:raise ValueError('Inconsistent mesh metadata')
    assert len(water)==13 and sum(v[0]=='PME' for v in water.values())==6
    return water
def paired_joint(records):
    """Return the signed A80 minus A147 difference on each of five frames."""
    frames = list(range(15,20))
    def extract(key):
        f = np.asarray(records[key]['affected_force'],dtype=float)
        u = np.asarray(records[key]['induced_dipoles'],dtype=float)
        for x in (f,u):
            if x.shape!=(5,) or not np.isfinite(x).all() or np.any(x<0):
                raise ValueError('Expected five finite nonnegative errors in archive order')
        return np.maximum(f,u), np.where(f>u,'force',np.where(f<u,'dipole','tie'))
    e, ed = extract('A80')
    p, pd = extract('A147')
    return [dict(frame=i, A80_driver=a, A147_driver=b, A80_joint=x, A147_joint=y,
                 ESP_minus_PME=x-y, ESP_lower=bool(x<y)) for i,a,b,x,y in zip(frames,ed,pd,e,p)]


def saved_joint():
    with (D/'scan_frames.csv').open() as f:
        scan = list(csv.DictReader(f))
    d = {}
    for grid,method in [(80,'ESP'),(147,'PME')]:
        selected = [r for r in scan if r['study']=='mesh' and int(r['grid'])==grid and r['method']==method]
        selected.sort(key=lambda r:int(r['frame']))
        if [int(r['frame']) for r in selected]!=list(range(15,20)):
            raise ValueError('Expected exactly one record per frame and grid')
        d['A'+str(grid)] = {k:[float(r[k]) for r in selected] for k in ['affected_force','induced_dipoles']}
    return paired_joint(d)


def show_joint(rows, label, saved=None):
    print(label, 'frame A80_driver A147_driver J80 J147 J80-J147 change_in_gap')
    for i,row in enumerate(rows):
        gap = row['ESP_minus_PME']
        change = '-' if saved is None else gap-saved[i]['ESP_minus_PME']
        print(label, row['frame'], row['A80_driver'], row['A147_driver'],
              row['A80_joint'], row['A147_joint'], gap, change)
    print(label, 'J80 < J147 on all five:',all(v['ESP_lower'] for v in rows),
          'both dipole-limited on all five:',all(v['A80_driver']==v['A147_driver']=='dipole' for v in rows))


def comparison(out):
    joint_inputs = {}
    solution_errors(out)
    with (D/'scan_frames.csv').open() as f:scan=list(csv.DictReader(f))
    candidates=[(k,'Aref',v[-1]) for k,v in water_settings().items()]
    for key,ref,grid in candidates+[('Hesp','R2',90),('Hpme','R2',None)]:
        if not (out/(key+'.npz')).exists():continue
        file=out/'Aref.npz' if ref=='Aref' else D/'h21_static/R2.npz'
        with np.load(out/(key+'.npz'),allow_pickle=False) as x,np.load(file,allow_pickle=False) as y:
            for k in ['affected_force','induced_dipoles','total_force']:
                norm=lambda v:np.linalg.norm(v.reshape(5,-1),axis=1)
                z=norm(x[k]-y[k])/norm(y[k])
                assert np.all(np.isfinite(z))
                print(key,k,'new maximum',max(z))
                if ref=='Aref':
                    records=[r for r in scan if r['study']=='mesh' and int(r['grid'])==grid]
                    assert [int(r['frame']) for r in records]==list(range(15,20))
                    if key in ('A80','A147'):
                        joint_inputs.setdefault(key,{})[k] = z
                    delta=z-np.array([float(r[k]) for r in records])
                    print('  frame, new RRMS, difference from archive')
                    for r,rr,dd in zip(records,z,delta):print(' ',r['frame'],rr,dd)
                    print('  largest deviation from archived RRMS',max(abs(delta)))
    if len(joint_inputs)==2:
        show_joint(paired_joint(joint_inputs),'replay',saved_joint())
    elif joint_inputs:
        print('No paired result. Need A80 and A147 in the same output directory.')


if __name__=='__main__':
    verify()
    water_settings()
    show_joint(saved_joint(),'archive')
    if len(sys.argv)==3 and sys.argv[1]=='--tree':check_tree(Path(sys.argv[2]))
    elif len(sys.argv)==3 and sys.argv[1]=='--compare':comparison(Path(sys.argv[2]))
    elif len(sys.argv)>1:raise SystemExit('check.py [--tree PATCHED_A_SOURCE | --compare OUTPUT_DIR]')
