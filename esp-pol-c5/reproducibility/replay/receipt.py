"""Checks for archived plugin messages and new single-process CUDA replays."""
from pathlib import Path
from contextlib import contextmanager
import os, json, hashlib, tempfile, sys
D=Path(__file__).resolve().parents[1]/'source_data/c5'
C=D/'implementation/amoeba_c5_validation/coulomb/spline8'
TAG='AMOEBA_ESP_C3_CONFIG '

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fingerprint(path):
    x=14695981039346656037
    for v in path.read_bytes():
        x=((x^v)*1099511628211)&0xffffffffffffffff
    return 'fnv1a64:%016x'%x

def profiles():
    records=json.loads((D/'record_sha256.json').read_text())
    files={}
    for mask in ['A21*','H21*C12*','H21*D6*']:
        f,=(D/'profiles').glob(mask)
        expected,=[v for k,v in records.items() if k.endswith('/'+f.name)]
        require(sha(f)==expected, 'Changed input profile '+f.name)
        files[mask]=f
    return files

def test_amoeba(record, n, cutoff):
    a=profiles()['A21*']
    table=json.loads((C/'coefficients.json').read_text())
    require(sha(C/'C5NearTableData.h')==table['table_sha256'],'Wrong table header')
    require(Path(record['coefficient_path']).name==a.name,'Wrong profile name')
    expected=dict(P_charge=5,scalar_smoothness=5,window_endpoint_order=5,
        window_degree=7,subcells=16,electrostatic_grid=[n]*3,cutoff_nm=cutoff,
        q_cut=18,c_s=14.471,c_w=12.432,near_mode='spline8',table_points=1024,
        spline_fingerprint=table['table_fingerprint'],readback_exact=True,
        loaded_file_fingerprint=fingerprint(a),
        coefficient_id=a.read_text().splitlines()[1].split()[1])
    for field,value in expected.items():
        require(record.get(field)==value, 'Plugin configuration mismatch for '+field)
    require(record['readback_exact'] is True,'Missing exact buffer readback')

@contextmanager
def messages():
    """The AMOEBA C++ plugin prints to fd 2. Use in the isolated command only."""
    rows=[]
    sys.stderr.flush()
    with tempfile.TemporaryFile() as tmp:
        saved=os.dup(2)
        try:
            os.dup2(tmp.fileno(),2)
            yield rows
        finally:
            sys.stderr.flush()
            os.dup2(saved,2)
            os.close(saved)
            tmp.seek(0)
            log=tmp.read().decode(errors='replace')
            sys.stderr.write(log)
            sys.stderr.flush()
        rows.extend(json.loads(line[len(TAG):]) for line in log.splitlines() if line.startswith(TAG))

def grids(force, context, method, n, dispersion=None):
    require(force.getReciprocalSpaceKernelType()==getattr(force,method+'Kernel'),'Wrong method')
    def mesh(vals, expected):
        xyz=[int(v) for v in vals[1:]]
        require(xyz==[expected]*3, f'Expected {expected} on all axes, read {xyz}')
        return xyz
    out={'electrostatics':mesh(force.getPMEParametersInContext(context),n)}
    if dispersion is not None:
        out['dispersion']=mesh(force.getDPMEParametersInContext(context),dispersion)
    return out

def receipt(key, method, n, force, context, rows):
    info=grids(force,context,method,n,{'Hesp':42,'Hpme':96}.get(key))
    if method=='ESP' and not key.startswith('H'):
        require(len(rows)==1,'Expected one AMOEBA readback per new CUDA context')
        test_amoeba(rows[0], n, 0.7 if key.startswith('L07') else 0.9)
        info['AMOEBA_readback']=dict(rows[0],coefficient_path=Path(rows[0]['coefficient_path']).name)
    else:
        require(not rows,'Unexpected AMOEBA ESP log in '+key)
    paths={Path(x.split()[-1]) for x in Path('/proc/self/maps').read_text().splitlines()
           if '/libOpenMMAmoebaCUDA.so' in x}
    plugin,=paths
    inputs={Path(v).name:sha(Path(v)) for k,v in os.environ.items()
            if k.startswith(('OPENMM_AMOEBA_ESP_', 'OPENMM_HIPPO_')) and k.endswith('_COEFFICIENTS')}
    info.update(key=key,method=method,input_sha256=inputs,cuda_plugin_sha256=sha(plugin))
    print('REPLAY_CONFIGURATION',json.dumps(info,sort_keys=True),flush=True)
    return info
