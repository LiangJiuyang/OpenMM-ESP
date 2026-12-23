"""Build a separate copy of the archived AMOEBA plugin. Only extend the two host checks."""
from pathlib import Path
import json,hashlib,shutil
from esp_pol_c5 import amoeba_build as old
out=Path(__file__).resolve().parent
original=old.read(old.MANIFEST)
old.MANIFEST=out/'build.json'
old.PREFIX=out/'install'
def gate(name):
    return '('+' && '.join('std::abs(%s-%.1f)>1e-12'%(name,k/10) for k in range(6,13))+')'
t,b,d=old.GATES
old.GATES=[t,(*b[:2],b[2].replace('(std::abs(cutoffDistance-0.9) > 1e-12 && std::abs(cutoffDistance-0.7) > 1e-12)',gate('cutoffDistance'))),
              (*d[:2],d[2].replace('(std::abs(cutoff-.9)>1e-12 && std::abs(cutoff-.7)>1e-12)',gate('cutoff')))]
assert b[2]!=old.GATES[1][2] and d[2]!=old.GATES[2][2]
assert not old.PREFIX.exists()
try:
    wd=old.stage()
    data=old.read(wd/'build_inputs.json')
    data['inputs'][str(Path(__file__).resolve())]=old.sha(Path(__file__))
    old.write(wd/'build_inputs.json',data)
    changed=[]
    for key,v in original['rendered'].items():
        if v!=data['rendered'][key]:
            s=(wd/key).read_bytes()
            for j in (1,2):
                s=s.replace(old.GATES[j][2].encode(),[t,b,d][j][2].encode())
            assert hashlib.sha256(s).hexdigest()==v,key
            changed.append(Path(key).name)
    assert sorted(changed)==['AmoebaC3P5Coefficients.h','AmoebaCommonKernels.cpp'],changed
    old.compile_link(wd)
    old.install(wd)
    new=old.read(old.MANIFEST)
    assert original['table_sha256']==new['table_sha256']
    assert original['joint_checks']['profile_fingerprint']==new['joint_checks']['profile_fingerprint']
    print('OK. Only cutoff gates changed.',changed)
finally:
    for wd in old._work:
        if wd.parent==Path('/tmp') and wd.name.startswith('amoeba-a21-spline8-') and wd.is_dir():
            shutil.rmtree(wd)
