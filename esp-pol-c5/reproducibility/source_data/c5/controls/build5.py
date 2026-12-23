"""Compile the A-21k mixed-stencil trial into a private prefix."""
import numpy as np,shutil,subprocess
from pathlib import Path
from unittest.mock import patch
from esp_pol_c5 import amoeba_build as old
import mixed,parity
out=Path(__file__).resolve().parent
original=old.read(old.MANIFEST)
old.MANIFEST=out/'build.json'
old.PREFIX=out/'install'
def gate(name):
    return '('+' && '.join('std::abs(%s-%.2f)>1e-12'%(name,k/100) for k in (55,60,70,80,90,120))+')'
t,b,d=old.GATES
old.GATES=[t,(*b[:2],b[2].replace('(std::abs(cutoffDistance-0.9) > 1e-12 && std::abs(cutoffDistance-0.7) > 1e-12)',gate('cutoffDistance'))),
              (*d[:2],d[2].replace('(std::abs(cutoff-.9)>1e-12 && std::abs(cutoff-.7)>1e-12)',gate('cutoff')))]
assert b[2]!=old.GATES[1][2] and d[2]!=old.GATES[2][2]
assert not old.PREFIX.exists()
B=old.build
c5=B.design.c5
base=old.joint.window.PROFILE
profile=out/'charge.profile'
h8=B.h8
near=out/'charge.h'
audit=out/'charge.json'
finger=h8.h11.fnv
if not profile.exists():
    psi=np.loadtxt(out/'charge.leg')
    rad,spec=c5.fit_runtime(psi)
    c5.emit_profile(base,profile,psi,rad,spec,'A21ChargeFitC5')
    old.write(out/'charge-source.json',{'profile_sha256':old.sha(profile)})
assert old.read(out/'charge-source.json')['profile_sha256']==old.sha(profile)
with patch.object(B.design,'CONTROL',base):
    check=B.design.check_profile(profile,5)
assert max(check["cutoff_relative_near_radials"])<1e-10 and max(check["force_finite_difference_peak_scaled_errors"])<2e-9
print('charge scalar',max(check["cutoff_relative_near_radials"]),max(check["force_finite_difference_peak_scaled_errors"]))
if not audit.exists():
    with patch.multiple(h8,OUT=out,TABLE=near,AUDIT=audit),patch.multiple(h8.h11,PROFILE=profile,AUDIT=out/'charge-source.json'):
        h8.fit_table()
cfg=old.read(audit)
assert cfg['table_sha256']==old.sha(near) and cfg['profile_sha256']==old.sha(profile)
assert finger(profile.read_bytes()) in near.read_text() and cfg['table_fingerprint'] in near.read_text()
print('new spline',cfg['table_fingerprint'])
try:
    wd=old.stage()
    data=old.read(wd/'build_inputs.json')
    for key,v in original['rendered'].items():
        if v!=data['rendered'][key]:
            s=(wd/key).read_bytes()
            for j in (1,2):
                s=s.replace(old.GATES[j][2].encode(),[t,b,d][j][2].encode())
            import hashlib
            assert hashlib.sha256(s).hexdigest()==v,key
    for file in [Path(__file__),Path(mixed.__file__),out/'P4Window.h',out/'charge.leg',near,profile,audit,Path(c5.__file__),Path(h8.__file__)]:
        data['inputs'][str(file)]=old.sha(file)
    ov=wd/B.parent.COMMON
    src=B.parent.SOURCE/B.parent.COMMON
    F,H,R=[ov/x for x in ('AmoebaCommonKernels.cpp','AmoebaCommonKernels.h','HippoC3Coefficients.h')]
    if not H.exists():
        data['inputs'][str(src/H.name)]=old.sha(src/H.name)
        shutil.copy2(src/H.name,H)
    assert all(x.is_file() and not x.is_symlink() for x in (F,H,R))
    rendered=mixed.host(F.read_text(),H.read_text(),R.read_text(),finger(profile.read_bytes()))
    kernel=src/'kernels/multipolePme.cc'
    fv,hv=parity.apply(rendered[0],rendered[1],kernel.read_text())
    assert old.sha(kernel)==data['inputs'][str(kernel)]
    data['inputs'][str(Path(parity.__file__))]=old.sha(parity.__file__)
    for file,text in zip((F,H,R),(fv,hv,rendered[2])):file.write_text(text)
    shutil.copy2(out/'P4Window.h',ov/'P4Window.h')
    (ov/'ChargeTable.h').write_text(near.read_text().replace('namespace hippoC5NearData','namespace chargeNearData'))
    for file in (F,H,R,ov/'P4Window.h',ov/'ChargeTable.h'):
        data['rendered'][str(file.relative_to(wd))]=old.sha(file)
    for cmd in data['commands']:
        cmd[1:1]=['-I'+str(ov)]
    old.write(wd/'build_inputs.json',data)
    probe=wd/'joint_window'
    # Rebuild the loader against both exact-file gates before linking.
    subprocess.run([data['commands'][0][0],'-std=c++17','-I'+str(ov),'-I'+str(src),str(wd/'joint_window.cpp'),'-o',str(probe)],check=True)
    tested=[subprocess.check_output([str(probe),str(file),'1']) for file in (base,profile)]
    assert tested[0]==tested[1]
    print('both P5 windows agree, linking')
    old.compile_link(wd)
    old.install(wd)
    new=old.read(old.MANIFEST)
    assert original['table_sha256']==new['table_sha256']
    assert original['joint_checks']['profile_fingerprint']==new['joint_checks']['profile_fingerprint']
    print('seven controls CPU build complete',new['joint_checks'])
finally:
    for wd in old._work:
        if wd.parent==Path('/tmp') and wd.name.startswith('amoeba-a21-spline8-') and wd.is_dir():
            shutil.rmtree(wd)
