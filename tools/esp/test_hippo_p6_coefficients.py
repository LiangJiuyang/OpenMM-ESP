#!/usr/bin/env python3
"""CPU checks for packaged P6/H7 profiles, exact bn12 packing and source adapters.

portable checks the noncontracted host model; validated-host checks the historical
GNU 13.3 host-generated table bytes. Neither mode runs CUDA. Optional reference
comparison compiles the frozen research loaders under exactly the same flags.
All compiler products, emitted sources and mutated payloads are temporary.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from test_hippo_c3_coefficients import compiler_identity

ROOT=Path(__file__).resolve().parents[2]
COMMON=Path('plugins/amoeba/platforms/common/src')
EXPECTED={
    'H-21k': {'spread':['fnv1a64:a37da276ea716461','fnv1a64:77561309bde52cf9',
                       'fnv1a64:2d34ef52156f5195','fnv1a64:9e81ca107b4446ed'],
              'inv':'fnv1a64:8925605a8324652b'},
    'H-171k': {'spread':['fnv1a64:3883db5d619fb061','fnv1a64:1c05ebf817cf0495',
                        'fnv1a64:a7e9665aabec0219','fnv1a64:16fa27d20e3ec9f9'],
               'inv':'fnv1a64:148018037f9a351c'},
}

def run(command,env):
    q=subprocess.run(list(map(str,command)),capture_output=True,text=True,timeout=120,env=env)
    if q.returncode:
        raise AssertionError('Command failed: '+' '.join(map(str,command))+'\n'+q.stdout+q.stderr)
    return q.stdout


def block(text,name):
    start=text.index('DEVICE void '+name+'(')
    return text[start:text.index('\n}\n',start)+3]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,default=ROOT)
    p.add_argument('--staged-source-dir',type=Path)
    p.add_argument('--reference-source-dir',type=Path)
    p.add_argument('--compiler-profile',choices=('portable','validated-host'),default='portable')
    args=p.parse_args();root=args.source_dir.resolve();include=args.staged_source_dir or root/COMMON
    data=root/'wrappers/python/openmm/app/hippo_esp_presets'
    m=json.loads((data/'manifest.json').read_text())
    profiles=json.loads((root/'tools/esp/hippo_c3/coefficients/manifest.json').read_text())['compiler_profiles']
    selected=profiles[args.compiler_profile];flags=selected['flags']
    cxx=shlex.split(os.environ.get('CXX','c++'))
    env={k:v for k,v in os.environ.items() if not k.startswith('OPENMM_HIPPO_')}
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    identity=compiler_identity(cxx,env)
    if 'required_compiler_identity' in selected:
        assert identity==selected['required_compiler_identity'],('Wrong validated-host compiler',identity)
    pinned='required_compiler_identity' in selected or identity in selected.get('reference_compiler_identities',[])
    expected_narrow=('fnv1a64:6e2be789210a72a9' if args.compiler_profile=='validated-host'
                     else 'fnv1a64:7c3e1835ff42fc65') if pinned else 'compiler-specific'
    kernels=root/COMMON/'kernels';test=root/'tools/esp/hippo_c3'
    with tempfile.TemporaryDirectory(prefix='hippo_p6_presets_') as temporary:
        temporary=Path(temporary)
        def compile(source,output,includes=(),defines=(),compile_flags=None):
            return run(cxx+(compile_flags or flags)+list(defines)+
                       ['-I'+str(p) for p in includes]+[source,'-o',output],env)
        for name in ('TestHippoNearCache','TestHippoNearPack'):
            exe=temporary/name
            compile(test/(name+'.cpp'),exe,[include])
            out=run([exe]+([kernels/'hippoComputeField.cc'] if name.endswith('Pack') else []),env)
            print(out.strip())
        probe=temporary/'p6_probe'
        defines=['-DHIPPO_EXPECTED_NARROW="'+expected_narrow+'"']
        compile(test/'TestHippoP6Presets.cpp',probe,[include],defines)
        reference=None
        if args.reference_source_dir:
            reference=temporary/'reference_probe'
            compile(test/'TestHippoP6Presets.cpp',reference,[args.reference_source_dir.resolve(),include],
                    defines+['-DHIPPO_P6_REFERENCE=1'])
        raw_field=(kernels/'hippoComputeField.cc').read_text()
        old=block(raw_field,'lookupEspScaleBn12').replace('lookupEspScaleBn12','legacyLookup')
        narrow=run([temporary/'TestHippoNearPack',kernels/'hippoComputeField.cc','--emit'],env)
        narrow=narrow.replace('lookupEspScaleBn12','narrowLookup')
        shader=(test/'TestHippoNearLookup.cpp.in').read_text()
        shader=shader.replace('INV_DX_VALUE',repr(4096/.7)).replace('OLD_SHADER',old).replace('NEW_SHADER',narrow)
        shader_path=temporary/'shader.cpp';shader_path.write_text(shader)
        shader_exes=[]
        for mode in ('off','fast'):
            exe=temporary/('shader_'+mode)
            compile(shader_path,exe,compile_flags=['-O2','-std=c++17','-ffp-contract='+mode])
            shader_exes.append(exe)
        for name in ('H-21k','H-171k'):
            case=m['presets'][name]
            payloads=[data/case[channel]['file'] for channel in ('coulomb','dispersion')]
            for channel,path in zip(('coulomb','dispersion'),payloads):
                assert hashlib.sha256(path.read_bytes()).hexdigest()==case[channel]['sha256'],'Packaged coefficient hash mismatch'
            out=temporary/name;out.mkdir()
            probe_args=[*payloads,case['coulomb_mesh'],case['dispersion_mesh'],kernels,out]
            actual=json.loads(run([probe,*probe_args],env))
            assert actual['spread']==EXPECTED[name]['spread'] and actual['inv']==EXPECTED[name]['inv'],'Loaded H7 buffer bytes changed'
            if reference:
                ref=temporary/(name+'_reference');ref.mkdir()
                oracle=json.loads(run([reference,*probe_args[:-1],ref],env))
                assert actual==oracle,'Frozen/public buffer parity failed under identical flags'
                for filename in ('pme.cc','espDispersion.cc','horner.h','bn0123.bin'):
                    assert (out/filename).read_bytes()==(ref/filename).read_bytes(),'Frozen/public assembled source or table parity failed: '+filename
            exe=temporary/(name+'_window')
            compile(test/'TestHippoH7Window.cpp',exe,[include,out])
            print(name+': '+run([exe,payloads[0]],env).strip())
            for exe in shader_exes:
                print(name+': '+exe.name+': '+run([exe,out/'bn0123.bin'],env).strip())
            # Parsing failures reject malformed shapes, FP32 overflow and nonfinite records.
            original=payloads[0].read_text()
            mutations=[('subcells 256','subcells 128'),('subcells 256','subcells 0'),
                       ('c_w 14.471','c_w nan')]
            for i,(old,new) in enumerate(mutations):
                assert old in original
                bad=temporary/('invalid-'+str(i)+'.txt');bad.write_text(original.replace(old,new,1))
                q=subprocess.run([str(probe),'--load-coulomb',str(bad)],env=env,capture_output=True,text=True,timeout=30)
                assert q.returncode!=0,'Malformed H7 payload was accepted'
            lines=original.splitlines()
            for i,line in enumerate(lines):
                fields=line.split()
                if fields and fields[0]=='spread':
                    fields[2]='1e300';lines[i]=' '.join(fields);break
            bad=temporary/'overflow.txt';bad.write_text('\n'.join(lines)+'\n')
            q=subprocess.run([str(probe),'--load-coulomb',str(bad)],env=env,capture_output=True,text=True,timeout=30)
            assert q.returncode!=0 and 'FP32 range' in q.stderr,'FP32 overflow guard regressed'
            print(name+': narrow table '+actual['narrow']+'; loaded H7 buffers, strict gates and source adapters checked')
    print('PASS: '+args.compiler_profile+' P6/H7 presets, 12 cache and 13 pack contracts; no GPU Context or execution')
    print('Compiler context: '+json.dumps(dict(command=cxx,identity=identity,flags=flags),sort_keys=True))

if __name__=='__main__': main()
