"""Build one isolated CUDA prefix on Linux. Never installs into site-packages."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def find_cuda(value):
    """Require the developer toolkit, including the link stub for a CPU build node."""
    home = value or os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if not home:
        nvcc = shutil.which('nvcc')
        if nvcc:
            home = Path(nvcc).resolve().parents[1]
    if not home:
        raise ValueError('Specify --cuda-home or set CUDA_HOME to the toolkit root')
    home = Path(home).expanduser().resolve()
    if not (home/'bin/nvcc').is_file() or not (home/'include/cuda.h').is_file():
        raise ValueError(f'Incomplete CUDA development kit at {home}')
    for directory in (home/'lib64',home/'targets/x86_64-linux/lib',home/'lib'):
        if all((directory/f).is_file() for f in ['libnvrtc.so','libcufft.so','stubs/libcuda.so']):
            return home,directory
    raise ValueError('Missing NVRTC, cuFFT or libcuda development stub')


def options(home, prefix):
    return ['-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_INSTALL_PREFIX={prefix}',
            '-DBUILD_TESTING=OFF', '-DOPENMM_BUILD_CUDA_LIB=ON',
            f'-DCUDAToolkit_ROOT={home}', '-DOPENMM_BUILD_PYTHON_WRAPPERS=ON',
            '-DOPENMM_BUILD_AMOEBA_PLUGIN=ON', '-DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF',
            '-DOPENMM_BUILD_OPENCL_LIB=OFF', '-DOPENMM_BUILD_HIP_LIB=OFF',
            '-DOPENMM_BUILD_CPU_LIB=OFF', '-DOPENMM_BUILD_EXAMPLES=OFF',
            f'-DPYTHON_EXECUTABLE={sys.executable}']


def require_fresh(path):
    if path.exists() or path.is_symlink():
        raise ValueError(f'Use a new installation prefix: {path}')
    if ';' in str(path) or ':' in str(path):
        raise ValueError('Avoid path-list separators in the installation prefix')


def build(args, root, prepare):
    require_fresh(args.prefix)
    prefix = args.prefix.expanduser().resolve()
    require_fresh(prefix)
    if sys.platform!='linux':
        raise ValueError('This CUDA build recipe targets Linux')
    if not 1<=args.jobs<=128:
        raise ValueError('--jobs must be between 1 and 128')
    home,cu_lib = find_cuda(args.cuda_home)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith('OPENMM_') or key in ('PYTHONPATH','PYTHONHOME'):
            del env[key]
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', CUDA_HOME=str(home),
               CFLAGS='-O2 -g0', CXXFLAGS='-O2 -g0')
    if any(shutil.which(app) is None for app in ('cmake','swig','doxygen')):
        raise ValueError('CMake, SWIG and Doxygen must be on PATH')
    with tempfile.TemporaryDirectory(prefix='esp-cuda-') as scratch:
        work = Path(scratch)
        src,b = work/'source',work/'build'
        def run(cmd,cwd=work):
            subprocess.run(list(map(str,cmd)),cwd=cwd,env=env,check=True)
        run([sys.executable,'-c','import setuptools, numpy, Cython'])
        run([home/'bin/nvcc','--version'])
        prepare(args.model,src,root)
        run(['cmake','-S',src,'-B',b,*options(home,prefix)])
        if args.configure_only:
            print('Configuration passed. No plugin or Python module was installed.')
            return
        run(['cmake','--build',b,'--parallel',args.jobs])
        prefix.mkdir(parents=True,exist_ok=False)
        run(['cmake','--install',b])
        lib = prefix/'lib'
        plugins = lib/'plugins'
        for name in ('libOpenMMCUDA.so','libOpenMMAmoebaCUDA.so'):
            if not (plugins/name).is_file():
                raise ValueError(f'Missing CUDA plugin: {name}')
        env.update(OPENMM_LIB_PATH=str(lib),OPENMM_INCLUDE_PATH=str(prefix/'include'),
                   OPENMM_PLUGIN_DIR=str(plugins),
                   LD_LIBRARY_PATH=os.pathsep.join(map(str,[lib,plugins,cu_lib]+
                         ([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))))
        package = prefix/'python'
        run([sys.executable,'setup.py','build','--build-lib',package,'--parallel',
             min(args.jobs,2)],b/'python')
        env['PYTHONPATH']=str(package)
        run([sys.executable,'-c',"""
import openmm as mm,os
from pathlib import Path
assert mm.__version__.split('.')[:2]==['8','5']
assert Path(mm.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']).resolve())
for cls in [mm.AmoebaMultipoleForce,mm.HippoNonbondedForce]:
    f=cls()
    f.setReciprocalSpaceKernelType(cls.ESPKernel)
    assert f.getReciprocalSpaceKernelType()==cls.ESPKernel
print('Bindings and Reference platform loaded',mm.Platform.getPlatformByName('Reference').getName())
"""])
        def sha(f):
            with f.open('rb') as stream:
                return hashlib.file_digest(stream,'sha256').hexdigest()
        hashes = {str(p.relative_to(prefix)):sha(p) for base in [lib,package]
                  for p in sorted(base.rglob('*.so'))}
        with (prefix/'build-record.json').open('x') as f:
            json.dump(dict(model=args.model,source_manifest=sha(root/'sources.json'),
                           python=sys.version.split()[0],libraries=hashes),f,indent=2)
        print(f'{args.model} installed in {prefix}. No CUDA context was requested.')

