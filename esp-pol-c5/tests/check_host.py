"""Check shared AMOEBA and HIPPO host code on a C++ compiler without CUDA."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import subprocess


def host_compile(tree, work, cxx):
    """Generate kernel text using OpenMM's own encoder and parse both host translation units."""
    tree = tree.resolve()
    module = tree/'cmake_modules/EncodeKernelFiles.cmake'
    plugin = tree/'plugins/amoeba'
    common = plugin/'platforms/common/src'
    for src, name in [(tree/'platforms/common/src','CommonKernelSources'),
                      (common,'CommonAmoebaKernelSources')]:
        subprocess.run(['cmake','-D',f'KERNEL_SOURCE_DIR={src}', '-D',f'KERNELS_CPP={work/name}.cpp',
                        '-D',f'KERNELS_H={work/name}.h','-D',f'KERNEL_SOURCE_CLASS={name}',
                        '-D','KERNEL_FILE_EXTENSION=cc','-P',str(module)],check=True,cwd=work)
    includes = [work, common, tree/'platforms/common/include',tree/'platforms/reference/include',
                tree/'platforms/reference/src',tree/'platforms/reference/src/SimTKReference',
                plugin/'include',plugin/'openmmapi/include',plugin/'serialization/include',
                tree/'openmmapi/include',tree/'olla/include',tree/'serialization/include',
                *sorted(tree.glob('libraries/*/include'))]
    for name in ('AmoebaCommonKernels','HippoCommonKernels'):
        subprocess.run([cxx,'-std=c++17','-fsyntax-only',*['-I'+str(p) for p in includes],
                        str(common/(name+'.cpp'))],check=True,cwd=work)
        print(f'{tree.name}/{name} host syntax checked',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trees',nargs='+',type=Path)
    parser.add_argument('--cxx',default=os.environ.get('CXX','c++'))
    options=parser.parse_args()
    for path in options.trees:
        with TemporaryDirectory() as work:
            host_compile(path,Path(work),options.cxx)

