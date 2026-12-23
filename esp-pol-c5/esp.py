"""Verify, build or export ESP-POL and select C3 or C5 for polarizable water."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ('amoeba', 'hippo', 'cutoffs', 'p4', 'controls')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inside(root, name):
    candidate = root / name
    if (not name or Path(name).is_absolute() or '..' in Path(name).parts
            or candidate.is_symlink() or not candidate.resolve().is_relative_to(root.resolve())):
        raise ValueError(f'Unsafe path {name!r}')
    return candidate


def source_input(root, name):
    """Resolve a pinned path from the standalone bundle or the integrated tree.

    The Git checkout carries only files specific to this implementation.
    Shared source paths are explicitly listed and verified by digest. An
    existing file in the local tree is never replaced by a fallback.
    """
    path = inside(root, name)
    if path.exists():
        return path
    if root == ROOT / 'OpenMM':
        relative = name
    elif root == ROOT and name.startswith('OpenMM/'):
        relative = name[len('OpenMM/'):]
    else:
        return path
    if relative in shared_sources(ROOT):
        return inside(ROOT.parent, relative)
    return path


@lru_cache(maxsize=2)
def shared_sources(root):
    mapping = root / 'shared-openmm.txt'
    if not mapping.is_file():
        return frozenset()
    if mapping.is_symlink():
        raise ValueError('Unexpected symlink in the shared source list')
    return frozenset(mapping.read_text(encoding='utf-8').splitlines())


def checked(root, name, expected):
    path = source_input(root, name)
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f'File missing or changed: {path}')
    return path


def manifest(root, name):
    """Verify a file index and return the resolved sources and expected digests."""
    path = root / name
    if not path.is_file():
        raise ValueError(f'Missing {name}. Extract the matching archive beside esp.py.')
    entries = json.loads(path.read_text())
    if not entries:
        raise ValueError(f'Empty manifest: {name}')
    files = {rel: (checked(root, rel, digest), digest) for rel, digest in entries.items()}
    print(f'{len(files)} files verified ({name}).')
    return files


def prepare(model, output, root=ROOT):
    """Copy only verified sources into a new tree, without patching a checkout."""
    if model not in MODELS:
        raise ValueError(f'Unknown source variant {model}')
    if output.is_symlink() or output.exists():
        raise ValueError(f'Output must be a new directory: {output}')
    index = json.loads((root / 'sources.json').read_text())
    files = {k: (root / 'OpenMM', v) for k, v in index['amoeba']['files'].items()}
    if model != 'amoeba':
        for name in index[model]['omit']:
            files.pop(name)
        for name, digest in index[model]['files'].items():
            files[name] = (root / 'variants' / model, digest)
    if 'CMakeLists.txt' not in files:
        raise ValueError('Missing CMake project')
    verified = {rel: (checked(base, rel, digest), digest)
                for rel, (base, digest) in files.items()}
    output.mkdir(parents=True)
    try:
        for relative, (source, digest) in verified.items():
            target = inside(output, relative)
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(source, target)
            if sha256(target) != digest:
                raise ValueError(f'Copy verification failed for {relative}')
    except Exception:
        # This directory was allocated by this call alone.
        shutil.rmtree(output)
        raise
    print(f'{model}: {len(files)} verified files in {output}')


def export_code(output, root=ROOT):
    """Make a complete code ZIP from the indexed files only, in stable order."""
    if output.exists() or output.is_symlink():
        raise ValueError(f'Use a new archive name: {output}')
    index = root / 'code-files.json'
    paths = manifest(root, index.name)
    paths[index.name] = (index, sha256(index))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/'candidate.zip'
        with zipfile.ZipFile(staged, 'x') as archive:
            for name, (source, _) in sorted(paths.items()):
                info = zipfile.ZipInfo('esp-pol-c5/'+name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                executable = name.endswith(('.sh', '.sbatch'))
                info.external_attr = (0o100755 if executable else 0o100644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                with source.open('rb') as src, archive.open(info, 'w') as dst:
                    shutil.copyfileobj(src, dst, length=1024*1024)
        with zipfile.ZipFile(staged) as archive:
            if len(archive.infolist()) != len(paths):
                raise ValueError('Unexpected archive size')
            for name, (_, expected) in paths.items():
                with archive.open('esp-pol-c5/'+name) as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                        raise ValueError(f'Archive verification failed for {name}')
        # Linking in the destination directory is atomic and never overwrites.
        os.link(staged, output)
    print(f'{sha256(output)}  {output}')


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    md = sub.add_parser('run', help='choose a C3 or C5 profile for the 21k water tests')
    md.add_argument('--model', choices=('amoeba', 'hippo'), type=str.lower, required=True)
    md.add_argument('--smoothness', choices=('C3', 'C5'), type=str.upper, required=True)
    md.add_argument('--prefix', type=Path, help='parent of the amoeba/ and hippo/ installations')
    md.add_argument('--output', type=Path, help='new directory for the state and receipt')
    md.add_argument('--system', type=Path, help='compatible System XML, default archived water')
    md.add_argument('--state', type=Path, help='matching starting State XML')
    md.add_argument('--steps', type=int, default=10, help='1 fs Verlet steps, default 10')
    mode = md.add_mutually_exclusive_group()
    mode.add_argument('--show', action='store_true', help='inspect profiles without OpenMM or a GPU')
    mode.add_argument('--check', action='store_true', help='check five archived frames before integration')
    bundle = sub.add_parser('export', help='write and verify a self-contained code archive')
    bundle.add_argument('output', type=Path, help='a new ZIP file outside the checkout')
    source = sub.add_parser('sources', help='prepare a standalone OpenMM source tree')
    source.add_argument('model', choices=MODELS)
    source.add_argument('output', type=Path)
    cuda = sub.add_parser('build-cuda', help='build a private Linux OpenMM prefix without modifying site-packages')
    cuda.add_argument('model', choices=MODELS)
    cuda.add_argument('prefix', type=Path, help='new, unused install directory')
    cuda.add_argument('--cuda-home', type=Path, help='toolkit root, default CUDA_HOME')
    cuda.add_argument('--jobs', type=int, default=4)
    cuda.add_argument('--configure-only', action='store_true', help='check the dependencies and run CMake only')
    check = sub.add_parser('verify', help='validate integrity and recover Fig. 2a,b with no GPU')
    check.add_argument('--full', action='store_true', help='also reconstruct from raw vectors and job records')
    opts = cli.parse_args(argv)
    if sys.version_info < (3, 11) or not __debug__:
        cli.error('Use Python 3.11 or newer with assertions enabled.')
    try:
        if opts.action == 'export':
            export_code(opts.output, ROOT)
            return
        manifest(ROOT, 'code-files.json')
        if opts.action == 'run':
            from esp_pol import launch
            launch(opts)
            return
        if opts.action == 'sources':
            prepare(opts.model, opts.output)
            return
        if opts.action == 'build-cuda':
            from validation.build_cuda import build
            build(opts, ROOT, prepare)
            return
        from validation.verify import verify_tables, verify_raw
        verify_tables(ROOT / 'validation' / 'results')
        if opts.full:
            manifest(ROOT, 'data-files.json')
            verify_raw(ROOT)
            if (ROOT/'h100-files.json').exists() or (ROOT/'validation/h100').exists():
                manifest(ROOT, 'h100-files.json')
            else:
                print('No H100 supplement installed. Only the original data were checked.')
            from validation.evidence import check as check_sensitivity
            report = check_sensitivity(ROOT)
            for name in ('fixed','tuned','same_fit_five_vs_four'):
                low, high = report[name]['range']
                print(f"{name}: {report[name]['ratio']:.4f} (delete one pair: {low:.3f} to {high:.3f})")
    except (OSError, ValueError, KeyError, ImportError, AssertionError, subprocess.CalledProcessError) as exc:
        cli.exit(1, f'Check failed ({type(exc).__name__}): {exc}\n')


if __name__ == '__main__':
    main()

