"""Explicit C3/C5 choices for the periodic 21,480-atom ESP water tests.

Use one build per process. No CUDA context is opened on import.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading

from esp import ROOT, checked

C3 = 'OpenMM/wrappers/python/openmm/app/hippo_esp_presets/'
C5 = 'reproducibility/source_data/c5/profiles/'
SETS = {
    ('amoeba', 'C3'): ('amoeba', 'analytic', C3+'coulomb-H21-P5.txt'),
    ('amoeba', 'C5'): ('amoeba', 'spline8', C5+'A21_C5_C5_P5_N60.profile'),
    ('hippo', 'C3'): ('amoeba', 'table', C3+'coulomb-H21-P5.txt',
                      C3+'dispersion-H21-quartic-preset.txt'),
    ('hippo', 'C5'): ('hippo', 'c5-hermite', C5+'H21-C5-N90-C12.024-Q32-W14.profile',
                      C5+'H21-C5-D6-N42-cs11.5-B96.profile'),
}
_ENV = ('OPENMM_AMOEBA_ESP_', 'OPENMM_AMOEBA_BUFFERED147_', 'OPENMM_HIPPO_',
        'OPENMM_ESP_', 'HIPPO_C5_MULTIPOLE_DIAGNOSTIC')
_LOCK = threading.RLock()


def preset(model, smoothness):
    """Validate both endpoint orders and all file digests before loading a plugin."""
    key = (model.lower(), smoothness.upper())
    if key not in SETS:
        raise ValueError('Expected model amoeba or hippo and smoothness C3 or C5')
    build, near, *files = SETS[key]
    index = json.loads((ROOT/'code-files.json').read_text())
    paths = [checked(ROOT, f, index[f]) for f in files]
    for path in paths:
        with path.open() as stream:
            fields = [next(stream).split() for _ in range(10)]
        meta = {pair[0]:pair[1] for pair in fields if len(pair)==2}
        if (meta.get('scalar_smoothness') != key[1][-1]
                or meta.get('window_endpoint_order') != key[1][-1]
                or meta.get('P',meta.get('P_disp')) != '5'):
            raise ValueError('Inconsistent ESP profile: '+path.name)
    return dict(model=key[0], smoothness=key[1], build=build, near=near,
                cutoff_nm=.9 if key[0]=='amoeba' else .7,
                meshes=[80] if key[0]=='amoeba' else [90,42],
                profiles=paths, sha256=[index[f] for f in files])


def settings(spec):
    files = list(map(str, spec['profiles']))
    grid = str(spec['meshes'][0])
    if spec['model']=='amoeba':
        options = dict(OPENMM_AMOEBA_ESP_C3_COEFFICIENTS=files[0],
                       OPENMM_AMOEBA_ESP_C3_GRID=grid, OPENMM_AMOEBA_ESP_COULOMB_ANALYTIC='1')
        if spec['smoothness']=='C5':
            options['OPENMM_AMOEBA_ESP_COULOMB_SPLINE8']='1'
        return options
    c5 = spec['smoothness'] == 'C5'
    options = dict(OPENMM_HIPPO_C3_COEFFICIENTS=files[0], OPENMM_HIPPO_C3_GRID=grid,
                   OPENMM_HIPPO_C3_NEAR_MODE=spec['near'], OPENMM_HIPPO_NEAR_CACHE='equal',
                   OPENMM_HIPPO_D6_C3_COEFFICIENTS=files[1],
                   OPENMM_HIPPO_D6_C3_EVALUATOR='hermite', OPENMM_HIPPO_NEAR_NARROW='0' if c5 else '1')
    if c5:
        options.update(HIPPO_C5_MULTIPOLE_DIAGNOSTIC='1', OPENMM_HIPPO_PLAIN_ORDER='5',
                       OPENMM_HIPPO_PLAIN_GRID_SCALE='1', OPENMM_HIPPO_PLAIN_COULOMB_GRID_SCALE='1',
                       OPENMM_HIPPO_PLAIN_DISPERSION_GRID_SCALE='1', OPENMM_HIPPO_D6_SPREAD_MODE='z-lanes',
                       OPENMM_HIPPO_MEASURED_AD_UPDATES='0')
    return options


@contextlib.contextmanager
def environment(spec):
    """Scope the plugin's process-level options, including on initialization errors."""
    with _LOCK:
        saved = {k:v for k,v in os.environ.items() if k.startswith(_ENV)}
        try:
            for k in saved:
                del os.environ[k]
            os.environ.update(settings(spec))
            yield
        finally:
            for k in list(os.environ):
                if k.startswith(_ENV):
                    del os.environ[k]
            os.environ.update(saved)


def configure(force, spec, nm):
    """Configure the force before creating a CUDA context. Keep the supplied physics."""
    if force.getNonbondedMethod()!=force.PME or not hasattr(force,'ESPKernel'):
        raise ValueError('Use a periodic PME system and the matching ESP build')
    if abs(force.getCutoffDistance().value_in_unit(nm)-spec['cutoff_nm'])>1e-10:
        raise ValueError('Unexpected cutoff for the selected profile')
    if spec['model']=='amoeba':
        if force.getPolarizationType()!=force.Mutual:
            raise ValueError('A-21k requires mutual polarization')
        force.setAEwald(0)
        force.setPmeGridDimensions((0,0,0))
    else:
        if hasattr(force,'setESPParameters') != (spec['smoothness']=='C3'):
            raise ValueError('Wrong HIPPO build. Use the automatic prefix selector.')
        force.setPMEParameters(0,0,0,0)
        force.setDPMEParameters(0,0,0,0)
    force.setReciprocalSpaceKernelType(force.ESPKernel)
    force.setEwaldErrorTolerance(1e-5)
    if spec['model']=='hippo' and spec['smoothness']=='C3':
        charge, dispersion = spec['meshes']
        force.setESPParameters(5, charge, charge, charge)
        force.setDispersionESPParameters(dispersion, dispersion, dispersion)


def create_context(system, integrator, *, model, smoothness):
    """Return a mixed-precision ESP context on one CUDA device.

    Use a fresh System per context. The supplied force is configured in place.
    The scoped settings are reapplied by reinitialize(). System XML alone
    does not record the external coefficient profiles.
    """
    import openmm as mm
    from openmm import unit
    spec = preset(model, smoothness)
    cls = mm.AmoebaMultipoleForce if spec['model']=='amoeba' else mm.HippoNonbondedForce
    forces = [f for f in system.getForces() if isinstance(f,cls)]
    if len(forces)!=1 or system.getNumParticles()!=21480:
        raise ValueError('Expected the matching A-21k or H-21k water system')
    force = forces[0]
    configure(force,spec,unit.nanometer)

    class PolarizableContext(mm.Context):
        def reinitialize(self, preserveState=False):
            with environment(preset(model,smoothness)):
                super().reinitialize(preserveState)
                self.check_meshes()

        def check_meshes(self):
            read = [force.getPMEParametersInContext(self)]
            if spec['model']=='hippo':
                read.append(force.getDPMEParametersInContext(self))
            got = [list(x[1:]) for x in read]
            if got!=[[n]*3 for n in spec['meshes']]:
                raise ValueError('Unexpected active ESP meshes: '+repr(got))
            if self.getPlatform().getPropertyValue(self,'Precision')!='mixed':
                raise ValueError('ESP requires CUDA mixed precision here')

    with environment(spec):
        c = PolarizableContext(system, integrator, mm.Platform.getPlatformByName('CUDA'),
                               {'Precision':'mixed'})
        c.check_meshes()
    return c


def launch(opts):
    """Resolve a model-specific installation before importing any OpenMM module."""
    spec = preset(opts.model,opts.smoothness)
    view = dict(spec,profiles=[p.name for p in spec['profiles']])
    print(json.dumps(view,indent=2),flush=True)
    if opts.show:
        return
    if not opts.prefix or not opts.output or not 1<=opts.steps<=1000000000:
        raise ValueError('Supply --prefix, a fresh --output directory and positive --steps')
    if opts.output.exists() or opts.output.is_symlink():
        raise ValueError('Output directory already exists')
    if (opts.system is None)!=(opts.state is None) or (opts.check and opts.system):
        raise ValueError('Use both --system and --state, or --check with archived inputs')
    sub = (opts.prefix/spec['build']).resolve(strict=True)
    lib = sub/'lib'
    py = sub/'python'
    plugin = lib/'plugins/libOpenMMAmoebaCUDA.so'
    if not plugin.is_file() or not (py/'openmm/__init__.py').is_file():
        raise ValueError('Incomplete OpenMM installation: '+str(sub))
    child = {k:v for k,v in os.environ.items() if not k.startswith(('OPENMM_',)+_ENV)}
    child.update(OPENMM_LIB_PATH=str(lib),OPENMM_PLUGIN_DIR=str(plugin.parent),
                 PYTHONPATH=os.pathsep.join([str(ROOT),str(py)]),PYTHONNOUSERSITE='1',
                 LD_LIBRARY_PATH=os.pathsep.join([str(lib),str(plugin.parent)]+
                     ([child['LD_LIBRARY_PATH']] if child.get('LD_LIBRARY_PATH') else [])))
    args = [sys.executable,'-B','-m','validation.select_md',str(sub),
            spec['model'],spec['smoothness'],str(opts.steps),str(opts.output.resolve())]
    if opts.system:
        args.extend([str(opts.system.resolve(strict=True)),str(opts.state.resolve(strict=True))])
    elif opts.check:
        args.append('check')
    subprocess.run(args,env=child,cwd=ROOT,check=True)

