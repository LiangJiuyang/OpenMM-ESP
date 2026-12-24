"""Portable HIPPO ESP presets and a scoped CUDA Context factory.

The integrated factory selects PME-accuracy P5 meshes from the periodic cell. See docs/esp/HIPPO_P5_PRESETS.md for the validation scope.
"""

from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import types

import openmm

__all__ = ['create_hippo_esp_context', 'createHippoEspContext']
_DATA_DIR = Path(__file__).resolve().with_name('hippo_esp_presets')
# The canonical source is installed under two module names. Publish a fully
# initialized state atomically so their environment scopes share one RLock.
_state_name = '_openmm_hippo_esp_preset_state'
_new_state = types.ModuleType(_state_name)
_new_state.lock = threading.RLock()
_ENVIRONMENT_LOCK = sys.modules.setdefault(_state_name, _new_state).lock
del _new_state


def _properties(properties):
    if properties is not None and not isinstance(properties, Mapping):
        raise TypeError('properties must be a mapping of CUDA property names to values')
    result = {} if properties is None else dict(properties)
    # Accept CUDA's legacy aliases without permitting conflicting settings.
    for alias, canonical in (('CudaPrecision','Precision'), ('CudaDeviceIndex','DeviceIndex'),
                             ('CudaUseCpuPme','UseCpuPme')):
        if alias in result:
            if canonical in result and str(result[canonical]) != str(result[alias]):
                raise ValueError('conflicting CUDA properties: '+canonical+' and '+alias)
            result[canonical] = result.pop(alias)
    result.setdefault('Precision', 'mixed')
    result.setdefault('DeviceIndex', '0')
    result.setdefault('UseCpuPme', 'false')
    if str(result['Precision']).lower() != 'mixed':
        raise ValueError('HIPPO ESP presets require CUDA Precision=mixed')
    device = str(result['DeviceIndex'])
    if not re.fullmatch(r'[0-9]+', device):
        raise ValueError('HIPPO ESP presets require one CUDA DeviceIndex, for example "0" or "2"')
    if str(result['UseCpuPme']).lower() not in ('false', '0'):
        raise ValueError('HIPPO ESP presets require UseCpuPme=false')
    result.update(Precision='mixed', DeviceIndex=device, UseCpuPme='false')
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in result.items()):
        raise TypeError('CUDA properties must have string names and values')
    return result


def _verify_resources(resources):
    for path, expected in resources:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('HIPPO ESP preset coefficient SHA-256 mismatch: '+path.name)


def _preset(system, preset, accuracy=None, *, automatic_mesh=False):
    if not isinstance(preset, str):
        raise TypeError('preset must be a string')
    manifest = json.loads((_DATA_DIR/'manifest.json').read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('unsupported HIPPO ESP preset manifest schema')
    presets = manifest['presets']
    if automatic_mesh:
        # Both scalar/window functions are geometry independent. The native kernel
        # selects and compensates each axis when it initializes the Context.
        preset = 'H-21k-P5'
    elif preset == 'auto':
        preset = manifest['default_presets'].get(str(system.getNumParticles()))
        if preset is None:
            raise ValueError('auto HIPPO ESP presets recognize only 21480 or 171840 particles; '
                             'choose an explicit preset after qualifying any other system')
    if preset not in presets:
        raise ValueError('unknown HIPPO ESP preset '+repr(preset)+'; choose from '+', '.join(presets))
    selected = presets[preset]
    if accuracy is None:
        accuracy = 'pme' if preset in manifest['pme_accuracy'] else 'high'
    if accuracy == 'pme':
        standard = manifest['pme_accuracy'].get(preset)
        if standard is None:
            raise ValueError('PME accuracy is characterized for H-21k-P5 and H-171k-P5')
        selected = standard
    elif accuracy != 'high':
        raise ValueError("accuracy must be 'high' or 'pme'")
    if 'geometry' in selected and system.getNumParticles() != selected['particles']:
        raise ValueError('the periodic replica preset requires exactly 1374720 particles')
    resources = []
    root = _DATA_DIR.resolve()
    entries = [selected['coulomb'], selected['dispersion']]
    if automatic_mesh and accuracy == 'pme':
        tight = presets['H-21k-P5']
        entries.extend((tight['coulomb'], tight['dispersion']))
    for entry in entries:
        filename = entry['file']
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError('HIPPO ESP coefficient paths must be relative resource filenames')
        path = (root/filename).resolve()
        if path.parent != root:
            raise ValueError('HIPPO ESP coefficient resource escapes its package directory')
        resources.append((path, entry['sha256']))
    _verify_resources(resources)
    environment = {
        'OPENMM_HIPPO_C3_COEFFICIENTS':str(resources[0][0]),
        'OPENMM_HIPPO_C3_GRID':'auto' if automatic_mesh else str(selected['coulomb_mesh']),
        'OPENMM_HIPPO_C3_NEAR_MODE':'table',
        'OPENMM_HIPPO_D6_C3_COEFFICIENTS':str(resources[1][0]),
        'OPENMM_HIPPO_D6_C3_EVALUATOR':'hermite',
        'OPENMM_HIPPO_NEAR_CACHE':'equal',
        'OPENMM_HIPPO_NEAR_NARROW':'1',
    }
    if automatic_mesh:
        environment['OPENMM_HIPPO_C3_TIGHT_COEFFICIENTS'] = str(resources[2][0]) if accuracy == 'pme' else ''
        environment['OPENMM_HIPPO_D6_C3_TIGHT_COEFFICIENTS'] = str(resources[3][0]) if accuracy == 'pme' else ''
    return dict(selected, accuracy=accuracy, automatic_mesh=automatic_mesh), manifest['shared_settings'], environment, resources


@contextmanager
def _environment(values):
    # C++ reads these controls during Context initialization. Hold the lock for
    # the entire operation and restore absent variables as well as set values.
    with _ENVIRONMENT_LOCK:
        previous = {key:os.environ.get(key) for key in values}
        try:
            os.environ.update(values)
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class _HippoEspContext(openmm.Context):
    def __init__(self, system, integrator, platform, properties, environment, resources):
        self._hippo_esp_environment = dict(environment)
        self._hippo_esp_resources = tuple(resources)
        with _environment(self._hippo_esp_environment):
            super().__init__(system, integrator, platform, properties)

    def reinitialize(self, preserveState=False):
        """Reinitialize with the same preset, then restore the ambient environment."""
        _verify_resources(self._hippo_esp_resources)
        with _environment(self._hippo_esp_environment):
            return super().reinitialize(preserveState)


def _configure(force, selected, settings):
    required = ('setESPParameters', 'setDispersionESPParameters',
                'setPMEParameters', 'setDPMEParameters', 'setReciprocalSpaceKernelType',
                'setCutoffDistance', 'setSwitchingDistance',
                'setEwaldErrorTolerance', 'setExtrapolationCoefficients')
    if not hasattr(force, 'ESPKernel') or any(not callable(getattr(force, name, None)) for name in required):
        raise TypeError('the HIPPO force lacks the ESP API; use the integrated build or openmmesp factory')
    if selected['automatic_mesh']:
        order, nx, ny, nz = force.getESPParameters()
        if order not in (0, 5):
            raise ValueError('automatic HIPPO C3 uses a width-five window; choose a named preset for another order')
    force.setPMEParameters(0, 0, 0, 0)
    force.setDPMEParameters(0, 0, 0, 0)
    force.setReciprocalSpaceKernelType(force.ESPKernel)
    if selected['automatic_mesh']:
        force.setESPParameters(5, nx, ny, nz)
        return
    g = selected['coulomb_mesh']
    force.setESPParameters(selected['coulomb_order'], g, g, g)
    g = selected['dispersion_mesh']
    force.setDispersionESPParameters(g, g, g)
    force.setCutoffDistance(settings['cutoff_nm'])
    force.setSwitchingDistance(settings['switching_distance_nm'])
    force.setEwaldErrorTolerance(settings['ewald_error_tolerance'])
    force.setExtrapolationCoefficients(settings['extrapolation_coefficients'])


def _create_hippo_esp_context(system, integrator, preset='auto', properties=None,
                             *, accuracy='high', convert_force=None, hippo_force_type=None, cast_force=None, automatic_mesh=False):
    # The integrated factory and the plugin pass the requested tier, including None for the preset default.
    properties = _properties(properties)
    selected, settings, environment, resources = _preset(system, preset, accuracy, automatic_mesh=automatic_mesh)
    if selected['accuracy'] == 'pme':
        if properties.setdefault('HippoDamping', 'Standard').lower() != 'standard':
            raise ValueError("accuracy='pme' requires HippoDamping='Standard'. Use accuracy='high' for Auto or Accurate.")
    elif properties.get('HippoDamping', '').lower() == 'standard':
        raise ValueError("select accuracy='pme' to use Standard damping in a preset")
    platform = openmm.Platform.getPlatformByName('CUDA')
    if selected['accuracy'] == 'high':
        # The default of the platform is Standard.
        properties.setdefault('HippoDamping', 'Accurate')
    if properties['HippoDamping'].lower() not in ('accurate', 'auto', 'standard'):
        raise ValueError('HippoDamping must be Accurate, Auto or Standard')
    if 'HippoDamping' not in platform.getPropertyNames():
        # Official OpenMM does not have this property. The kernels of the plugin read the setting from the environment.
        environment['OPENMM_HIPPO_DAMPING'] = properties.pop('HippoDamping').capitalize()
    unknown = set(properties).difference(platform.getPropertyNames())
    if unknown:
        raise ValueError('unknown CUDA properties: '+', '.join(sorted(unknown)))
    force_type = openmm.HippoNonbondedForce if hippo_force_type is None else hippo_force_type
    candidates = []
    for index, force in enumerate(system.getForces()):
        if isinstance(force, (openmm.HippoNonbondedForce, force_type)):
            candidates.append((index, force))
        elif cast_force is not None:
            # Stock OpenMM can expose an external plugin force as a base Force
            # proxy, including after XML deserialization. Discover it without
            # converting it or changing the System's ownership/order.
            typed = cast_force(force)
            if typed is not None:
                if not isinstance(typed, force_type):
                    raise TypeError('HIPPO cast did not return the expected ESP force type')
                candidates.append((index, typed))
    if len(candidates) != 1:
        raise ValueError('a HIPPO ESP preset requires exactly one HIPPO force in the System')
    index, source = candidates[0]
    if source.getNonbondedMethod() != source.PME:
        raise ValueError('HIPPO ESP presets require the periodic PME nonbonded method')
    force = source
    if convert_force is not None and not isinstance(source, force_type):
        force = convert_force(source)
        if not isinstance(force, force_type):
            raise TypeError('HIPPO conversion did not return the expected ESP force type')
    _configure(force, selected, settings)
    if force is not source:
        # Configure the detached replacement first. Never convert AMOEBA forces.
        initial_count = system.getNumForces()
        try:
            system.addForce(force)
        except Exception:
            while system.getNumForces() > initial_count:
                system.removeForce(system.getNumForces()-1)
            raise
        system.removeForce(index)
    return _HippoEspContext(system, integrator, platform, properties, environment, resources)


def create_hippo_esp_context(system, integrator, preset='auto', properties=None, *, accuracy=None):
    """Create a CUDA mixed-precision Context using a periodic HIPPO ESP preset.

    With preset='auto', the default accuracy='pme' selects width-five C3
    Coulomb and dispersion meshes from the box, cutoff and Ewald tolerance.
    The cutoff, switching distance and polarization model are taken from the
    force. Pass accuracy='high' for the finer C3 profile. Explicitly named
    presets reproduce their benchmark settings.

    This selects ESP with the preset's window order on the System's HIPPO force.
    The coefficients of the preset belong only to the returned Context. Another
    Context of this System, or of a copy loaded from XML, uses the plain window
    of the same order, which is much less accurate. Call this function again, or
    select order seven and automatic meshes with force.setESPParameters(7, 0, 0, 0)
    and force.setDispersionESPParameters(0, 0, 0).
    """
    return _create_hippo_esp_context(system, integrator, preset, properties, accuracy=accuracy,
                                    automatic_mesh=(preset == 'auto'))


createHippoEspContext = create_hippo_esp_context
