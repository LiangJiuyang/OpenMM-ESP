#!/usr/bin/env python3
"""Portable HIPPO preset contracts: stdlib/fake OpenMM only, no GPU Context."""
import ast
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import warnings
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT/'wrappers/python/openmm/app/hippopresets.py'
DATA = HELPER.parent/'hippo_esp_presets'
EXPECTED = {
    'H-21k': (21480, 42, 5, 42, 8.0,
              '7e2fd5cf0c9b293d13cb20146a6ee85ec87a9d5b719369d0ef907b3ed5e53f26',
              'c00a92eab01d8dc98c94e9fc5c78dd57aca3a2d758df2ce5b296bc2bece66616'),
    'H-171k': (171840, 81, 6, 80, 9.14819279331136,
              '0717fc6b3a964aa840e5199a4bcdbf20587301ed031b68cf64bbaf234659016d',
              '43f2c47ab4e78265ec5c440608d0eb0edd701c6f44dd5da01ed3c164df9d3180'),
}
ENV_KEYS = ('OPENMM_HIPPO_C3_COEFFICIENTS', 'OPENMM_HIPPO_C3_GRID',
            'OPENMM_HIPPO_C3_NEAR_MODE', 'OPENMM_HIPPO_D6_C3_COEFFICIENTS',
            'OPENMM_HIPPO_D6_C3_EVALUATOR', 'OPENMM_HIPPO_NEAR_CACHE',
            'OPENMM_HIPPO_NEAR_NARROW')


class Force:
    PME, NoCutoff, ESPKernel = 1, 0, 2
    def __init__(self):
        self.method = self.PME
        self.calls = []
    def getESPParameters(self): return (0, 0, 0, 0)
    def getNonbondedMethod(self): return self.method
    def __getattr__(self, name):
        if name.startswith('set'):
            return lambda *args: self.calls.append((name, args))
        raise AttributeError(name)


class ForceProxy:
    def __init__(self, force): self.force = force


class PluginForce(Force):
    @staticmethod
    def isinstance(force):
        return isinstance(force,PluginForce) or (isinstance(force,ForceProxy) and isinstance(force.force,PluginForce))
    @staticmethod
    def cast(force):
        if not PluginForce.isinstance(force): raise TypeError('not a plugin HIPPO force')
        return force.force if isinstance(force,ForceProxy) else force


class AmoebaForce: pass


class System:
    def __init__(self, n=21480, force=None):
        self.n = n
        self.forces = [force if force is not None else Force(), AmoebaForce()]
    def getNumParticles(self): return self.n
    def getForces(self): return tuple(self.forces)
    def getNumForces(self): return len(self.forces)
    def addForce(self, force): self.forces.append(force)
    def removeForce(self, i): del self.forces[i]


class Platform:
    def __init__(self, name='CUDA'): self.name = name
    def getName(self): return self.name
    def getPropertyNames(self): return ('Precision','DeviceIndex','UseCpuPme','DeterministicForces','HippoDamping')
    @staticmethod
    def getPlatformByName(name): return Platform(name)


class Context:
    fail = False
    hook = None
    def __init__(self, system, integrator, platform, properties):
        self.system, self.integrator = system, integrator
        self.platform, self.properties = platform, dict(properties)
        self.seen = [dict(os.environ)]
        if Context.hook is not None: Context.hook()
        if Context.fail: raise RuntimeError('Context creation failed')
    def reinitialize(self, preserveState=False):
        self.preserveState = preserveState
        self.seen.append(dict(os.environ))
        if Context.fail: raise RuntimeError('reinitialize failed')


class PresetTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(HELPER.is_file(), 'portable preset helper has not been implemented')
        self.fake = types.ModuleType('openmm')
        self.fake.Context, self.fake.Platform = Context, Platform
        self.fake.HippoNonbondedForce = Force
        self.fake.AmoebaMultipoleForce = AmoebaForce
        self.patch = patch.dict(sys.modules, {'openmm': self.fake})
        self.patch.start()
        self.addCleanup(self.patch.stop)
        spec = importlib.util.spec_from_file_location('hippo_presets_under_test', HELPER)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        Context.fail, Context.hook = False, None
        self.addCleanup(setattr, Context, 'fail', False)
        self.addCleanup(setattr, Context, 'hook', None)

    def test_selected_payloads_manifest_and_exact_shapes(self):
        m = json.loads((DATA/'manifest.json').read_text())
        self.assertEqual(set(m['presets']), set(EXPECTED) | {'H-21k-P5','H-171k-P5','H-1375k-periodic-clone-P5'})
        self.assertNotIn('/mnt/', (DATA/'manifest.json').read_text())
        for name, (n, g, pd, gd, cw, chash, dhash) in EXPECTED.items():
            c = m['presets'][name]
            self.assertEqual((c['particles'], c['coulomb_order'], c['coulomb_mesh'],
                              c['dispersion_order'], c['dispersion_mesh']), (n,6,g,pd,gd))
            self.assertEqual(c['subcells'], 256)
            self.assertEqual(c['cache_policy'], 'equal')
            for channel, expected_hash in (('coulomb',chash), ('dispersion',dhash)):
                info = c[channel]
                self.assertEqual(Path(info['file']).name, info['file'])
                payload = (DATA/info['file']).read_bytes()
                self.assertEqual(hashlib.sha256(payload).hexdigest(), expected_hash)
                self.assertEqual(info['sha256'], expected_hash)
                fields = {s[0]:s[1:] for line in payload.decode().splitlines() if (s:=line.split())}
                self.assertEqual(int(fields['scalar_smoothness'][0]), 3)
                self.assertEqual(int(fields['window_endpoint_order'][0]), 3)
                if channel == 'coulomb':
                    self.assertEqual([int(fields[k][0]) for k in ('P','subcells','spread_order','d1_order','d2_order','d3_order')], [6,256,8,7,6,5])
                    shapes = {'spread':12288, 'd1':10752, 'd2':9216, 'd3':7680, 'far_h_cheb':17}
                    self.assertAlmostEqual(float(fields['c_w'][0]), 14.471)
                else:
                    self.assertEqual((int(fields['P_disp'][0]),int(fields['mesh'][0])), (pd,gd))
                    self.assertAlmostEqual(float(fields['c_w'][0]), cw)
                    shapes = {'spread':pd*11,'d1':pd*10,'hermite_coefficients':32768,'fourier_values':4100,'inv_moduli':gd}
                for key, count in shapes.items():
                    self.assertEqual((int(fields[key][0]),len(fields[key])-1), (count,count))

    def test_auto_selects_the_p5_quartic_resources_and_keeps_explicit_p6(self):
        system = System()
        context = self.module.create_hippo_esp_context(system, object())
        self.assertIn(('setESPParameters', (5,0,0,0)), system.forces[0].calls)
        self.assertEqual(context.seen[0]['OPENMM_HIPPO_C3_NEAR_MODE'], 'table')
        self.assertTrue(context.seen[0]['OPENMM_HIPPO_C3_COEFFICIENTS'].endswith('coulomb-P5-pme.txt'))
        legacy = System()
        self.module.create_hippo_esp_context(legacy, object(), preset='H-21k')
        self.assertIn(('setESPParameters', (6,42,42,42)), legacy.forces[0].calls)
        with self.assertRaises(ValueError):
            self.module.create_hippo_esp_context(System(), object(), preset="H-1375k-periodic-clone-P5")
        clone = System(1374720)
        self.assertEqual(self.module.create_hippo_esp_context(clone, object()).seen[0]["OPENMM_HIPPO_C3_GRID"], "auto")
        self.module.create_hippo_esp_context(clone, object(), preset='H-1375k-periodic-clone-P5')
        self.assertIn(('setESPParameters', (5,360,360,360)), clone.forces[0].calls)
        self.assertIn(('setDispersionESPParameters', (168,168,168)), clone.forces[0].calls)

    def test_factory_configures_force_and_restores_environment(self):
        s, integrator = System(), object()
        with patch.dict(os.environ, {'OPENMM_HIPPO_C3_GRID':'ambient','OPENMM_HIPPO_NEAR_CACHE':'shared'}):
            before = dict(os.environ)
            c = self.module.create_hippo_esp_context(s, integrator, preset="H-21k-P5")
            self.assertEqual(dict(os.environ), before)
            self.assertIs(c.integrator, integrator)
            self.assertEqual(c.properties, {'Precision':'mixed','DeviceIndex':'0','UseCpuPme':'false','HippoDamping':'Standard'})
            self.assertEqual(c.platform.getName(), 'CUDA')
            self.assertEqual(c.seen[0]['OPENMM_HIPPO_C3_GRID'], '48')
            self.assertEqual(c.seen[0]['OPENMM_HIPPO_NEAR_CACHE'], 'equal')
            self.assertEqual(c.seen[0]['OPENMM_HIPPO_NEAR_NARROW'], '1')
            self.assertEqual(c.seen[0]['OPENMM_HIPPO_C3_NEAR_MODE'], 'table')
            self.assertEqual(c.seen[0]['OPENMM_HIPPO_D6_C3_EVALUATOR'], 'hermite')
            expected = [('setESPParameters',(5,48,48,48)),
                        ('setDispersionESPParameters',(30,30,30)),
                        ('setPMEParameters',(0,0,0,0)),('setDPMEParameters',(0,0,0,0)),
                        ('setReciprocalSpaceKernelType',(Force.ESPKernel,)),
                        ('setCutoffDistance',(0.7,)),('setSwitchingDistance',(0.6,)),
                        ('setEwaldErrorTolerance',(1e-5,)),
                        ('setExtrapolationCoefficients',([0.042,0.635,0.414],))]
            for call in expected: self.assertIn(call,s.forces[0].calls)
            c.reinitialize(preserveState=True)
            self.assertTrue(c.preserveState)
            self.assertEqual(c.seen[0],c.seen[1])
            self.assertEqual(dict(os.environ),before)

    def test_large_auto_and_independent_context_reinitialization(self):
        before = dict(os.environ)
        small = self.module.create_hippo_esp_context(System(),object(),preset="H-21k-P5")
        s = System(171840)
        large = self.module.createHippoEspContext(s,object(),preset="H-171k-P5")
        self.assertEqual(large.seen[0]['OPENMM_HIPPO_C3_GRID'],'96')
        self.assertIn(('setDispersionESPParameters',(60,60,60)),s.forces[0].calls)
        small.reinitialize(); large.reinitialize()
        self.assertEqual(small.seen[0],small.seen[1])
        self.assertEqual(large.seen[0],large.seen[1])
        self.assertEqual(small.seen[-1]['OPENMM_HIPPO_C3_GRID'],'48')
        self.assertEqual(large.seen[-1]['OPENMM_HIPPO_C3_GRID'],'96')
        self.assertEqual(dict(os.environ),before)
        plain = Context(System(),object(),Platform(),{})
        self.assertEqual(plain.seen[0],before)

    def test_automatic_mesh_preserves_force_and_explicit_grid(self):
        for count in (100, 21480, 171840):
            for accuracy in (None, 'pme', 'high'):
                s = System(count)
                s.forces[0].getESPParameters = lambda: (5, 31, 38, 44)
                c = self.module.createHippoEspContext(s, object(), accuracy=accuracy)
                self.assertEqual(c.seen[0]['OPENMM_HIPPO_C3_GRID'], 'auto')
                self.assertEqual(c.properties.get('HippoDamping'), 'Accurate' if accuracy == 'high' else 'Standard')
                tight = c.seen[0]['OPENMM_HIPPO_C3_TIGHT_COEFFICIENTS']
                self.assertEqual(bool(tight), accuracy != 'high')
                if tight:
                    self.assertTrue(tight.endswith('coulomb-H21-P5.txt'))
                self.assertEqual(s.forces[0].calls, [
                    ('setPMEParameters', (0, 0, 0, 0)), ('setDPMEParameters', (0, 0, 0, 0)),
                    ('setReciprocalSpaceKernelType', (Force.ESPKernel,)), ('setESPParameters', (5, 31, 38, 44))])
                c.reinitialize(preserveState=True)
                self.assertEqual(c.seen[0], c.seen[-1])
        s.forces[0].calls.clear()
        s.forces[0].getESPParameters = lambda: (7, 0, 0, 0)
        with self.assertRaisesRegex(ValueError, 'width-five'):
            self.module.createHippoEspContext(s, object())
        self.assertEqual(s.forces[0].calls, [])

    def test_single_device_and_extra_properties_are_preserved(self):
        props = {'Precision':'mixed','DeviceIndex':'2','UseCpuPme':'false','DeterministicForces':'true'}
        c = self.module.create_hippo_esp_context(System(),object(),properties=props)
        self.assertEqual(c.properties,dict(props,HippoDamping='Standard'))
        self.assertNotIn('HippoDamping',props)
        self.assertEqual(props['DeviceIndex'],'2')
        zero = self.module.create_hippo_esp_context(System(),object(),properties={'DeviceIndex':'0'})
        self.assertEqual(zero.properties['DeviceIndex'],'0')

    def test_invalid_inputs_leave_force_and_environment_unchanged(self):
        for kw in ({'preset':'missing'},{'preset':None},{'platform':Platform('CPU')},
                   {'properties':{'Precision':'double'}},{'properties':{'Precision':'single'}},
                   {'properties':{'DeviceIndex':'0,1'}},{'properties':{'DeviceIndex':''}},
                   {'properties':{'UseCpuPme':'true'}},{'properties':{'CudaPrecision':'double'}},
                   {'properties':{'CudaDeviceIndex':'0,1'}},{'properties':[]},
                   {'properties':{'UnknownCudaProperty':'true'}},
                   {'properties':{'DeterministicForces':object()}}):
            s, before = System(), dict(os.environ)
            with self.subTest(kw=kw),self.assertRaises((ValueError,TypeError)):
                self.module.create_hippo_esp_context(s,object(),**kw)
            self.assertEqual(s.forces[0].calls,[])
            self.assertEqual(dict(os.environ),before)
        for s in (System(force=AmoebaForce()),):
            with self.assertRaises((ValueError,TypeError)):
                self.module.create_hippo_esp_context(s,object())
        s = System(); s.forces[0].method = Force.NoCutoff
        with self.assertRaises(ValueError): self.module.create_hippo_esp_context(s,object())
        self.assertEqual(s.forces[0].calls,[])

    def test_explicit_preset_permits_unqualified_size_without_accuracy_claim(self):
        c = self.module.create_hippo_esp_context(System(100),object(),preset='H-21k')
        self.assertEqual(c.seen[0]['OPENMM_HIPPO_C3_GRID'],'42')

    def test_missing_corrupt_or_escaping_payload_fails_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp)/'hippo_esp_presets'
            shutil.copytree(DATA,local)
            manifest = json.loads((local/'manifest.json').read_text())
            payload = local/manifest['pme_accuracy']['H-21k-P5']['coulomb']['file']
            payload.write_bytes(payload.read_bytes()+b'\n')
            with patch.object(self.module,'_DATA_DIR',local):
                s = System()
                with self.assertRaises(ValueError): self.module.create_hippo_esp_context(s,object())
                self.assertEqual(s.forces[0].calls,[])
                payload.unlink()
                with self.assertRaises((ValueError,FileNotFoundError)): self.module.create_hippo_esp_context(s,object())
                manifest['pme_accuracy']['H-21k-P5']['coulomb']['file'] = '../outside.txt'
                (local/'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaises(ValueError): self.module.create_hippo_esp_context(s,object())
                self.assertEqual(s.forces[0].calls,[])

    def test_failures_restore_environment_including_reinitialize(self):
        before = dict(os.environ); Context.fail = True
        with self.assertRaises(RuntimeError): self.module.create_hippo_esp_context(System(),object())
        self.assertEqual(dict(os.environ),before)
        Context.fail = False
        c = self.module.create_hippo_esp_context(System(),object())
        Context.fail = True
        with self.assertRaises(RuntimeError): c.reinitialize()
        self.assertEqual(dict(os.environ),before)

    def test_default_pme_and_explicit_high(self):
        create = self.module.create_hippo_esp_context
        for count, preset, cg, dg, high_cg, high_dg in (
                (21480, 'H-21k-P5', 48, 30, 90, 42), (171840, 'H-171k-P5', 96, 60, 180, 84)):
            pme = create(System(count), object(), preset=preset, accuracy='pme')
            self.assertEqual(pme.properties['HippoDamping'], 'Standard')
            default = create(System(count), object(), preset=preset)
            self.assertEqual(default.seen[0], pme.seen[0])
            self.assertEqual(default.properties, pme.properties)
            self.assertIn(('setESPParameters', (5, cg, cg, cg)), default.system.forces[0].calls)
            self.assertIn(('setDispersionESPParameters', (dg, dg, dg)), default.system.forces[0].calls)
            high = create(System(count), object(), preset=preset, accuracy='high')
            self.assertEqual(high.properties['HippoDamping'], 'Accurate')
            self.assertIn(('setESPParameters', (5, high_cg, high_cg, high_cg)), high.system.forces[0].calls)
            self.assertIn(('setDispersionESPParameters', (high_dg, high_dg, high_dg)), high.system.forces[0].calls)
            self.assertNotEqual(high.seen[0]['OPENMM_HIPPO_C3_COEFFICIENTS'], pme.seen[0]['OPENMM_HIPPO_C3_COEFFICIENTS'])
            high.reinitialize(preserveState=True)
            self.assertEqual(high.seen[0], high.seen[-1])
        high_auto = create(System(), object(), accuracy='high', properties={'HippoDamping':'Auto'})
        self.assertEqual(high_auto.properties['HippoDamping'], 'Auto')
        for kw in ({'accuracy': 'unknown'}, {'accuracy': 'pme', 'properties': {'HippoDamping': 'Auto'}},
                   {'properties': {'HippoDamping': 'Accurate'}},
                   {'accuracy': 'high', 'properties': {'HippoDamping': 'Standard'}},
                   {'accuracy': 'high', 'properties': {'HippoDamping': 'Fast'}},
                   {'accuracy': 'pme', 'preset': 'H-21k'},
                   {'accuracy': 'pme', 'preset': 'H-1375k-periodic-clone-P5'}):
            s = System()
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.module.create_hippo_esp_context(s, object(), **kw)
            self.assertEqual([], s.forces[0].calls)

    def test_nested_factory_restores_outer_preset_environment(self):
        seen = []
        def nested():
            Context.hook = None
            inner = self.module.create_hippo_esp_context(System(171840),object(),preset="H-171k-P5")
            seen.append(inner.seen[0]['OPENMM_HIPPO_C3_GRID'])
            seen.append(os.environ['OPENMM_HIPPO_C3_GRID'])
        before = dict(os.environ); Context.hook = nested
        outer = self.module.create_hippo_esp_context(System(),object())
        self.assertEqual(seen,['96','auto'])
        self.assertEqual(outer.seen[0]['OPENMM_HIPPO_C3_GRID'],'auto')
        self.assertEqual(dict(os.environ),before)

    def test_plugin_conversion_is_hippo_only_and_reuses_presets(self):
        s = System(); original, other = s.forces; copied = []
        def convert(force):
            self.assertIs(force,original); copied.append(force); return PluginForce()
        c = self.module._create_hippo_esp_context(s,object(),convert_force=convert,hippo_force_type=PluginForce)
        self.assertEqual(copied,[original])
        self.assertIn(other,s.forces)
        self.assertEqual(sum(isinstance(f,PluginForce) for f in s.forces),1)
        self.assertEqual(c.seen[0]['OPENMM_HIPPO_NEAR_NARROW'],'1')

    def test_plugin_conversion_failure_keeps_originals(self):
        s = System(); originals = s.forces[:]
        def fail(force): raise RuntimeError('copy failed')
        with self.assertRaises(RuntimeError):
            self.module._create_hippo_esp_context(s,object(),convert_force=fail,hippo_force_type=PluginForce)
        self.assertEqual(s.forces,originals)

    def test_public_app_exports_both_function_spellings(self):
        init = (HELPER.parent/'__init__.py').read_text()
        self.assertIn('from .hippopresets import create_hippo_esp_context, createHippoEspContext',init)


    def test_integrated_package_data_and_cmake_stage_exact_resources(self):
        setup_tree = ast.parse((ROOT/'wrappers/python/setup.py').read_text())
        package_data = None
        for node in ast.walk(setup_tree):
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if (isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name)
                        and target.value.id == 'setupKeywords'
                        and isinstance(target.slice,ast.Constant) and target.slice.value == 'package_data'):
                        package_data = ast.literal_eval(node.value)
        self.assertIsNotNone(package_data)
        patterns = package_data['openmm.app']
        from setuptools import Distribution
        from setuptools.command.build_py import build_py
        warnings.filterwarnings('ignore', message="The 'wheel' package is no longer.*", category=DeprecationWarning)
        with tempfile.TemporaryDirectory() as tmp:
            command = build_py(Distribution({'packages':['openmm.app'],
                'package_dir':{'openmm.app':str(HELPER.parent)},
                'package_data':{'openmm.app':patterns}}))
            command.build_lib = str(Path(tmp)/'python-build')
            command.ensure_finalized()
            command.manifest_files = {}
            found = {Path(p).relative_to(HELPER.parent).as_posix() for p in command.find_data_files('openmm.app',str(HELPER.parent))}
            expected = {'hippo_esp_presets/'+p.name for p in DATA.iterdir() if p.is_file()}
            self.assertTrue(expected <= found, 'setuptools build must include every coefficient and manifest')
        cmake = shutil.which('cmake')
        if cmake is None: self.skipTest('CMake not available for the actual staging check')
        contents = (ROOT/'wrappers/python/CMakeLists.txt').read_text()
        prefix = contents[:contents.index('### Rebuild the Swig wrappers')]
        # Drop the incomplete comment banner before the next staging phase.
        prefix = prefix.rsplit('########################################################',1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp); stage = tmp/'stage'
            project = ('cmake_minimum_required(VERSION 3.20)\nproject(PresetStaging NONE)\n'
                       'set(CMAKE_CURRENT_SOURCE_DIR "'+str(ROOT/'wrappers/python')+'")\n'
                       'set(OPENMM_PYTHON_STAGING_DIR "'+str(stage)+'")\n'+prefix+
                       '\nadd_custom_target(PresetFiles ALL DEPENDS\n'+\
                       '\n'.join('    "'+str(stage/'openmm/app'/name)+'"' for name in ['hippopresets.py']+sorted(expected))+\
                       '\n)\n')
            (tmp/'CMakeLists.txt').write_text(project)
            for command in ([cmake,'-S',str(tmp),'-B',str(tmp/'build'),'-DOPENMM_PYTHON_STAGING_DIR='+str(stage)],
                            [cmake,'--build',str(tmp/'build'),'--parallel','2']):
                result = subprocess.run(command,capture_output=True,text=True,timeout=60)
                self.assertEqual(result.returncode,0,result.stdout[-1500:]+result.stderr[-1500:])
            staged = stage/'openmm/app/hippo_esp_presets'
            self.assertTrue((stage/'openmm/app/hippopresets.py').is_file())
            self.assertEqual({p.name:p.read_bytes() for p in staged.iterdir()},
                             {p.name:p.read_bytes() for p in DATA.iterdir()})
        manifest_in = (ROOT/'wrappers/python/MANIFEST.in').read_text()
        self.assertRegex(manifest_in,r'recursive-include openmm[^\n]*\*\.json')

    def test_standalone_installs_canonical_module_and_data_and_public_wrapper(self):
        cmake_file = ROOT/'standalone/CMakeLists.txt'
        if not cmake_file.exists(): self.skipTest('standalone package is on the plugin branch')
        cmake = cmake_file.read_text()
        self.assertIn('RENAME presets.py',cmake)
        self.assertIn('DESTINATION openmmesp/hippo_esp_presets',cmake)
        self.assertIn('${ESP_SOURCE_ROOT}/wrappers/python/openmm/app/hippopresets.py',cmake)
        self.assertFalse((ROOT/'standalone/python/openmmesp/presets.py').exists(),
                         'the standalone package must not fork the canonical module')
        cmake_exe = shutil.which('cmake')
        if cmake_exe is None: self.skipTest('CMake not available for the standalone install check')
        rules = re.findall(r'install\((?:FILES|DIRECTORY)\s+"\$\{ESP_SOURCE_ROOT\}/wrappers/python/openmm/app/(?:hippopresets.py|hippo_esp_presets/)"[^)]*\)',cmake,re.DOTALL)
        self.assertEqual(len(rules),2)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/'CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.20)\nproject(PresetInstall NONE)\n'
                'set(ESP_SOURCE_ROOT "'+str(ROOT)+'")\n'+'\n'.join(rules)+'\n')
            for command in ([cmake_exe,'-S',str(tmp),'-B',str(tmp/'build')],
                            [cmake_exe,'--install',str(tmp/'build'),'--prefix',str(tmp/'install')]):
                result = subprocess.run(command,capture_output=True,text=True,timeout=30)
                self.assertEqual(result.returncode,0,result.stdout[-1500:]+result.stderr[-1500:])
            package = tmp/'install/openmmesp'
            self.assertEqual((package/'presets.py').read_bytes(),HELPER.read_bytes())
            self.assertEqual({p.name:p.read_bytes() for p in (package/'hippo_esp_presets').iterdir()},
                             {p.name:p.read_bytes() for p in DATA.iterdir()})
            init = ROOT/'standalone/python/openmmesp/__init__.py'
            shutil.copy(init,package/'__init__.py')
            native = types.ModuleType('preset_plugin_under_test.esp_native')
            native.AmoebaEspForce, native.HippoEspForce = AmoebaForce, PluginForce
            native.registerEspPlugin = lambda: None
            converted = []
            def copy_hippo(force,*options):
                self.assertFalse(any(options))
                converted.append(force)
                return PluginForce()
            native.copyHippoToEsp = copy_hippo
            def copy_amoeba(force): raise AssertionError('AMOEBA must not be converted by the HIPPO preset')
            native.copyAmoebaToEsp = copy_amoeba
            spec = importlib.util.spec_from_file_location('preset_plugin_under_test',package/'__init__.py',
                                                        submodule_search_locations=[str(package)])
            module = importlib.util.module_from_spec(spec)
            modules = {'preset_plugin_under_test':module,'preset_plugin_under_test.esp_native':native}
            with patch.dict(sys.modules,modules),patch('importlib.metadata.version',return_value='8.5.0'):
                self.addCleanup(sys.modules.pop,'preset_plugin_under_test.presets',None)
                spec.loader.exec_module(module)
                system = System(); original,other = system.forces
                c = module.create_hippo_esp_context(system,object(),properties={'DeviceIndex':'3'})
                self.assertEqual(converted,[original])
                self.assertIn(other,system.forces)
                self.assertEqual(c.properties['DeviceIndex'],'3')
                self.assertEqual(Path(c.seen[0]['OPENMM_HIPPO_C3_COEFFICIENTS']).parent,package/'hippo_esp_presets')
                self.assertIs(module.createHippoEspContext,module.create_hippo_esp_context)
                self.assertIn('create_hippo_esp_context',module.__all__)
                existing = PluginForce(); proxy = ForceProxy(existing)
                restored = System(force=proxy); others = restored.forces[:]
                module.create_hippo_esp_context(restored,object())
                module.create_hippo_esp_context(restored,object())
                self.assertEqual(restored.forces,others)
                self.assertEqual(converted,[original])
                self.assertIn(('setESPParameters',(5,0,0,0)),existing.calls)
                restored.forces.append(Force())
                with self.assertRaisesRegex(ValueError,'exactly one HIPPO'):
                    module.create_hippo_esp_context(restored,object())
                self.assertEqual(converted,[original])


    def test_two_module_factories_share_environment_lock(self):
        small_entered,large_entered = threading.Event(),threading.Event()
        release_small,release_large = threading.Event(),threading.Event()
        results,errors = {},[]
        class BlockingContext(Context):
            def __init__(self,system,integrator,platform,properties):
                small = system.getNumParticles() == 21480
                entered,release = (small_entered,release_small) if small else (large_entered,release_large)
                entered.set()
                if not release.wait(5): raise RuntimeError('test failed to release Context construction')
                self.seen = [dict(os.environ)]
        self.fake.Context = BlockingContext
        modules = []
        for name in ('openmm.app.hippopresets','openmmesp.presets'):
            spec = importlib.util.spec_from_file_location(name,HELPER)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
        def create(index,n):
            try: results[index] = modules[index].create_hippo_esp_context(System(n),object(),preset=('H-21k-P5','H-171k-P5')[index])
            except BaseException as exc: errors.append(exc)
        threads = [threading.Thread(target=create,args=(0,21480)),
                   threading.Thread(target=create,args=(1,171840))]
        with patch.dict(os.environ,{'OPENMM_HIPPO_C3_GRID':'ambient'}):
            before = dict(os.environ)
            try:
                threads[0].start()
                self.assertTrue(small_entered.wait(5))
                # Force the damaging interleave when the imported modules have
                # independent locks; a correct shared lock serializes this case.
                independent = modules[1]._ENVIRONMENT_LOCK.acquire(blocking=False)
                if independent: modules[1]._ENVIRONMENT_LOCK.release()
                threads[1].start()
                if independent:
                    self.assertTrue(large_entered.wait(5))
                    release_small.set(); threads[0].join(5)
                    release_large.set()
                else:
                    release_small.set(); threads[0].join(5)
                    self.assertTrue(large_entered.wait(5)); release_large.set()
            finally:
                release_small.set(); release_large.set()
                for thread in threads:
                    if thread.ident is not None: thread.join(5)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertEqual(errors,[])
            self.assertEqual([results[i].seen[0]['OPENMM_HIPPO_C3_GRID'] for i in (0,1)],['48','96'])
            self.assertEqual(dict(os.environ),before)

    def test_plugin_base_proxy_is_cast_without_reconversion(self):
        force = PluginForce(); other = AmoebaForce()
        system = System(force=ForceProxy(force)); system.forces[1] = other
        def convert(force): raise AssertionError('an existing plugin force must not be reconverted')
        def cast(force): return PluginForce.cast(force) if PluginForce.isinstance(force) else None
        originals = system.forces[:]
        for _ in range(2):
            c = self.module._create_hippo_esp_context(system,object(),convert_force=convert,
                hippo_force_type=PluginForce,cast_force=cast)
            self.assertEqual(c.seen[0]['OPENMM_HIPPO_C3_GRID'],'90')
            self.assertEqual(system.forces,originals)
        self.assertIn(('setESPParameters',(5,90,90,90)),force.calls)
        self.assertIs(system.forces[1],other)

    def test_stock_and_plugin_base_proxy_count_as_two_hippo_forces(self):
        stock,plugin = Force(),PluginForce()
        system = System(force=stock); system.forces.append(ForceProxy(plugin))
        def convert(force): raise AssertionError('duplicates must be rejected before conversion')
        def cast(force): return PluginForce.cast(force) if PluginForce.isinstance(force) else None
        before = dict(os.environ); originals = system.forces[:]
        with self.assertRaisesRegex(ValueError,'exactly one HIPPO'):
            self.module._create_hippo_esp_context(system,object(),convert_force=convert,
                hippo_force_type=PluginForce,cast_force=cast)
        self.assertEqual(stock.calls,[]); self.assertEqual(plugin.calls,[])
        self.assertEqual(system.forces,originals)
        self.assertEqual(dict(os.environ),before)


if __name__ == '__main__': unittest.main()
