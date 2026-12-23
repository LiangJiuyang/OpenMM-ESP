"""The two endpoint orders must select complete, distinct profile sets."""
from pathlib import Path
import json
import os
import unittest
from unittest.mock import Mock, patch

from esp_pol import configure, preset, settings, environment
from validation.select_md import fingerprint,validate


class PresetTests(unittest.TestCase):
    def test_all_combinations(self):
        for model,meshes in [('amoeba',[80]),('hippo',[90,42])]:
            a,b=(preset(model,x) for x in ('c3','C5'))
            for p in (a,b):
                self.assertEqual(p['meshes'],meshes)
                self.assertEqual(len(p['profiles']),len(meshes))
                self.assertTrue(all(path.is_file() for path in p['profiles']))
            self.assertTrue(set(a['sha256']).isdisjoint(b['sha256']))
            self.assertEqual(a['build'],'amoeba')
            self.assertEqual(b['build'],model)
            self.assertNotEqual(a['near'],b['near'])
        with self.assertRaises(ValueError):
            preset('amoeba','C4')

    def test_profile_grids_reach_the_plugin(self):
        for model in ('amoeba', 'hippo'):
            for order in ('C3', 'C5'):
                spec = preset(model, order)
                key = f'OPENMM_{model.upper()}_' + ('ESP_' if model == 'amoeba' else '') + 'C3_GRID'
                self.assertEqual(settings(spec)[key], str(spec['meshes'][0]))
        spec = preset('hippo', 'C3')
        force = Mock()
        force.getNonbondedMethod.return_value = force.PME
        force.getCutoffDistance.return_value.value_in_unit.return_value = spec['cutoff_nm']
        configure(force, spec, 'nm')
        force.setESPParameters.assert_called_once_with(5, 90, 90, 90)
        force.setDispersionESPParameters.assert_called_once_with(42, 42, 42)

    def test_no_environment_leak(self):
        spec=preset('amoeba','C3')
        with patch.dict(os.environ,{'OPENMM_AMOEBA_ESP_COULOMB_SPLINE8':'1',
                                    'OPENMM_HIPPO_C3_GRID':'90'}):
            old=dict(os.environ)
            with self.assertRaises(RuntimeError):
                with environment(spec):
                    self.assertNotIn('OPENMM_HIPPO_C3_GRID',os.environ)
                    self.assertNotIn('OPENMM_AMOEBA_ESP_COULOMB_SPLINE8',os.environ)
                    with environment(preset('hippo','C5')):
                        self.assertEqual(os.environ['OPENMM_HIPPO_C3_NEAR_MODE'],'c5-hermite')
                        self.assertNotIn('OPENMM_AMOEBA_ESP_C3_GRID',os.environ)
                    self.assertEqual(os.environ['OPENMM_AMOEBA_ESP_C3_GRID'],'80')
                    raise RuntimeError('test')
            self.assertEqual(dict(os.environ),old)

    def test_native_receipt_must_match_profile(self):
        spec=preset('amoeba','C3')
        row=dict(scalar_smoothness=3,window_endpoint_order=3,electrostatic_grid=[80]*3,
                 P_charge=5,readback_exact=True,near_mode='analytic',
                 loaded_file_fingerprint=fingerprint(spec['profiles'][0]))
        for field,value in [('window_endpoint_order',5),('scalar_smoothness',5),
                            ('electrostatic_grid',[60]*3),('readback_exact',False),
                            ('loaded_file_fingerprint','wrong')]:
            lines=['AMOEBA_ESP_C3_CONFIG '+json.dumps({**row,field:value})]
            with self.assertRaises(ValueError):
                validate(spec,lines)
        with self.assertRaises(ValueError):
            validate(spec,[])

    def test_hippo_requires_two_matching_channels(self):
        for k in ('C3','C5'):
            s=preset('hippo',k)
            opts=settings(s)
            self.assertEqual(Path(opts['OPENMM_HIPPO_D6_C3_COEFFICIENTS']),s['profiles'][1])
            self.assertEqual(opts['OPENMM_HIPPO_D6_C3_EVALUATOR'],'hermite')
            with self.assertRaises(ValueError):
                validate(s,[])

