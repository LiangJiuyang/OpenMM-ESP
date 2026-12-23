#!/usr/bin/env python3
"""Real stock-OpenMM/plugin Force contracts; never construct an OpenMM Context.

Run in the stock OpenMM 8.5.0 CUDA-12 environment with openmm-esp installed.
The current checkout's canonical helper and public Python wrapper are exercised
against the installed native extension, so rebuilding CUDA is unnecessary.
"""
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import openmm
import openmmesp as installed

ROOT = Path(__file__).resolve().parents[2]


class NativePresetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        helper_path = ROOT/'wrappers/python/openmm/app/hippopresets.py'
        spec = importlib.util.spec_from_file_location('_hippo_native_preset_helper',helper_path)
        cls.helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.helper)
        cls.sentinel = object()
        cls.helper._HippoEspContext = lambda *args,**kwargs: cls.sentinel
        name = '_openmm_hippo_presets_native_contract'
        path = ROOT/'standalone/python/openmmesp/__init__.py'
        package_spec = importlib.util.spec_from_file_location(name,path,submodule_search_locations=[str(path.parent)])
        cls.package = importlib.util.module_from_spec(package_spec)
        cls.module_patch = patch.dict(sys.modules,{name:cls.package,
            name+'.esp_native':installed._native,name+'.presets':cls.helper})
        cls.module_patch.start()
        cls.addClassCleanup(cls.module_patch.stop)
        # The installed package has already registered the real native plugin.
        with patch.object(installed._native,'registerEspPlugin',lambda:None):
            package_spec.loader.exec_module(cls.package)

    def system(self,force):
        system = openmm.System(); system.addParticle(1.0)
        force.setNonbondedMethod(force.PME)
        force.setForceGroup(3); force.setName('preset-native-hippo')
        system.addForce(force)
        other = openmm.AmoebaMultipoleForce(); other.setName('preserve-amoeba')
        system.addForce(other)
        self.amoeba_pointer = int(other.this)
        return system

    def configured(self,system):
        self.assertEqual(system.getNumForces(),2)
        matches = [force for force in system.getForces() if installed.HippoEspForce.isinstance(force)]
        self.assertEqual(len(matches),1)
        proxy = matches[0]
        self.assertFalse(isinstance(proxy,installed.HippoEspForce),
                         'this regression requires the real stock base-Force proxy')
        self.assertTrue(installed.HippoEspForce.isinstance(proxy))
        force = installed.HippoEspForce.cast(proxy)
        self.assertEqual(tuple(force.getESPParameters()),(5,90,90,90))
        self.assertEqual(tuple(force.getDispersionESPParameters()),(42,42,42))
        self.assertEqual(force.getForceGroup(),3)
        self.assertEqual(force.getName(),'preset-native-hippo')
        others = [force for force in system.getForces() if isinstance(force,openmm.AmoebaMultipoleForce)]
        self.assertEqual(len(others),1)
        self.assertEqual(others[0].getName(),'preserve-amoeba')
        self.assertEqual(int(others[0].this),self.amoeba_pointer)
        return int(proxy.this)

    def create(self,system):
        before = dict(os.environ)
        result = self.package.create_hippo_esp_context(system,None,preset='H-21k-P5')
        self.assertIs(result,self.sentinel)
        self.assertEqual(dict(os.environ),before)

    def test_stock_hippo_converts_without_replacing_amoeba(self):
        system = self.system(openmm.HippoNonbondedForce())
        self.create(system)
        self.configured(system)

    def test_existing_base_proxy_is_not_reconverted_on_repeated_calls(self):
        system = self.system(installed.HippoEspForce())
        pointer = int(system.getForce(0).this)
        with patch.object(self.package,'convert_force',side_effect=AssertionError('must not reconvert')):
            self.create(system); self.create(system)
        self.assertEqual(self.configured(system),pointer)

    def test_xml_restored_base_proxy_is_cast_without_conversion(self):
        original = self.system(installed.HippoEspForce())
        system = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(original))
        self.amoeba_pointer = int(next(force for force in system.getForces()
            if isinstance(force,openmm.AmoebaMultipoleForce)).this)
        pointer = int(system.getForce(0).this)
        with patch.object(self.package,'convert_force',side_effect=AssertionError('must not reconvert')):
            self.create(system)
        self.assertEqual(self.configured(system),pointer)

    def test_stock_plus_plugin_proxy_is_rejected_before_any_mutation(self):
        system = self.system(installed.HippoEspForce())
        stock = openmm.HippoNonbondedForce(); stock.setNonbondedMethod(stock.PME)
        system.addForce(stock)
        before = openmm.XmlSerializer.serialize(system),dict(os.environ)
        with patch.object(self.package,'convert_force',side_effect=AssertionError('must not convert duplicates')):
            with self.assertRaisesRegex(ValueError,'exactly one HIPPO'):
                self.package.create_hippo_esp_context(system,None,preset='H-21k-P5')
        self.assertEqual((openmm.XmlSerializer.serialize(system),dict(os.environ)),before)


if __name__ == '__main__': unittest.main()
