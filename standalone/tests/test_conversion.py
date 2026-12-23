"""Host regressions for conversion and serialization on unmodified OpenMM."""

import unittest
from xml.etree import ElementTree as ET

import openmm as mm

from fixtures import amoeba_dimer, hippo_dimer
from openmmesp import AmoebaEspForce, HippoEspForce, convert_force, replace_forces


ESP_XML_ATTRIBUTES = (
    "espOrder", "espGridX", "espGridY", "espGridZ",
    "dispersionEspGridX", "dispersionEspGridY", "dispersionEspGridZ",
)


def physical_parameters(force):
    # Compare the actual serialized force, including every particle and map.
    # The converted force chooses a different Ewald splitting and grid.
    node = ET.fromstring(mm.XmlSerializer.serialize(force))
    for key in ("type", "version", "reciprocalSpaceKernelType", "aEwald",
                "pmeAlpha", "dpmeAlpha", "pmeGridX", "pmeGridY", "pmeGridZ",
                "dpmeGridX", "dpmeGridY", "dpmeGridZ") + ESP_XML_ATTRIBUTES:
        node.attrib.pop(key, None)
    grid = node.find("MultipoleParticleGridDimension")
    if grid is not None:
        node.remove(grid)
    return ET.canonicalize(ET.tostring(node, encoding="unicode"), strip_text=True)


class ConversionTests(unittest.TestCase):
    def test_stock_forces_and_xml_round_trip(self):
        for create, cls in ((amoeba_dimer, AmoebaEspForce), (hippo_dimer, HippoEspForce)):
            with self.subTest(force=cls.__name__):
                system, original = create()
                original.setPMEParameters(3.0, 22, 24, 26)
                if isinstance(original, mm.HippoNonbondedForce):
                    original.setDPMEParameters(2.5, 26, 28, 30)
                params = physical_parameters(original)
                other_forces = [mm.XmlSerializer.serialize(f) for f in system.getForces()
                                if f.getName() != original.getName()]
                replacement, = replace_forces(system)
                self.assertIsInstance(replacement, cls)
                self.assertIsInstance(replacement, mm.Force)
                self.assertEqual(physical_parameters(replacement), params)
                self.assertEqual(tuple(replacement.getPMEParameters()[1:]), (0, 0, 0))
                if cls is HippoEspForce:
                    self.assertEqual(tuple(replacement.getDPMEParameters()[1:]), (0, 0, 0))
                    self.assertEqual(tuple(replacement.getESPParameters()), (0, 0, 0, 0))
                    self.assertEqual(tuple(replacement.getDispersionESPParameters()), (0, 0, 0))
                self.assertEqual(replacement.getReciprocalSpaceKernelType(), replacement.ESPKernel)
                self.assertEqual([mm.XmlSerializer.serialize(f) for f in system.getForces()[:-1]],
                                 other_forces)
                restored = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
                typed = cls.cast(restored.getForce(restored.getNumForces()-1))
                self.assertEqual(physical_parameters(typed), params)
                self.assertEqual(typed.getReciprocalSpaceKernelType(), typed.ESPKernel)
        self.assertFalse(hasattr(mm.AmoebaMultipoleForce, "ESPKernel"))
        self.assertFalse(hasattr(mm.HippoNonbondedForce, "ESPKernel"))

    def test_hippo_plain_parameters_and_xml_round_trip(self):
        _, original = hippo_dimer()
        original_physics = physical_parameters(original)
        for order in (5, 6, 7):
            with self.subTest(order=order):
                force = convert_force(original)
                # Use distinct, noncubic meshes to catch swapped channels or axes.
                coulomb = (2*order, 2*order+2, 2*order+4)
                dispersion = (2*order+6, 2*order+8, 2*order+10)
                force.setESPParameters(order, *coulomb)
                force.setDispersionESPParameters(*dispersion)
                self.assertEqual(tuple(force.getESPParameters()), (order, *coulomb))
                self.assertEqual(tuple(force.getDispersionESPParameters()), dispersion)
                xml = mm.XmlSerializer.serialize(force)
                self.assertEqual(ET.fromstring(xml).get("version"), "4")
                restored_owner = mm.XmlSerializer.deserialize(xml)
                restored = HippoEspForce.cast(restored_owner)
                self.assertEqual(tuple(restored.getESPParameters()), (order, *coulomb))
                self.assertEqual(tuple(restored.getDispersionESPParameters()), dispersion)
                self.assertEqual(physical_parameters(restored), original_physics)
                # Resetting automatic selection also survives serialization.
                restored.setESPParameters(0, 0, 0, 0)
                restored.setDispersionESPParameters(0, 0, 0)
                automatic_owner = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(restored))
                automatic = HippoEspForce.cast(automatic_owner)
                self.assertEqual(tuple(automatic.getESPParameters()), (0, 0, 0, 0))
                self.assertEqual(tuple(automatic.getDispersionESPParameters()), (0, 0, 0))

    def test_hippo_xml_round_trip_after_increasing_order(self):
        _, original = hippo_dimer()
        force = convert_force(original)
        force.setESPParameters(5, 0, 0, 0)
        force.setDispersionESPParameters(10, 10, 10)
        force.setESPParameters(7, 0, 0, 0)
        owner = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force))
        restored = HippoEspForce.cast(owner)
        self.assertEqual(tuple(restored.getESPParameters()), (7, 0, 0, 0))
        self.assertEqual(tuple(restored.getDispersionESPParameters()), (10, 10, 10))

    def test_hippo_legacy_xml_uses_automatic_parameters(self):
        _, original = hippo_dimer()
        force = convert_force(original)
        force.setESPParameters(6, 18, 20, 22)
        force.setDispersionESPParameters(24, 26, 28)
        node = ET.fromstring(mm.XmlSerializer.serialize(force))
        node.set("version", "3")
        for key in ESP_XML_ATTRIBUTES:
            node.attrib.pop(key)
        restored_owner = mm.XmlSerializer.deserialize(ET.tostring(node, encoding="unicode"))
        restored = HippoEspForce.cast(restored_owner)
        self.assertEqual(tuple(restored.getESPParameters()), (0, 0, 0, 0))
        self.assertEqual(tuple(restored.getDispersionESPParameters()), (0, 0, 0))
        self.assertEqual(physical_parameters(restored), physical_parameters(original))

    def test_hippo_rejects_invalid_parameters_without_mutation(self):
        _, original = hippo_dimer()
        force = convert_force(original)
        force.setESPParameters(7, 18, 20, 22)
        force.setDispersionESPParameters(24, 26, 28)
        for values in ((-1, 18, 20, 22), (4, 18, 20, 22), (8, 18, 20, 22),
                       (7, 18, 0, 22), (7, -18, 20, 22), (7, 13, 20, 22)):
            with self.subTest(coulomb=values):
                with self.assertRaises(RuntimeError):
                    force.setESPParameters(*values)
                self.assertEqual(tuple(force.getESPParameters()), (7, 18, 20, 22))
        for values in ((0, 26, 28), (-24, 26, 28), (13, 26, 28)):
            with self.subTest(dispersion=values):
                with self.assertRaises(RuntimeError):
                    force.setDispersionESPParameters(*values)
                self.assertEqual(tuple(force.getDispersionESPParameters()), (24, 26, 28))

    def test_hippo_xml_requires_complete_integer_parameters(self):
        _, original = hippo_dimer()
        node = ET.fromstring(mm.XmlSerializer.serialize(convert_force(original)))
        for key in ESP_XML_ATTRIBUTES:
            with self.subTest(missing=key):
                bad = ET.fromstring(ET.tostring(node, encoding="unicode"))
                bad.attrib.pop(key)
                with self.assertRaises(mm.OpenMMException):
                    mm.XmlSerializer.deserialize(ET.tostring(bad, encoding="unicode"))
            for value in ("", "6x", "3.5", "nan", " 6", "2147483648"):
                with self.subTest(key=key, value=value):
                    bad = ET.fromstring(ET.tostring(node, encoding="unicode"))
                    bad.set(key, value)
                    with self.assertRaises(mm.OpenMMException):
                        mm.XmlSerializer.deserialize(ET.tostring(bad, encoding="unicode"))

    def test_conversion_error_keeps_system_intact(self):
        system, _ = amoeba_dimer()
        _, hippo = hippo_dimer(no_cutoff=True)
        system.addForce(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(hippo)))
        before = mm.XmlSerializer.serialize(system)
        with self.assertRaisesRegex(RuntimeError, "requires a PME"):
            replace_forces(system)
        self.assertEqual(mm.XmlSerializer.serialize(system), before)


if __name__ == "__main__":
    unittest.main()
