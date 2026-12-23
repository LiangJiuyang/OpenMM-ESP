"""Offline tests for the deployed OpenMM build inputs and CUDA recipe."""
import ast
import json
import math
from pathlib import Path
import tempfile
import unittest

import esp
from validation.build_cuda import find_cuda, options, require_fresh


class CudaBuildTests(unittest.TestCase):
    def test_genuine_coefficient_payloads_are_part_of_the_source_index(self):
        manifest = json.loads((esp.ROOT/'sources.json').read_text())
        payloads = {
            'hippo_c3/coefficients/coulomb-P7.txt':dict(spread=91,far_h_cheb=17,split_cheb=14),
            'hippo_c3/coefficients/dispersion-P5.txt':dict(h6_cheb=13,fourier_values=4100),
            'fixed_charge_c2.txt':dict(spread=91,far_h_cheb=19,split_cheb=15,h6_cheb=19,
                                       fourier_values=4100)}
        for name,expected in payloads.items():
            rel = 'tools/esp/'+name
            digest = manifest['amoeba']['files'][rel]
            src = esp.checked(esp.ROOT/'OpenMM',rel,digest)
            self.assertIn(rel,manifest['hippo']['omit'])
            for model in ('p4','controls','cutoffs'):
                self.assertNotIn(rel,manifest[model]['omit'])
            content = [line.split() for line in src.read_text().splitlines() if line.strip()]
            for field,count in expected.items():
                row, = [line for line in content if line[0]==field]
                self.assertEqual(int(row[1]),count)
                self.assertEqual(len(row[2:]),count)
                self.assertTrue(all(math.isfinite(float(x)) for x in row[2:]))

    def test_packaging_does_not_remove_existing_python_packages(self):
        for source in ('OpenMM','variants/hippo'):
            tree = ast.parse((esp.ROOT/source/'wrappers/python/setup.py').read_text())
            calls = [ast.unparse(t.func) for t in ast.walk(tree) if isinstance(t,ast.Call)]
            self.assertTrue({'removePackage','uninstall','removeRecursive','shutil.rmtree',
                             'os.remove','os.rmdir'}.isdisjoint(calls))

    def test_detect_developer_toolkit_and_missing_stub(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td).resolve()
            with self.assertRaises(ValueError):
                find_cuda(home)
            for item in ('include/cuda.h','lib64/libcufft.so','bin/nvcc','lib64/libnvrtc.so'):
                (home/item).parent.mkdir(parents=True,exist_ok=True)
                (home/item).touch()
            with self.assertRaises(ValueError):
                find_cuda(home)
            (home/'lib64/stubs').mkdir()
            (home/'lib64/stubs/libcuda.so').touch()
            self.assertEqual(find_cuda(home),(home,home/'lib64'))

    def test_existing_and_symlink_prefixes_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            link = base/'link'
            link.symlink_to(base/'missing',target_is_directory=True)
            for p in (link,base,base/'a;b'):
                with self.assertRaises(ValueError):
                    require_fresh(p)
            require_fresh(base/'fresh')

    def test_cuda_and_bindings_requested(self):
        flags=options(Path('/cuda'),Path('/example'))
        self.assertIn('-DOPENMM_BUILD_CUDA_LIB=ON',flags)
        self.assertIn('-DOPENMM_BUILD_PYTHON_WRAPPERS=ON',flags)
        self.assertIn('-DOPENMM_BUILD_AMOEBA_PLUGIN=ON',flags)
        self.assertIn('-DCMAKE_INSTALL_PREFIX=/example',flags)


if __name__=='__main__':
    unittest.main()
