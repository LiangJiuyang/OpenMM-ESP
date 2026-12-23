"""Offline release regression tests. No GPU calls, writes confined to temporary directories."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import esp
from validation import verify

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT/'validation/results'


class TableTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.data = Path(work.name)/'data'
        shutil.copytree(TABLES, self.data)

    def edit(self, name, operation):
        records = verify.rows(self.data, name)
        operation(records)
        with (self.data/name).open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        with self.assertRaises(ValueError):
            verify.verify_tables(self.data)

    def test_ratio_of_mean_times(self):
        with contextlib.redirect_stdout(io.StringIO()):
            ratio = verify.verify_tables(self.data)
        self.assertAlmostEqual(ratio, 1.524041626686105, places=12)

    def test_missing_pair(self):
        self.edit('timing.csv', lambda r:r.pop())

    def test_duplicate_frame(self):
        self.edit('accuracy.csv', lambda r:r[1].update(digest=r[0]['digest']))

    def test_bad_phase(self):
        self.edit('accuracy.csv', lambda r:r[0].update(phase='after'))

    def test_bad_method_order(self):
        self.edit('timing.csv', lambda r:r[0].update(first='PME'))

    def test_dipole_is_required(self):
        self.edit('accuracy.csv', lambda r:r[0].update(ESP_J=r[0]['ESP_F']))

    def test_total_is_separate(self):
        self.edit('accuracy.csv', lambda r:r[-1].update(PME_J=r[-1]['PME_total']))

    def test_nonnumeric(self):
        self.edit('accuracy.csv', lambda r:r[0].update(ESP_mu='NaN'))

    def test_changed_measurement(self):
        self.edit('timing.csv', lambda r:r[-1].update(ESP_ms='0.01'))


class SourceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        self.out = self.base/'dst'
        self.origin = self.base/'OpenMM'
        self.origin.mkdir()
        (self.origin/'CMakeLists.txt').write_text('base')
        (self.origin/'old.txt').write_text('old')
        second = self.base/'variants/hippo'
        second.mkdir(parents=True)
        (second/'CMakeLists.txt').write_text('override')
        def sha(s):
            return hashlib.sha256(s.encode()).hexdigest()
        selection = {'amoeba':{'files':{'CMakeLists.txt':sha('base'),'old.txt':sha('old')},'omit':[]},
                     'hippo':{'files':{'CMakeLists.txt':sha('override')},'omit':['old.txt']}}
        (self.base/'sources.json').write_text(json.dumps(selection))

    def test_overlay(self):
        with contextlib.redirect_stdout(io.StringIO()):
            esp.prepare('hippo',self.out,self.base)
        self.assertEqual((self.out/'CMakeLists.txt').read_text(),'override')
        self.assertFalse((self.out/'old.txt').exists())
        self.assertEqual((self.origin/'CMakeLists.txt').read_text(),'base')

    def test_no_overwrite(self):
        self.out.mkdir()
        (self.out/'marker').write_text('kept')
        with self.assertRaises(ValueError):
            esp.prepare('amoeba',self.out,self.base)
        self.assertEqual((self.out/'marker').read_text(),'kept')

    def test_tampered_source(self):
        (self.origin/'CMakeLists.txt').write_text('broken')
        with self.assertRaises(ValueError):
            esp.prepare('amoeba',self.out,self.base)
        self.assertFalse(self.out.exists())

    def test_confined_paths(self):
        for path in ('../escape','/absolute','a/../../b',''):
            with self.assertRaises(ValueError):
                esp.inside(self.base,path)

    def test_manifest_corruption(self):
        (self.base/'list.json').write_text(json.dumps({'sources.json':'0'*64}))
        with self.assertRaises(ValueError):
            esp.manifest(self.base,'list.json')

    def test_source_matrix(self):
        matrix=json.loads((ROOT/'sources.json').read_text())
        self.assertEqual(set(matrix),set(esp.MODELS))
        for model, spec in matrix.items():
            source=ROOT/'OpenMM' if model=='amoeba' else ROOT/'variants'/model
            for path,digest in spec['files'].items():
                esp.checked(source,path,digest)
            self.assertFalse(set(spec['omit']) & set(spec['files']))


@unittest.skipUnless((ROOT/'data-files.json').exists(),'companion data required')
class RecordTests(unittest.TestCase):
    def test_frame_identity(self):
        from validation.paired import inputs
        self.assertEqual(len({v[-1] for v in inputs()}),25)

    def test_replay_summary(self):
        from validation.paired import summarize
        summary = summarize(ROOT/'validation/raw')
        self.assertAlmostEqual(summary['throughput_ratio'],1.524041626686105,places=12)
        self.assertEqual(summary['ESP']['frames'],35)
        self.assertLess(summary['ESP']['peak_joint'],summary['PME']['peak_joint'])


if __name__ == '__main__':
    unittest.main()

