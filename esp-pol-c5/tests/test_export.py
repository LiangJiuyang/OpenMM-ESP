"""Ensure git and standalone layouts resolve the same checked bytes."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import esp


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name)
        self.src = self.top/'esp-pol-c5'
        (self.src/'OpenMM').mkdir(parents=True)
        (self.src/'shared-openmm.txt').write_text('common.cc\n')
        (self.top/'common.cc').write_bytes(b'shared\n')
        (self.src/'OpenMM'/'local.cc').write_bytes(b'local\n')
        (self.src/'not-in-the-manifest.log').write_text('temporary log')
        self.index = {'OpenMM/local.cc':esp.sha256(self.src/'OpenMM/local.cc'),
                      'OpenMM/common.cc':esp.sha256(self.top/'common.cc')}
        (self.src/'code-files.json').write_text(json.dumps(self.index))
        scope = patch.object(esp, 'ROOT', self.src)
        scope.start()
        self.addCleanup(scope.stop)

    def test_shared_path_is_explicit_and_checked(self):
        digest = self.index['OpenMM/common.cc']
        found = esp.checked(self.src/'OpenMM', 'common.cc', digest)
        self.assertEqual(found, self.top/'common.cc')
        (self.top/'other.cc').write_bytes(found.read_bytes())
        with self.assertRaises(ValueError):
            esp.checked(self.src, 'OpenMM/other.cc', digest)
        (self.src/'OpenMM/common.cc').write_bytes(b'changed locally')
        with self.assertRaises(ValueError):
            esp.checked(self.src, 'OpenMM/common.cc', digest)

    def test_changed_root_does_not_export(self):
        (self.top/'common.cc').write_bytes(b'changed in the parent')
        out = self.top/'changed.zip'
        with self.assertRaises(ValueError):
            esp.export_code(out,self.src)
        self.assertFalse(out.exists())

    def test_export_checks_each_input_once(self):
        with patch.object(esp, 'checked', wraps=esp.checked) as check:
            esp.main(['export', str(self.top/'cli.zip')])
        self.assertCountEqual([call.args[1] for call in check.call_args_list], self.index)

    def test_empty_index_cannot_export(self):
        (self.src/'code-files.json').write_text('{}')
        out = self.top/'empty.zip'
        with self.assertRaisesRegex(ValueError, 'Empty manifest'):
            esp.export_code(out, self.src)
        self.assertFalse(out.exists())

    def test_reproducible_export_and_no_overwrite(self):
        a,b = (self.top/name for name in ('a.zip','b.zip'))
        esp.export_code(a,self.src)
        esp.export_code(b,self.src)
        self.assertEqual(esp.sha256(a),esp.sha256(b))
        with self.assertRaises(ValueError):
            esp.export_code(a,self.src)
        with zipfile.ZipFile(a) as z:
            self.assertEqual(sorted(z.namelist()),[
                'esp-pol-c5/OpenMM/common.cc','esp-pol-c5/OpenMM/local.cc',
                'esp-pol-c5/code-files.json'])
            for name,h in self.index.items():
                self.assertEqual(hashlib.sha256(z.read('esp-pol-c5/'+name)).hexdigest(),h)

