"""Focused negative tests for release and hardware replay guards. No CUDA imports."""
from copy import deepcopy
import json
import math
from pathlib import Path
import unittest

from validation.evidence import check, paired, tuned_times, P4, PME
from validation.finalists import timing
from validation.regression import deadline, validate_records

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'reproducibility/source_data/c5/joint'


class Methods(unittest.TestCase):
    def test_ratio_of_means_and_pair_deletion(self):
        result = paired([9., 8., 10.], [2., 1., 3.])
        self.assertEqual(result['ratio'], 4.5)
        self.assertEqual(result['omit_one'], [18/4,19/5,17/3])
        self.assertEqual(result['range'], [19/5,17/3])

    def test_reject_invalid_pairs(self):
        for x in ([1], [0,1], [math.nan,2], [1,math.inf], [-1,1]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                paired(x,[1,2])
        with self.assertRaises(ValueError):
            paired([2.],[1.])

    def test_deadline_cannot_restart_or_exceed_one_hour(self):
        self.assertEqual(deadline('4600',1000),4600)
        self.assertEqual(deadline('4600',3000),4600)
        for t in (None,'bad','nan',math.inf,1000,1090,4601):
            with self.subTest(t=t), self.assertRaises(ValueError):
                deadline(t,1000)

    def test_hippo_grids_plugin_and_timing(self):
        from validation.hippo import check_receipt
        row = dict(key='Hesp',method='ESP',electrostatics=[90]*3,dispersion=[42]*3,
                   cuda_plugin_sha256='c'*64)
        msg = 'REPLAY_CONFIGURATION '+json.dumps(row)+'\n'
        elapsed = 'New complete-step timing (ms) 4.25\n'
        self.assertEqual(check_receipt(msg+elapsed,'Hesp','c'*64,True),4.25)
        self.assertIsNone(check_receipt(msg,'Hesp','c'*64,False))
        for bad in (msg, msg+msg+elapsed, msg.replace('42','96')+elapsed,
                    msg+elapsed.replace('4.25','nan'), msg.replace('c'*64,'f'*64)+elapsed):
            with self.assertRaises(ValueError):
                check_receipt(bad,'Hesp','c'*64,True)

    def test_frozen_pair_only(self):
        calls = []
        class Mock:
            def speed(self,k,stage,b,i):
                calls.append((k,stage,b,i))
                return 5. if k==P4 else 4.
        result = timing(Mock())
        self.assertEqual(calls, [(k,'full',i//2,i%2)
                                 for i,k in enumerate((P4,PME,PME,P4,PME,P4))])
        self.assertAlmostEqual(result['ratio'],0.8)
        self.assertTrue(result['timing_review'])


@unittest.skipUnless((ROOT/'data-files.json').exists(), 'companion data required')
class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = [json.loads(s) for s in (ROOT/'validation/raw/records.jsonl').read_text().splitlines()]
        cls.tuned = [json.loads(s) for s in (DATA/'measurements.jsonl').read_text().splitlines()
                     if '"timing"' in s]

    def reject_change(self,kind,change,method=None):
        events = deepcopy(self.events)
        row = next(r for r in events if r['event']==kind and
                   (method is None or r.get('key')==method))
        row.update(change)
        with self.assertRaises(ValueError):
            validate_records(events)

    def test_incomplete_and_duplicate(self):
        self.assertEqual(len(validate_records(self.events)),10)
        for events in ([],self.events[:-1],self.events+self.events):
            with self.assertRaises(ValueError):
                validate_records(events)

    def test_changed_origin_timing_order_and_units(self):
        for key,v in [('origin','a'*64), ('steps',500), ('warmup',0), ('ms',math.nan),
                      ('seconds',0), ('block',3), ('method','PME'), ('order',2)]:
            with self.subTest(key=key):
                self.reject_change('timing',{key:v})

    def test_wrong_protocol_or_library(self):
        self.reject_change('complete',{'device':'other'})
        self.reject_change('libraries',{'sha256':{}})
        self.reject_change('archive',{'tag':'wrong'})
        self.reject_change('begin',{'seed':0})

    def test_context_metadata(self):
        for m,k,v in [('ESP','n',90),('PME','precision','double'),('R8','n',441),
                      ('R7','solver',1e-6), ('ESP','proof',None),('PME','alpha',0),
                      ('PME','integration_mask',1)]:
            with self.subTest(m=m,k=k):
                self.reject_change('context',{k:v},m)

    def test_tuning_missing_or_extra(self):
        target = next(r for r in self.tuned if r['stage']=='full' and tuple(r['k'])==P4)
        for records in (self.tuned+[target], [r for r in self.tuned if r is not target],
                        [dict(r,warmup=0) if r is target else r for r in self.tuned]):
            with self.assertRaises(ValueError):
                tuned_times(records)

    def test_hippo_r2_identity_and_shape(self):
        from validation.hippo import evaluate, SOURCE, CHANNELS
        import numpy as np
        with np.load(SOURCE/'R2.npz',allow_pickle=False) as ref:
            candidate = {k:ref[k] for k in CHANNELS}
        self.assertTrue(evaluate(candidate)['all_channels_under_target'])
        candidate['total_force'] *= 1.001
        self.assertFalse(evaluate(candidate)['all_channels_under_target'])
        candidate['total_force'] = candidate['total_force'][:4]
        with self.assertRaises(ValueError):
            evaluate(candidate)

    def test_paper_subsets(self):
        study = check(ROOT)
        for ref in ('R7','R8'):
            self.assertEqual(study[ref]['all']['lower'],35)
            self.assertEqual(study[ref]['outside_screen']['n'],30)
            self.assertEqual(study[ref]['later_only']['n'],20)


if __name__=='__main__':
    unittest.main()
