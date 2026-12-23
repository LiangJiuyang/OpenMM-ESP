"""CPU coverage for the fresh-build comparison, independent of the new results."""
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT/'data-files.json').exists(),'companion data required')
class RebuiltTests(unittest.TestCase):
    def test_timing_uses_each_measured_pair_once(self):
        from validation.rebuilt import time_report
        cases=[dict(PME=10.,ESP=4.),dict(PME=10.,ESP=6.)]
        self.assertEqual(time_report(cases)['ratio'],2.)
        with self.assertRaises(ValueError):
            time_report([*cases,dict(PME=10.)])

    def test_total_force_does_not_define_joint_error(self):
        from validation.rebuilt import peaks
        self.assertEqual(peaks([[1.,2.,9.,2.]])['joint'],2.)
        with self.assertRaises(AssertionError):
            peaks([[1.,2.,9.,9.]])
        with self.assertRaises(ValueError):
            peaks([[1.,2.,float('inf'),2.]])

    def test_same_card_and_distinct_builds(self):
        from validation.rebuilt import CASES, check_identity
        study={k:{'device':'NVIDIA H100 PCIe, device-02','plugin':str(i)*64}
               for i,k in enumerate(CASES)}
        check_identity(study)
        study['paired']['device']='NVIDIA H100 PCIe, device-01'
        with self.assertRaises(ValueError):
            check_identity(study)
        study['paired']['device']=study['hippo']['device']
        study['finalists']['plugin']=study['hippo']['plugin']
        with self.assertRaises(ValueError):
            check_identity(study)

    def test_rigid_water_projection(self):
        import numpy as np
        from reproducibility.rigid_water import rigid, F
        with np.load(F/'R2.npz',allow_pickle=False) as z:
            ref=z['total_force']
        rows=list(rigid({'doubled':2*ref}))
        self.assertEqual([r['frame'] for r in rows],list(range(15,20)))
        for r in rows:
            self.assertEqual([r[k] for k in ('site','molecular_force','torque')],[1.,1.,1.])
        with self.assertRaises(ValueError):
            list(rigid({'incomplete':ref[:4]}))

    def test_paired_reader_on_archived_run(self):
        from validation.rebuilt import fixed
        from validation.regression import summarize
        old=ROOT/'validation/raw'
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for x in old.iterdir():
                if x.suffix in {'.jsonl','.npz'}:
                    (folder/x.name).symlink_to(x)
            (folder/'report.json').write_text(json.dumps(summarize(old)))
            result=fixed(folder)
        self.assertEqual(result['shared_inputs'],25)
        self.assertAlmostEqual(result['timing']['ratio'],1.524041626686105,places=12)
        self.assertEqual(result['after']['R8']['lower_on_shared'],25)
        self.assertEqual(result['after']['R8']['lower_on_endpoints'],10)
        self.assertEqual(result['change']['ESP']['dipole'],0.)


if __name__=='__main__':
    unittest.main()
