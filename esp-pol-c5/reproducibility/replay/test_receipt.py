"""Offline regression tests. No CUDA or OpenMM is imported."""
from unittest import TestCase,main
from unittest.mock import Mock
import json,os
import receipt
from query import PARAM,parameters

class Inputs(TestCase):
    def setUp(self):
        saved=json.loads((receipt.D/'a80_runtime.json').read_text())['rows']
        self.record=next(r['readback'] for r in saved if r['method']=='ESP')

    def test_archived_readback(self):
        receipt.test_amoeba(self.record,80,.9)
        for field,new in [('P_charge',4),('electrostatic_grid',[60]*3),('readback_exact',False),
                          ('coefficient_path','other.profile'),('loaded_file_fingerprint','changed'),
                          ('spline_fingerprint','changed'),('cutoff_nm',.7)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                receipt.test_amoeba(dict(self.record,**{field:new}),80,.9)
        with receipt.messages() as rows:
            os.write(2,(receipt.TAG+json.dumps(self.record)+'\n').encode())
        self.assertEqual(rows,[self.record])

    def test_context_validation(self):
        f=Mock(PMEKernel=0,ESPKernel=1)
        for key,(method,_,_,grid) in PARAM.items():
            with self.subTest(key=key):
                parameters(key)
                self.assertEqual(any(k.endswith('COEFFICIENTS') for k in os.environ if k.startswith('OPENMM_')),method=='ESP')
                if method=='ESP' and key[0]!='H':
                    self.assertEqual(int(os.environ['OPENMM_AMOEBA_ESP_C3_GRID']),grid)
                disp={'Hesp':42,'Hpme':96}.get(key)
                f.getReciprocalSpaceKernelType.return_value=int(method=='ESP')
                f.getPMEParametersInContext.return_value=(0,grid,grid,grid)
                f.getDPMEParametersInContext.return_value=(0,disp,disp,disp)
                self.assertEqual(receipt.grids(f,None,method,grid,disp)['electrostatics'],[grid]*3)
                with self.assertRaises(ValueError):receipt.grids(f,None,method,grid+1,disp)
                with self.assertRaises(ValueError):receipt.grids(f,None,'PME' if method=='ESP' else 'ESP',grid,disp)
                if disp:
                    with self.assertRaises(ValueError):receipt.grids(f,None,method,grid,disp+1)

if __name__=='__main__':main()
