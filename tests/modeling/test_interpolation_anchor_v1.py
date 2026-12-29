import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/modeling'))
from interpolation_anchor_reference_v1 import anchor_reference,physical_residual_decode

class AnchorTests(unittest.TestCase):
    def case(self):
        values=[float(t+c) for t in range(7) for c in range(5)]
        visible=[1]*35;mask=[0]*35
        for t in (2,3,4):
            for c in range(5):visible[t*5+c]=0;mask[t*5+c]=1;values[t*5+c]=float('nan')
        return values,visible,mask

    def test_visible_linear_hidden_poison_and_nearest_boundaries(self):
        v,i,m=self.case()
        v[0]=1e8;v[6*5]=-1e8
        anchor,details=anchor_reference(v,i,m,(7,5))
        for t in (2,3,4):
            for c in range(5):self.assertAlmostEqual(anchor[t*5+c],t+c)
        poisoned=[x if seen else 1e99 for x,seen in zip(v,i)]
        self.assertEqual(anchor,anchor_reference(poisoned,i,m,(7,5))[0])
        self.assertEqual(details['00010']['left'],1)
        self.assertEqual(details['00010']['right'],5)

    def test_missing_boundaries_fallback_no_target_and_physical_decode(self):
        v,i,m=self.case()
        for c,ts in ((0,(0,1)),(1,(5,6)),(2,(0,1,5,6))):
            for t in ts:i[t*5+c]=0;v[t*5+c]=float('nan')
        anchor,details=anchor_reference(v,i,m,(7,5))
        for c in (0,1,2):
            self.assertTrue(details[('00010','00095','00300')[c]]['fallback'])
            self.assertTrue(all(anchor[t*5+c]==0 for t in range(7)))
        self.assertEqual(physical_residual_decode(.5,.25,20.,4.),23.)
        self.assertEqual(physical_residual_decode(0.,0.,20.,4.),20.)
        self.assertTrue(all(x==0 for x in anchor_reference(v,i,[0]*35,(7,5))[0]))

    def test_invalid_mask_and_nonfinite_visible_rejected(self):
        v,i,m=self.case();m[3*5]=0
        with self.assertRaises(ValueError):anchor_reference(v,i,m,(7,5))
        v,i,m=self.case();v[0]=float('nan')
        with self.assertRaises(ValueError):anchor_reference(v,i,m,(7,5))
        v,i,m=self.case();i[2*5]=1
        with self.assertRaises(ValueError):anchor_reference(v,i,m,(7,5))
        with self.assertRaises(ValueError):physical_residual_decode(0.,0.,1.,0.)

    def test_torch_synthetic_runtime_contracts(self):
        try:import torch
        except ImportError:self.skipTest('Torch is unavailable locally; mandatory in Colab before real optimizer steps')
        from interpolation_anchor_runtime_checks_v1 import run_checks
        report=run_checks(torch,torch.device('cpu'))
        self.assertEqual(report['real_data_optimizer_steps'],0)
        self.assertGreaterEqual(len(report['checks']),9)

if __name__=='__main__':unittest.main()
