"""Small leakage and gate tests; no checkpoints or network required."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/modeling'))
import reliability_hybrid_v20a as v


class ReliabilityTests(unittest.TestCase):
    def test_hidden_truth_cannot_change_features(self):
        rng=np.random.default_rng(27);z=rng.normal(size=(2880,5))
        _,scenario,channels,ti,mask=next(v.cases({'days':30}))
        poisoned=z.copy();poisoned[mask]=1e6
        calls=[]
        def fake_neural(models,values,artificial,times,chs,hidden=None):
            hidden=artificial if hidden is None else hidden
            calls.append((artificial.copy(),hidden.copy()))
            self.assertTrue(np.all(hidden[mask]))
            self.assertFalse(np.any(artificial&mask))
            return np.zeros((4,len(times),len(chs)))
        with patch.object(v,'neural',side_effect=fake_neural):
            a,_=v.make_case(None,z,mask,ti,channels,np.zeros((4,len(ti),len(channels))))
            b,_=v.make_case(None,poisoned,mask,ti,channels,np.zeros((4,len(ti),len(channels))))
        for key in ('x','pseudo_x','pseudo_y','pseudo_time'):
            np.testing.assert_allclose(a[key],b[key],equal_nan=True)
        self.assertTrue(np.all(b['y']==1e6))
        self.assertEqual(len(calls),4)
        for artificial,_ in calls:
            for ch in range(5):
                ids=np.flatnonzero(artificial[:,ch])
                if len(ids):self.assertEqual(ids[-1]-ids[0]+1,len(ids))

    def test_gate_normalized_and_fallback(self):
        errors=np.array([.1,.3,.3,.01,.4,.4,.4])
        weights=v.gate(errors,.75,2)
        self.assertAlmostEqual(weights.sum(),1)
        self.assertGreater(weights[3],weights[4])
        np.testing.assert_array_equal(v.gate(None,.5,2),[1,0,0,0,0,0,0])
        np.testing.assert_array_equal(v.gate(errors,1,0),[1,0,0,0,0,0,0])


if __name__=='__main__':unittest.main()
