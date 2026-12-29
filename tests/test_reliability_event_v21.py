"""V21 prediction invariants without checkpoints."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/modeling'))
import reliability_event_hybrid_v21 as v


class EventGateTests(unittest.TestCase):
    def test_hidden_truth_does_not_change_prediction(self):
        rng=np.random.default_rng(21)
        g={'ch':2,'x':rng.normal(size=(100,7)),'px':rng.normal(size=(384,7)),
           'py':rng.normal(size=384),'errors':np.ones(7),'y':rng.normal(size=100)}
        cfg=v.ev.read(v.CFG);floor=np.full(5,-10.)
        p,w=v.predict(g,(.85,2,1),cfg,floor)
        g['y'][:]=1e9
        q,u=v.predict(g,(.85,2,1),cfg,floor)
        np.testing.assert_allclose(p,q);np.testing.assert_allclose(w,u)
        self.assertAlmostEqual(w.sum(),1)

    def test_no_amplitude_and_ablation(self):
        g={'ch':2,'x':np.ones((30,7)),'px':np.ones((384,7)),
           'py':np.arange(384),'errors':np.arange(1,8,dtype=float)}
        cfg=v.ev.read(v.CFG);floor=np.full(5,-10.)
        p,w=v.predict(g,(.85,1,0),cfg,floor,3)
        self.assertEqual(w[3],0);self.assertAlmostEqual(w.sum(),1)
        np.testing.assert_allclose(p,1)


if __name__=='__main__':unittest.main()
