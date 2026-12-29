"""V24 frozen-gate and expert-removal invariants."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/modeling'))
import context_validation_v24 as m


class ValidationTests(unittest.TestCase):
    def test_frozen_gate_and_expert_removal(self):
        cfg=m.ev.read(m.v23.CFG)
        gate=m.ev.read(m.v23.OUT/'frozen_gate.json')['gate']
        rng=np.random.default_rng(24)
        f=rng.normal(size=len(m.v23.FEATURE_NAMES)).astype('float32')
        x=rng.normal(size=(100,5))
        w=m.v23.weights(f,gate,cfg)
        self.assertAlmostEqual(w.sum(),1)
        self.assertTrue(np.all(w[1:]>=cfg['neural_floor']-1e-10))
        for index in range(1,5):
            ff=f.copy();j=4+index
            if j<len(gate['mean']):ff[j]=gate['mean'][j]
            expected=m.v23.weights(ff,gate,cfg);expected[index]=0;expected/=expected.sum()
            np.testing.assert_allclose(m.remove_expert(x,f,gate,cfg,index),x@expected)

    def test_hidden_context_does_not_change_features(self):
        rng=np.random.default_rng(25)
        z=rng.normal(size=(2880,5));ti=np.arange(600,1800)
        mask=np.zeros(z.shape,bool);mask[np.ix_(ti,[2,0,3])]=True
        x=rng.normal(size=(len(ti),5))
        f=m.v23.context(z,mask,ti,x);z[mask]=1e10
        np.testing.assert_allclose(f,m.v23.context(z,mask,ti,x))


if __name__=='__main__':unittest.main()
