"""Deterministic V23 context and gate invariants."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/modeling'))
import context_expert_v23 as m


class ContextTests(unittest.TestCase):
    def test_hidden_values_are_not_features(self):
        rng=np.random.default_rng(23);z=rng.normal(size=(2880,5))
        ti=np.arange(900,2000);mask=np.zeros(z.shape,bool);mask[np.ix_(ti,[2,0])]=True
        x=rng.normal(size=(len(ti),5))
        a=m.context(z,mask,ti,x);z[mask]=1e9
        np.testing.assert_allclose(a,m.context(z,mask,ti,x))

    def test_gate_constraints_and_fit(self):
        cfg=m.ev.read(m.CFG);cfg=dict(cfg,epochs=2,sample_points=32)
        rng=np.random.default_rng(23)
        gs=[{'station':str(i//2),'x':rng.normal(size=(150,5)).astype('float32'),
             'y':rng.normal(size=150).astype('float32'),
             'features':rng.normal(size=len(m.FEATURE_NAMES)).astype('float32')} for i in range(6)]
        gate=m.fit_gate(gs,'context',.1,cfg)
        w=m.weights(gs[0]['features'],gate,cfg)
        self.assertAlmostEqual(w.sum(),1)
        self.assertTrue(np.all(w[1:]>=cfg['neural_floor']-1e-8))
        self.assertTrue(np.isfinite(m.evaluate_gate(gs,gate,cfg)['0']).all())


if __name__=='__main__':unittest.main()
