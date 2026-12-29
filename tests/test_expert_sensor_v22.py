"""Small deterministic tests for V22 selection, masks and paired statistics."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/modeling'))
import expert_sensor_v22 as m
import report_expert_sensor_v22 as report


class ExpertSensorTests(unittest.TestCase):
    def test_candidates_and_masks(self):
        cfg=m.ev.read(m.CFG)
        bank=list(m.candidates(cfg))
        self.assertEqual(len(bank),140)
        for kind,w in bank:
            self.assertAlmostEqual(w.sum(),1)
            self.assertTrue((w>=0).all())
            if kind=='full_four':self.assertTrue((w[1:]>=cfg['full_expert_floor']-1e-12).all())
        targets={}
        for frac,scenario,ti,mask in m.cases({'days':30}):
            self.assertTrue(mask[ti,2].all())
            self.assertEqual(mask.sum(),len(ti)*len(m.SCENARIOS[scenario]))
            if frac in targets:np.testing.assert_array_equal(ti,targets[frac])
            else:targets[frac]=ti

    def test_loss_and_paired_statistics(self):
        cfg=m.ev.read(m.CFG)
        x=np.ones((100,5));y=np.ones(100)
        loss=m.losses(x,y,np.array([[1,0,0,0,0],[.2]*5]),cfg)
        np.testing.assert_allclose(loss,0)
        rows=[{'station':str(s),'window':str(s),'fraction':.4,'scenario':sc,
               'method':'selected','nmae':val} for s in range(3)
              for sc,val in [('single',1.),('hide_ph',2.)]]
        r=report.paired(rows,('hide_ph','selected'),('single','selected'),cfg)
        self.assertEqual(r['positive'],3)
        self.assertEqual(r['difference_95'],[1.,1.])
        self.assertAlmostEqual(report.sign_p([1,1,1]),.25)
        np.testing.assert_allclose(report.holm([.01,.04,.03,.2]),[.04,.09,.09,.2])

    def test_visible_only_statistical_design(self):
        rng=np.random.default_rng(22)
        z=rng.normal(size=(30*96,5))
        ti=np.arange(1000,1300)
        mask=np.zeros(z.shape,dtype=bool);mask[np.ix_(ti,[2,0])]=True
        experts=np.zeros((4,len(ti),1))
        x,_=m.v.design(z,mask,ti,[2],experts)
        z[mask]=1e8
        y,_=m.v.design(z,mask,ti,[2],experts)
        np.testing.assert_allclose(x,y)


if __name__=='__main__':unittest.main()
