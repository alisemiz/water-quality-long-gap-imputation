"""V25 bounded event head and visible-only feature tests."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/modeling'))
import event_context_v25 as m


class EventHeadTests(unittest.TestCase):
    def test_identity_and_bounded_fit(self):
        cfg=dict(m.ev.read(m.CFG),epochs=2,sample_points=32)
        rng=np.random.default_rng(25)
        groups=[]
        for i in range(4):
            x=rng.normal(size=(120,5)).astype('float32')
            w=np.array([.9,.025,.025,.025,.025],dtype='float32')
            p=x@w
            groups.append({'station':str(i//2),'scenario':('single','all_hidden')[i%2],
                'x':x,'base':p,'base_w':w,'local':rng.normal(size=(120,10)).astype('float32'),
                'global_features':rng.normal(size=21).astype('float32'),
                'y':rng.normal(size=120).astype('float32'),'position':np.linspace(0,1,120,dtype='float32'),
                'lo':-1.,'hi':1.,'floor':-10.})
        head=m.Head(21)
        import torch
        g=groups[0]
        args=[torch.tensor(a,dtype=torch.float32)[None] for a in
              (g['x'],g['local'],g['global_features'],g['base_w'],[g['lo'],g['hi']],g['floor'])]
        np.testing.assert_allclose(head(*args,cfg).detach().numpy()[0],g['base'],atol=1e-6)
        state=m.fit(groups,.1,.05,cfg);p=m.predict(g,state,cfg)
        self.assertTrue(np.isfinite(p).all())
        self.assertGreaterEqual(p.min(),g['floor'])
        self.assertLessEqual(np.abs(p-g['base']).max(),cfg['correction_limit']+1e-4+np.abs(g['base']).max())

    def test_selection_guard(self):
        scores=[{'a':[1.,2.]},{'a':[1.1,1.]},{'a':[1.01,1.5]}]
        self.assertEqual(m.choose(scores),2)


if __name__=='__main__':unittest.main()
