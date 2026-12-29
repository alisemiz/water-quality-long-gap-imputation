import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/modeling'))
import physical_event_hybrid_v4 as v4


class PhysicalEventHybridTests(unittest.TestCase):
    def test_hidden_targets_do_not_enter_features(self):
        z = np.arange(100, dtype=float).reshape(20, 5) / 10
        time = np.repeat(np.arange(5, 10), 2); channel = np.tile([0, 2], 5)
        experts = np.ones((4, len(time))); anchor = np.zeros(len(time))
        env = (np.zeros(5), np.ones(5), np.full((5, 4), 0.25), np.ones(5), np.zeros((2, 5)))
        first = v4.record(z, experts, anchor, z[time, channel], channel, time, env)
        changed = z.copy(); changed[time, channel] += 10000
        second = v4.record(changed, experts, anchor, changed[time, channel], channel, time, env)
        np.testing.assert_array_equal(first['features'], second['features'])
        self.assertEqual(first['features'].shape[1], 23)

    def test_projection_and_initial_residual(self):
        env = (np.array([1., 260., 9.9, 7.9, 6.7]), np.array([1., 394., 3.9, .6, 10.6]))
        raw = torch.tensor([-100., 1.])
        for channel in (1, 2, 4):
            projected = v4.project(raw, channel, env)
            self.assertTrue(torch.all(projected * env[1][channel] + env[0][channel] >= -1e-5))
        self.assertTrue(torch.equal(v4.project(raw, 0, env), raw))
        model = v4.Residual(32, .5)
        self.assertTrue(torch.equal(model(torch.randn(8, 23)), torch.zeros(8)))


if __name__ == '__main__':
    unittest.main()
