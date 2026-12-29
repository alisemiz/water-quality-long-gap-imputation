import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/modeling'))
import context_adaptive_hybrid_v6 as v6


class ContextGateTests(unittest.TestCase):
    def test_gap_values_do_not_enter_context(self):
        z = np.arange(2500, dtype=float).reshape(500, 5) / 100
        time = np.repeat(np.arange(150, 350), 5)
        experts = np.ones((4, len(time))); anchor = np.zeros(len(time))
        first = v6.features(z, experts, anchor, time, 0.4, 100)
        z[150:350] += 10000
        np.testing.assert_array_equal(first, v6.features(z, experts, anchor, time, 0.4, 100))
        self.assertEqual(first.shape[1], 28)

    def test_gate_weights_and_zero_strength(self):
        for adaptive in (False, True):
            model = v6.Gate(adaptive)
            weights, gate = model(torch.randn(12, 28), torch.tensor(2))
            self.assertTrue(torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1))))
            self.assertTrue(torch.all((gate >= 0) & (gate <= 1)))
            g = {'channel': 2, 'features': np.zeros((12, 28), dtype='float32'),
                 'anchor': np.full(12, 2.), 'experts': np.ones((12, 4))}
            p, _, _ = v6.prediction(model, g, 0., np.zeros(5), np.ones(5), {'hard_nonnegative_channels': [1, 2, 4]})
            np.testing.assert_array_equal(p, g['anchor'])


if __name__ == '__main__':
    unittest.main()
