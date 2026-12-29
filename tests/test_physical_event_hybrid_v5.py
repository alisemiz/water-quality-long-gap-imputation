import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/modeling'))
from physical_event_hybrid_v5 import LinearResidual


class LinearResidualTests(unittest.TestCase):
    def test_initial_and_zero_shrink(self):
        model = LinearResidual(0.25, 0.75)
        x = torch.randn(32, 23)
        self.assertTrue(torch.equal(model(x), torch.zeros(32)))
        with torch.no_grad():
            model.linear.bias.fill_(10)
        self.assertTrue(torch.all(model(x).abs() <= 0.1875))
        model.shrink = 0
        self.assertTrue(torch.equal(model(x), torch.zeros(32)))


if __name__ == '__main__':
    unittest.main()
