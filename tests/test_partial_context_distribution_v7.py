import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/modeling'))
import partial_context_distribution_v7 as v7
from verify_partial_context_distribution_v7 import empirical_crps


class DistributionTests(unittest.TestCase):
    def test_crps_point_mass_and_two_members(self):
        self.assertAlmostEqual(v7.crps(np.array([[2., 3.]]), np.array([1., 5.])), 1.5)
        x = np.array([[0., 2.], [2., 4.], [3., 5.]])
        y = np.array([1., 4.])
        self.assertAlmostEqual(v7.crps(x, y), empirical_crps(x, y))

    def test_degenerate_intervals(self):
        x = np.array([[1., 2., 3., 4.]])
        m = v7.distribution_metrics(x, x[0], [0.5, 0.8], 0, 5)
        self.assertEqual(m['crps'], 0)
        self.assertEqual(m['wis'], 0)
        self.assertEqual(m['coverage']['0.8'], 1)
        self.assertTrue(all(v == 0 for v in m['event_crps'].values()))


if __name__ == '__main__':
    unittest.main()
