import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/modeling'))
import oxygen_context_selector_v9 as v9


class SelectorTests(unittest.TestCase):
    def test_hidden_context_invariance(self):
        rng = np.random.default_rng(3)
        z = rng.normal(size=(1000, 5)); t = np.arange(300, 700)
        experts = rng.normal(size=(4, len(t))); anchor = rng.normal(size=len(t))
        for hidden in ([2], [0, 2], [0, 1, 2, 3, 4]):
            names, features = v9.context_features(z, t, hidden, experts, anchor, .4, 192)
            changed = z.copy(); changed[np.ix_(t, hidden)] += 1000
            _, replay = v9.context_features(changed, t, hidden, experts, anchor, .4, 192)
            self.assertEqual(len(names), len(features)); np.testing.assert_array_equal(features, replay)

    def test_station_weighting_and_gate(self):
        groups = [{'station': s, 'features': np.array([x, 0.]), 'gain': x}
                  for s, x in [('a', 1.), ('a', 1.), ('b', -1.)]]
        model = v9.fit(groups, .1)
        self.assertAlmostEqual(model['intercept'], 0.)
        alpha, _, _ = v9.decide(model, groups[0], 0., None)
        self.assertEqual(alpha, 1)
        self.assertEqual(v9.decide(model, groups[-1], 0., None)[0], 0)


if __name__ == '__main__':
    unittest.main()
