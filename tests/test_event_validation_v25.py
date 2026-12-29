"""Regression tests for the frozen V25 event correction and scoring helpers."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/modeling'))
import event_context_v25b as model
import report_event_validation_v25 as report


class ValidationTests(unittest.TestCase):
    def test_correction_uses_no_target_and_is_bounded(self):
        rng = np.random.default_rng(25)
        g = {'x': rng.normal(size=(120, 5)), 'base_w': np.array([.6, .1, .1, .1, .1]),
             'lo': -1., 'hi': 1., 'floor': -10.}
        cfg = model.ev.read(model.CFG)
        opt = {'tilt': -1., 'scale': 1., 'adaptive': .5}
        p = model.predict(g, opt, cfg)
        np.testing.assert_allclose(p, model.predict(dict(g, y=rng.normal(size=120)), opt, cfg))
        self.assertLessEqual(np.max(np.abs(p - g['x'] @ g['base_w'])), cfg['correction_limit'] + 1e-6)
        self.assertGreaterEqual(p.min(), g['floor'])

    def test_common_defined_event_support(self):
        rows = []
        for w, a, b in [('a', .8, .4), ('b', None, .2), ('c', .6, None)]:
            for method, value in [('event', a), ('seasonal_var', b)]:
                rows.append({'station': 's', 'window': w, 'fraction': .5,
                             'scenario': 'single', 'method': method, 'high_event_f1': value})
        r = report.event_pair(rows, 'event', 'seasonal_var', 'high_event_f1', model.ev.read(report.m.CFG))
        self.assertEqual((r['common_blocks'], r['total_blocks'], r['stations']), (1, 3, 1))
        self.assertAlmostEqual(r['difference'], .4)


if __name__ == '__main__':
    unittest.main()
