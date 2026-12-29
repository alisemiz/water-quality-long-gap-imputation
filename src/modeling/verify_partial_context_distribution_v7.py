"""Independent numerical replay of V7 selection, CRPS, WIS and event scores."""
import numpy as np

import partial_context_distribution_v7 as e


def empirical_crps(x, y):
    x = np.sort(np.asarray(x), axis=0); n = len(x)
    rank = (2 * np.arange(1, n + 1) - n - 1).reshape((n,) + (1,) * (x.ndim - 1))
    return float(np.mean(np.mean(np.abs(x - y), axis=0) - np.sum(rank * x, axis=0) / n**2))


def main():
    cfg = e.read(e.CFG); manifest = e.verify(); records, centers, scales = e.load(cfg, manifest)
    scores = e.read(e.OUT / 'scores.json'); stations = manifest['stations']
    bundle = e.read(e.v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert e.digest(e.v5.v4.v3.BUNDLE / name) == h
    assert len(e.read(e.OUT / 'forecast_hashes.json')) == 48
    def project(a, ch):
        return np.maximum(a, -centers[ch] / scales[ch]) if ch in cfg['hard_nonnegative_channels'] else a
    def predictions(key):
        r = records[key]; ch = key[1]; a = r['anchor']; x = r['experts']; avg = np.mean(x, axis=0)
        result = {'interpolation': a, **dict(zip(e.v5.KINDS, x)), 'equal_four': avg}
        result.update({f'mix_{s}': (1-s)*a+s*avg for s in cfg['mix_strengths'] if s != 1})
        return {k: project(v, ch) for k, v in result.items()}
    preds = {k: predictions(k) for k in records}
    def choose(train, ch, frac, pattern):
        names = list(preds[(train[0], ch, frac, pattern)])
        return min(names, key=lambda name: np.mean([np.mean(np.abs(preds[(s, ch, frac, pattern)][name] -
                       records[(s, ch, frac, pattern)]['target'])) for s in train]))
    lookup = {(r['station'], r['channel'], r['fraction'], r['pattern'], r['method']): r for r in scores['distribution_rows']}
    maximum, count = 0., 0
    for sel in scores['selections']:
        outer, frac, pat = sel['outer'], sel['fraction'], sel['pattern']; ch = e.v5.CODES.index(sel['channel'])
        train = [s for s in stations if s != outer]; key = (outer, ch, frac, pat)
        assert choose(train, ch, frac, pat) == sel['selected']
        donor = {s: choose([t for t in train if t != s], ch, frac, pat) for s in train}
        assert donor == sel['donor_crossfit_candidates']
        y = records[key]['target']; anchor = preds[key]['interpolation']; selected = preds[key][sel['selected']]
        residual = np.stack([records[(s, ch, frac, pat)]['target'] - preds[(s, ch, frac, pat)][donor[s]] for s in train])
        ar = np.stack([records[(s, ch, frac, pat)]['target'] - preds[(s, ch, frac, pat)]['interpolation'] for s in train])
        distributions = {'selected_point': selected[None], 'interpolation_point': anchor[None],
                         'selected_empirical': project(selected + residual, ch), 'interpolation_empirical': project(anchor + ar, ch)}
        for name, x in distributions.items():
            row = lookup[(outer, sel['channel'], frac, pat, name)]
            crps = empirical_crps(x, y)
            losses = []
            for p in [.5] + [q for level in cfg['interval_levels'] for q in ((1-level)/2, (1+level)/2)]:
                q = np.quantile(x, p, axis=0); diff = y - q
                losses.append(np.mean(np.maximum(p * diff, (p-1) * diff)))
            wis = float(sum(losses) / (len(cfg['interval_levels']) + .5))
            error = max(abs(crps-row['crps']), abs(wis-row['wis']))
            maximum = max(maximum, error); assert error < 1e-9; count += 1
            for level in cfg['interval_levels']:
                lo, hi = np.quantile(x, [(1-level)/2, (1+level)/2], axis=0)
                coverage = float(np.mean((y >= lo) & (y <= hi)))
                assert abs(coverage - row['coverage'][str(level)]) < 1e-12
    e.save(e.OUT / 'replay_verification.json', {'status': 'passed', 'distribution_rows_replayed': count,
        'maximum_crps_wis_difference': maximum, 'station_exclusion_verified': True,
        'v1_files_verified': len(bundle['file_sha256']), 'scores_sha256': e.digest(e.OUT / 'scores.json'),
        'script_sha256': e.digest(e.Path(__file__)), 'independent_final': False})
    print('Replayed', count, 'distribution scores and verified station exclusions')


if __name__ == '__main__':
    main()
