"""Replay nested choices and outer scores with an independent NumPy gate."""
import numpy as np

import context_adaptive_hybrid_v6 as e


def correction(obj, group):
    state = obj['state']; channel = group['channel']
    logits = np.broadcast_to(np.array(state['channel_bias'], dtype='float32')[channel], (len(group['anchor']), 5)).copy()
    if obj['adaptive']:
        logits += np.einsum('nf,kf->nk', group['features'], np.array(state['context.weight'], dtype='float32'))
    logits[:, :4] -= logits[:, :4].max(axis=1, keepdims=True)
    weights = np.exp(logits[:, :4]); weights /= weights.sum(axis=1, keepdims=True)
    gate = 1 / (1 + np.exp(-np.clip(logits[:, 4], -60, 60)))
    return gate * ((weights * group['experts']).sum(axis=1) - group['anchor'])


def main():
    cfg = e.read(e.CFG); manifest = e.verify(); groups, centers, scales = e.load_groups(cfg, manifest)
    folds = e.read(e.OUT / 'folds.json'); scores = e.read(e.OUT / 'scores.json')
    assert folds['manifest_sha256'] == e.digest(e.OUT / 'manifest.json')
    lookup = {(r['window'], r['fraction'], r['channel'], r['method']): r['nmae'] for r in scores['rows']}
    candidates = {c['name']: c for c in cfg['candidates']}; max_error = 0.; inner_count = 0; outer_count = 0
    cache = {}
    for fold in folds['folds']:
        outer = fold['outer_station']; train = fold['training_stations']
        assert outer not in train and set(train) == set(manifest['stations']) - {outer}
        for choice in fold['inner_choices']:
            vals = []
            for val in train:
                pair = tuple(s for s in train if s != val)
                assert outer not in pair and val not in pair
                key = ('|'.join(pair) + '|' + choice['candidate'], val)
                if key not in cache:
                    model = folds['inner_models'][key[0]]
                    cache[key] = [(g, correction(model, g)) for g in groups if g['station'] == val]
                values = []
                for g, delta in cache[key]:
                    pred = e.project(g['anchor'] + choice['strength'] * delta, g['channel'], centers, scales, cfg)
                    values.append(float(np.abs(pred - g['target']).mean()))
                val_score = float(np.mean(values)); error = abs(val_score - choice['station_scores'][val])
                max_error = max(max_error, error); assert error < 2e-6; vals.append(val_score); inner_count += 1
            assert abs(float(np.mean(vals)) - choice['mean_inner_nmae']) < 2e-6
        selected = min(fold['inner_choices'], key=lambda q: (q['mean_inner_nmae'], q['strength'],
            candidates[q['candidate']]['adaptive'], -candidates[q['candidate']]['regularization']))
        assert selected == fold['selection']
        for g in (q for q in groups if q['station'] == outer):
            pred = e.project(g['anchor'] + selected['strength'] * correction(fold['model'], g), g['channel'], centers, scales, cfg)
            value = float(np.abs(pred - g['target']).mean())
            error = abs(value - lookup[(g['window'], g['fraction'], e.CODES[g['channel']], 'v6')])
            max_error = max(max_error, error); assert error < 2e-6; outer_count += 1
    # Context feature construction must ignore hidden observations.
    z = np.arange(500 * 5, dtype=float).reshape(500, 5) / 100
    t = np.repeat(np.arange(150, 350), 5); x = np.ones((4, len(t))); anchor = np.zeros(len(t))
    before = e.features(z, x, anchor, t, .4, 100)
    z[150:350] += 10000
    assert np.array_equal(before, e.features(z, x, anchor, t, .4, 100))
    bundle = e.read(e.v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert e.digest(e.v5.v4.v3.BUNDLE / name) == h
    e.save(e.OUT / 'replay_verification.json', {'status': 'passed', 'inner_station_scores_replayed': inner_count,
        'outer_channel_scores_replayed': outer_count, 'max_nmae_difference': max_error,
        'hidden_context_invariance_verified': True, 'v1_files_verified': len(bundle['file_sha256']),
        'scores_sha256': e.digest(e.OUT / 'scores.json'), 'folds_sha256': e.digest(e.OUT / 'folds.json'),
        'script_sha256': e.digest(e.Path(__file__)), 'independent_final': False})
    print('Replayed', inner_count, 'inner station scores and', outer_count, 'outer channel scores')


if __name__ == '__main__':
    main()
