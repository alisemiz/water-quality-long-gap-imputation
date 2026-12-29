"""Replay V13b held-out scores from frozen forecasts and recorded weights."""
import numpy as np

import crossfit_fusion_v13b as cf


def run():
    ev = cf.ev
    score = ev.read(cf.OUT / 'scores.json')
    assert score['plan_sha256'] == ev.sha(cf.OUT / 'plan.json')
    assert score['forecast_hashes_sha256'] == ev.sha(ev.OUT / 'forecast_hashes.json')
    folds = {(r['heldout'], r['channel'], r['scenario']): r for r in score['folds']}
    rows = {(r['window'], r['fraction'], r['channel'], r['scenario'], r['method']): r for r in score['rows']}
    _, centers, scales = ev.forecast.v7.environment()
    floor = -centers / scales
    hashes = ev.read(ev.OUT / 'forecast_hashes.json')['files']
    count = 0
    for fold in folds.values():
        assert fold['heldout'] not in fold['training_stations']
        for w in fold['weights'].values():
            assert np.isclose(sum(w), 1) and np.all(np.array(w) >= cf.LOWER - 1e-9)
    for window in ev.read(ev.OUT / 'plan.json')['windows']:
        for frac in (.4, .5, .6):
            for ch, code in enumerate(ev.CODES):
                for scenario, label in [('single', f'single_{ch}'), ('all_hidden', 'all_hidden')]:
                    name = f'forecasts/{window["id"]}_{frac:.1f}_{label}.npz'
                    assert ev.sha(ev.OUT / name) == hashes[name]
                    with np.load(ev.OUT / name, allow_pickle=False) as f:
                        j = list(f['channels']).index(ch)
                        x, a, y = f['experts'][:, :, j], f['anchor'][:, j], f['target'][:, j]
                    valid = np.isfinite(y) & np.isfinite(a) & np.all(np.isfinite(x), axis=0)
                    design = np.column_stack([a[valid], x[:, valid].T])
                    fold = folds[(window['station'], code, scenario)]
                    for method, weights in fold['weights'].items():
                        raw = design @ np.array(weights)
                        pred = np.maximum(raw, floor[ch]) if ch in (1, 2, 4) else raw
                        actual = float(np.mean(np.abs(pred - y[valid])))
                        stored = rows[(window['id'], frac, code, scenario, method)]['nmae']
                        assert np.isclose(actual, stored, rtol=1e-8, atol=1e-10), (actual, stored)
                        count += 1
    result = {'status': 'passed', 'heldout_score_replays': count, 'folds': len(folds),
              'scores_sha256': ev.sha(cf.OUT / 'scores.json')}
    ev.save(cf.OUT / 'audit.json', result)
    print(result)


if __name__ == '__main__':
    run()
