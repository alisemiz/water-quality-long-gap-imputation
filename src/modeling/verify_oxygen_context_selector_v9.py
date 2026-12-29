"""Independent nested-selection, ridge and outer-score replay for V9."""
from itertools import groupby

import numpy as np

import oxygen_context_selector_v9 as e


def ridge(groups, penalty):
    counts = {s: sum(g['station'] == s for g in groups) for s in {g['station'] for g in groups}}
    w = np.array([1/counts[g['station']] for g in groups]); w /= w.sum()
    x = np.stack([g['features'] for g in groups]); y = np.array([g['gain'] for g in groups])
    mean = np.average(x, weights=w, axis=0)
    std = np.maximum(np.sqrt(np.average((x-mean)**2, weights=w, axis=0)), .1)
    design = np.column_stack([np.ones(len(x)), (x-mean)/std])
    regularizer = np.diag([0.] + [penalty]*x.shape[1])
    beta = np.linalg.solve(design.T@(w[:, None]*design)+regularizer, design.T@(w*y))
    return mean, std, beta


def predict(model, group, rule):
    mean, std, beta = model; z = (group['features']-mean)/std
    gain = float(np.r_[1., z]@beta); distance = float(np.max(np.abs(z)))
    return float(gain > rule['margin'] and (rule['ood'] is None or distance <= rule['ood']))


def longest(x):
    return max((sum(1 for _ in run) for v, run in groupby(x) if v), default=0)/4


def main():
    cfg = e.read(e.CFG); manifest = e.verify(); groups, _, centers, scales = e.load(cfg)
    folds = e.read(e.OUT / 'folds.json'); scores = e.read(e.OUT / 'scores.json')
    assert folds['manifest_sha256'] == e.digest(e.OUT / 'manifest.json')
    lookup = {(r['window'], r['fraction'], r['pattern'], r['method']): r for r in scores['rows']}
    cache, max_error, inner_count, outer_count = {}, 0., 0, 0
    def train(stations, penalty):
        key = (tuple(sorted(stations)), penalty)
        if key not in cache:
            cache[key] = ridge([g for g in groups if g['station'] in stations], penalty)
        return cache[key]
    for fold in folds['folds']:
        outer = fold['outer']; training = fold['training_stations']
        assert set(training) == set(manifest['stations']) - {outer}
        for choice in fold['inner_choices']:
            rule = choice['rule']; values = []
            for val in training:
                inner = [s for s in training if s != val]
                model = train(inner, rule['penalty']) if rule['kind'] == 'ridge' else None
                errors = []
                for g in groups:
                    if g['station'] != val: continue
                    alpha = rule['alpha'] if model is None else predict(model, g, rule)
                    errors.append(np.abs((1-alpha)*g['anchor']+alpha*g['hybrid']-g['target']).mean())
                value = float(np.mean(errors)); err = abs(value-choice['station_scores'][val])
                max_error = max(max_error, err); assert err < 1e-8; values.append(value); inner_count += 1
            assert abs(np.mean(values)-choice['mean_nmae']) < 1e-8
        def order(q):
            r = q['rule']
            return (q['mean_nmae'], 0 if r['kind']=='constant' else 1, r.get('alpha',1), -r.get('penalty',0), -r.get('margin',0), r.get('ood') is None)
        assert min(fold['inner_choices'], key=order) == fold['selected']
        rule = fold['selected']['rule']; model = train(training, rule['penalty']) if rule['kind']=='ridge' else None
        lo, hi = np.quantile(np.concatenate([g['target'] for g in groups if g['station'] in training and
                                             g['fraction']==.6 and g['pattern']=='all_hidden']), [.1,.9])
        for g in groups:
            if g['station'] != outer: continue
            a = rule['alpha'] if model is None else predict(model, g, rule)
            for method, alpha in [('interpolation',0.), ('equal_four',1.), ('v9',a), ('oracle_binary',float(g['gain']>0))]:
                p = (1-alpha)*g['anchor']+alpha*g['hybrid']; y = g['target']
                row = lookup[(g['window'],g['fraction'],g['pattern'],method)]
                expected = [np.abs(p-y).mean(), abs(p.max()-y.max()), abs(p.min()-y.min()),
                    abs(int(p.argmax())-int(y.argmax()))/4, abs(int(p.argmin())-int(y.argmin()))/4,
                    abs(longest(p>hi)-longest(y>hi)), abs(longest(p<lo)-longest(y<lo))]
                keys = ['nmae','peak_error','dip_error','peak_time_error_hours','dip_time_error_hours','high_longest_error_hours','low_longest_error_hours']
                error = max(abs(float(v)-row[k]) for v,k in zip(expected,keys)); max_error = max(max_error,error)
                assert error < 1e-8; outer_count += 1
    # Hidden-gap mutation cannot affect observable context features.
    rng = np.random.default_rng(42); z = rng.normal(size=(1000,5)); t = np.arange(300,700)
    x, anchor = rng.normal(size=(4,len(t))), rng.normal(size=len(t))
    for hidden in ([2], [0,2], [0,1,2,3,4]):
        _, before = e.context_features(z,t,hidden,x,anchor,.4,192)
        changed = z.copy(); changed[np.ix_(t, hidden)] += 10000
        _, after = e.context_features(changed,t,hidden,x,anchor,.4,192)
        assert np.array_equal(before,after)
    bundle = e.read(e.v7.v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    for name,h in bundle['file_sha256'].items():
        assert e.digest(e.v7.v5.v4.v3.BUNDLE / name) == h
    e.save(e.OUT / 'verification.json', {'status':'passed','inner_station_scores_replayed':inner_count,
        'outer_method_rows_replayed':outer_count,'max_numeric_difference':max_error,'hidden_context_invariance':True,
        'v1_files_verified':len(bundle['file_sha256']),'scores_sha256':e.digest(e.OUT / 'scores.json'),
        'folds_sha256':e.digest(e.OUT / 'folds.json'),'script_sha256':e.digest(e.Path(__file__)),'independent_final':False})
    print('Verified',inner_count,'inner scores and',outer_count,'outer rows')


if __name__ == '__main__':
    main()
