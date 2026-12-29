"""Independent NumPy replay of V12 thresholds, fitted losses and hard metrics."""
import itertools
import json
from collections import Counter

import numpy as np

import oxygen_event_joint_v12 as pilot


def close(a, b):
    assert np.allclose(a, b, rtol=1e-9, atol=1e-10), (a, b)


def quantiles(groups, stations):
    gs = [g for g in groups if g['station'] in stations and g['pattern']=='target_only' and g['fraction']==.6]
    count = Counter(g['station'] for g in gs)
    points = sorted((float(v), 1/(len(stations)*count[g['station']]*len(g['target'])))
                    for g in gs for v in g['target'])
    values, weights = np.array(points).T
    return np.interp([.1,.9], np.cumsum(weights)-weights/2, values)


def prediction(g, model, floor):
    mix = sum(np.asarray(g['experts'][i], dtype=np.float64)*w for i,w in enumerate(model['weights']))
    return np.maximum((1-model['alpha'])*g['anchor'] + model['alpha']*mix, floor)


def softmax(a):
    e = np.exp(a-np.max(a)); return e/e.sum()


def sigmoid(a): return 1/(1+np.exp(-np.clip(a, -700, 700)))


def objective(groups, model, stations, floor, cfg, mode):
    gs = [g for g in groups if g['station'] in stations and g['pattern']=='target_only']
    counts = Counter(g['station'] for g in gs); lo, hi = model['thresholds']; total = 0.
    for g in gs:
        p = prediction(g, model, floor); y = np.asarray(g['target'], dtype=np.float64)
        loss = np.abs(p-y).mean()
        if mode == 'joint':
            t = np.linspace(0,1,len(y)); temp = cfg['soft_time_temperature']; dur = cfg['soft_duration_temperature']
            terms = {'nmae': loss, 'peak_error': abs(p.max()-y.max()), 'dip_error': abs(p.min()-y.min()),
                'std_error': abs(p.std()-y.std()),
                'peak_time_fraction': abs(softmax(p/temp)@t-softmax(y/temp)@t),
                'dip_time_fraction': abs(softmax(-p/temp)@t-softmax(-y/temp)@t),
                'high_duration_fraction': abs(sigmoid((p-hi)/dur).mean()-sigmoid((y-hi)/dur).mean()),
                'low_duration_fraction': abs(sigmoid((lo-p)/dur).mean()-sigmoid((lo-y)/dur).mean())}
            loss = sum(cfg['loss_weights'][k]*v for k,v in terms.items())
        total += loss/(len(stations)*counts[g['station']])
    w = np.array(model['weights'])
    return total + cfg['regularization']*(np.sum((w-.25)**2)+model['alpha']**2)


def hard(p, y, lo, hi, cfg):
    def run(mask):
        return max((sum(1 for _ in seq) for key, seq in itertools.groupby(mask) if key), default=0)
    n = len(y); d = max(n-1,1)
    r = {'nmae':float(np.mean(np.abs(p-y))), 'peak_error':float(abs(max(p)-max(y))),
         'dip_error':float(abs(min(p)-min(y))), 'std_error':float(abs(np.std(p)-np.std(y))),
         'variance_error':float(abs(np.var(p)-np.var(y))),
         'peak_time_fraction':abs(int(np.argmax(p))-int(np.argmax(y)))/d,
         'dip_time_fraction':abs(int(np.argmin(p))-int(np.argmin(y)))/d,
         'high_duration_fraction':abs(run(p>hi)-run(y>hi))/n,
         'low_duration_fraction':abs(run(p<lo)-run(y<lo))/n}
    r['joint_score'] = sum(cfg['loss_weights'][k]*r[k] for k in pilot.FIELDS)
    return r


def main():
    cfg = pilot.read(pilot.CFG); m = pilot.verify(); cal = pilot.read(pilot.OUT/'calibration.json')
    scores = pilot.read(pilot.OUT/'scores.json')
    assert cal['manifest_sha256'] == pilot.sha(pilot.OUT/'manifest.json')
    assert scores['calibration_sha256'] == pilot.sha(pilot.OUT/'calibration.json')
    assert cal['v10d_used'] is False
    groups, floor = pilot.old.old_groups(pilot.read(pilot.old.CFG))
    folds = {}
    for fold in cal['folds']:
        held = fold['heldout']; folds[held] = fold['models']
        for mode, model in fold['models'].items():
            stations = set(model['training_stations'])
            assert stations == set(m['stations'])-{held}
            close(quantiles(groups, stations), model['thresholds'])
            close(sum(model['weights']), 1)
            assert min(model['weights']) >= cfg['minimum_expert_weight'] and 0 < model['alpha'] < 1
            close(objective(groups, model, stations, floor, cfg, mode), model['trace'][-1][1])
    for mode, model in cal['full_development_models'].items():
        assert set(model['training_stations']) == set(m['stations'])
        close(quantiles(groups, set(m['stations'])), model['thresholds'])
        close(objective(groups, model, set(m['stations']), floor, cfg, mode), model['trace'][-1][1])
    v11 = pilot.read(pilot.old.OUT/'calibration.json')
    f11 = {f['heldout']:f['rule'] for f in v11['folds']}
    lookup = {(g['station'],g['window'],g['fraction'],g['pattern']):g for g in groups}
    for row in scores['rows']:
        key = tuple(row[k] for k in ('station','window','fraction','pattern')); g = lookup[key]
        models = folds[row['station']]; lo,hi = models['joint']['thresholds']
        rule = ({'alpha':0.,'weights':[.25]*4} if row['method']=='interpolation' else
                {'alpha':1.,'weights':[.25]*4} if row['method']=='equal_four' else
                f11[row['station']] if row['method']=='v11_nested' else models[row['method']])
        for k,v in hard(prediction(g, rule, floor), g['target'], lo, hi, cfg).items(): close(v, row[k])
    bundle = pilot.old.v7.v5.v4.v3.BUNDLE
    for name,h in pilot.read(bundle/'bundle_manifest.json')['file_sha256'].items(): assert pilot.sha(bundle/name)==h
    result = {'status':'passed', 'folds':len(folds), 'fitted_models_replayed':2*(len(folds)+1),
              'score_rows_replayed':len(scores['rows']), 'training_only_thresholds_verified':True,
              'frozen_bundle_verified':True, 'scores_sha256':pilot.sha(pilot.OUT/'scores.json')}
    path = pilot.OUT/'independent_audit.json'; data = (json.dumps(result,indent=2)+'\n').encode()
    if path.exists(): assert path.read_bytes()==data
    else: path.write_bytes(data)
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()
