"""Post-score common-support correlation comparison including the daily reference."""
from collections import defaultdict

import diagnostics_four_goals_v13c as diag

ev = diag.ev


def run():
    source = ev.read(ev.OUT / 'relations_and_ablation.json')['relations']
    methods = ('interpolation', 'daily_median', 'equal_four', 'v1_long_weights')
    matched = {}
    for row in source:
        if row['method'] in methods:
            key = tuple(row[k] for k in ('station', 'window', 'fraction', 'pair', 'lag'))
            matched.setdefault(key, {})[row['method']] = row['correlation_error']
    common = [(k, v) for k, v in matched.items() if len(v) == len(methods)]
    results = []
    for lag in (None, 0):
        cases = [(k, v) for k, v in common if lag is None or k[-1] == lag]
        for method in methods:
            by_station = defaultdict(list)
            for key, values in cases: by_station[key[0]].append(values[method])
            averages = {s: float(sum(v) / len(v)) for s, v in sorted(by_station.items())}
            results.append({'lag': lag, 'method': method, 'common_checks': len(cases),
                'station_mean_error': sum(averages.values()) / len(averages), 'station_errors': averages})
    ev.save(diag.OUT / 'common_joint_baselines.json', {
        'source_sha256': ev.sha(ev.OUT / 'relations_and_ablation.json'), 'results': results,
        'scope': 'Post-score diagnostic. All methods use the same defined correlations.'})
    print('Common joint baseline checks', len(common))


if __name__ == '__main__':
    run()
