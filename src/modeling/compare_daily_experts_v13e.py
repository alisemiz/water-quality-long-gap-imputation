"""Matched post-score comparisons against each individual frozen expert."""
import diagnostics_four_goals_v13c as diag

ev = diag.ev
OUT = ev.ROOT / 'data/interim/modeling/reports/daily_convergence_v13e'


def run():
    daily = ev.read(OUT / 'scores.json')['rows']
    fixed = ev.read(ev.OUT / 'scores.json')['rows']
    results = []
    for ch in ev.CODES:
        for scenario in ('single', 'all_hidden'):
            for fraction in (None, .4, .5, .6):
                ds = [r for r in daily if r['channel'] == ch and r['scenario'] == scenario
                      and (fraction is None or r['fraction'] == fraction)]
                label = f'single_{ev.CODES.index(ch)}' if scenario == 'single' else scenario
                fs = [r for r in fixed if r['channel'] == ch and r['scenario'] == label
                      and (fraction is None or r['fraction'] == fraction)]
                for method in ('daily_point_huber', 'daily_tail_huber'):
                    target = diag.station_average([r for r in ds if r['method'] == method], 'nmae')
                    for baseline in (*ev.KINDS, 'v1_long_weights'):
                        ref = diag.station_average([r for r in fs if r['method'] == baseline], 'nmae')
                        assert target.keys() == ref.keys()
                        delta = {s: ref[s] - target[s] for s in sorted(ref)}
                        results.append({'channel': ch, 'scenario': scenario, 'fraction': fraction,
                            'method': method, 'baseline': baseline,
                            'relative_gain': sum(delta.values()) / sum(ref.values()), **diag.paired(delta)})
    ev.save(OUT / 'expert_comparisons.json', {'daily_scores_sha256': ev.sha(OUT / 'scores.json'),
        'fixed_scores_sha256': ev.sha(ev.OUT / 'scores.json'), 'contrasts': results,
        'scope': 'Post-score station-paired comparisons. Intervals are descriptive.'})
    print('Expert comparisons', len(results))


if __name__ == '__main__':
    run()
