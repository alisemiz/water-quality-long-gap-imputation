"""Read-only replay of V13 weather pilot and basic physical sanity checks."""
from pathlib import Path

import numpy as np

import evaluate_weather_physics_v13 as wp


def run():
    out = wp.OUT
    plan = wp.read(out / 'weather_analysis_plan.json')
    assert plan['bindings'] == wp.bindings()
    scores = wp.read(out / 'weather_physics_scores.json')
    assert scores['plan_sha256'] == wp.sha(out / 'weather_analysis_plan.json')
    inventory = wp.read(out / 'weather_inventory.json')['records']
    for item in inventory:
        if item['status'] != 'available':
            continue
        path = wp.RAW / (item['window'] + '.json')
        assert wp.sha(path) == item['sha256']
        assert wp.sha(path.with_suffix('.receipt.json')) == item['receipt_sha256']
        obj = wp.read(path)
        units = obj['hourly_units']
        assert units['surface_pressure'] == 'hPa'
        assert units['temperature_2m'] == '°C' and units['precipitation'] == 'mm'
        assert obj['utc_offset_seconds'] == 0
        times = obj['hourly']['time']
        assert len(times) == len(set(times))
        assert all(len(obj['hourly'][key]) == len(times) for key in
                   ('surface_pressure', 'temperature_2m', 'precipitation'))
    temp = np.array([0., 10., 20., 30., 40.])
    sat = wp.saturation(temp, 1013.25, 0)
    assert np.all(np.diff(sat) < 0)
    assert abs(sat[2] - 9.09) < 0.02
    assert np.all(wp.saturation(temp, 900., 0) < sat)
    assert np.all(wp.saturation(temp, 1013.25, 500.) < sat)
    assert np.isnan(wp.saturation(-1., 1013.25, 0))
    assert np.isnan(wp.saturation(20., 200., 0))
    for fold in scores['folds']:
        assert fold['heldout'] not in fold['training_stations']
        assert set(fold['training_stations']) == set(scores['stations']) - {fold['heldout']}
    for summary in scores['summary']:
        rows = [r for r in scores['rows'] if r['method'] == summary['method']]
        for key in ('nmae', 'peak_error', 'dip_error', 'variance_error', 'saturation_ratio_error'):
            by_station = [[r[key] for r in rows if r['station'] == s] for s in scores['stations']]
            assert np.isclose(np.mean([np.mean(v) for v in by_station if v]), summary[key])
    result = {'status': 'passed', 'weather_windows': sum(r['status'] == 'available' for r in inventory),
              'heldout_stations': len(scores['folds']), 'saturation_20C_mgL': float(sat[2]),
              'checks': ['raw hashes and units', 'physical range and monotonicity',
                         'held-out station separation', 'station-balanced score aggregation'],
              'scores_sha256': wp.sha(out / 'weather_physics_scores.json')}
    wp.save(out / 'weather_audit.json', result)
    print(result)


if __name__ == '__main__':
    run()
