"""Independent arithmetic and provenance checks for the V11 shrinkage pilot."""
import hashlib
import json
from pathlib import Path

import numpy as np
import oxygen_shrinkage_hybrid_v11 as pilot


def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def independent_metrics(g, rule, floor):
    a, x, y = (np.asarray(g[k], dtype=np.float64) for k in ('anchor', 'experts', 'target'))
    weighted = sum(float(w)*x[i] for i, w in enumerate(rule['weights']))
    p = np.maximum((1-rule['alpha'])*a + rule['alpha']*weighted, floor)
    return {'nmae': float(np.mean(np.abs(p-y))), 'peak_error': float(abs(np.max(p)-np.max(y))),
            'dip_error': float(abs(np.min(p)-np.min(y))), 'variance_error': float(abs(np.var(p)-np.var(y)))}


def main():
    cfg = read(pilot.CFG); m = pilot.verify(); cal = read(pilot.OUT/'calibration.json')
    assert cal['manifest_sha256'] == sha(pilot.OUT/'manifest.json') and cal['v10d_used_for_fit'] is False
    groups, floor = pilot.old_groups(cfg); rules = m['rules']; table = cal['station_metrics']
    for r in rules:
        assert min(r['weights']) > 0 and np.isclose(sum(r['weights']), 1)
        for s in m['stations']:
            vals = [independent_metrics(g, r, floor) for g in groups if g['station'] == s and g['pattern'] == 'target_only']
            for field in vals[0]:
                assert np.isclose(np.mean([v[field] for v in vals]), table[s][r['id']][field], atol=1e-12, rtol=1e-12)
    def selected(stations):
        def mean(rule, field): return np.mean([table[s][rule['id']][field] for s in stations])
        baseline = rules[0]
        feasible = [r for r in rules if all(mean(r, k) <= mean(baseline, k) + tol for k, tol in (
            ('peak_error', cfg['peak_dip_tolerance']), ('dip_error', cfg['peak_dip_tolerance']),
            ('variance_error', cfg['variance_tolerance'])))]
        return min(feasible, key=lambda r: (mean(r, 'nmae'), r['alpha'],
                   float(np.sum((np.array(r['weights'])-.25)**2)), r['id']))
    assert selected(m['stations']) == cal['final_rule']
    folds = {}
    for fold in cal['folds']:
        assert fold['heldout'] not in fold['training_stations']
        assert set(fold['training_stations']) == set(m['stations']) - {fold['heldout']}
        assert selected(fold['training_stations']) == fold['rule']
        folds[fold['heldout']] = fold['rule']
    scores = read(pilot.OUT/'scores.json'); assert scores['calibration_sha256'] == sha(pilot.OUT/'calibration.json')
    lookup = {(g['station'],g['window'],g['fraction'],g['pattern']):g for g in groups}
    for row in scores['rows']:
        g = lookup[tuple(row[k] for k in ('station','window','fraction','pattern'))]
        rule = (rules[0] if row['method']=='interpolation' else
                {'alpha':1.,'weights':[.25]*4} if row['method']=='equal_four' else folds[row['station']])
        for k, v in independent_metrics(g, rule, floor).items():
            assert np.isclose(v, row[k], atol=1e-12, rtol=1e-12), (row, k)
    retro = read(pilot.OUT/'v10d_retrospective.json')
    assert retro['calibration_sha256'] == sha(pilot.OUT/'calibration.json')
    source = pilot.ROOT/'data/interim/modeling/reports/independent_oxygen_validation_v10d'
    assert retro['source_forecasts_sha256'] == sha(source/'forecast_hashes.json')
    hashes = read(source/'forecast_hashes.json')['files']
    for row in retro['rows']:
        name = f'forecasts/{row["window"]}_{row["fraction"]:.1f}_{row["pattern"]}.npz'
        assert sha(source/name) == hashes[name]
        with np.load(source/name, allow_pickle=False) as f: g = {k:f[k] for k in f.files}
        rule = (rules[0] if row['method']=='interpolation' else
                {'alpha':1.,'weights':[.25]*4} if row['method']=='equal_four' else cal['final_rule'])
        for k, v in independent_metrics(g, rule, floor).items():
            assert np.isclose(v, row[k], atol=1e-12, rtol=1e-12), (row, k)
    bundle = pilot.v7.v5.v4.v3.BUNDLE
    for name, expected in read(bundle/'bundle_manifest.json')['file_sha256'].items():
        assert sha(bundle/name) == expected
    final = pilot.ROOT/'data/interim/modeling/reports/four_arch_final_evaluation_v1'
    delivered = read(pilot.ROOT/'data/interim/modeling/reports/project_delivery_export_v1/report.json')
    assert sha(final/'report.json') == delivered['final_evaluation_report_sha256']
    assert sha(final/'results.zip') == read(final/'archive_validation.json')['source_zip_sha256']
    result = {'status':'passed', 'candidate_rules':len(rules), 'development_stations':len(m['stations']),
              'nested_rows_replayed':len(scores['rows']), 'retrospective_rows_replayed':len(retro['rows']),
              'fold_exclusion_verified':True, 'bundle_and_historical_final_verified':True,
              'calibration_sha256':sha(pilot.OUT/'calibration.json')}
    p = pilot.OUT/'independent_audit.json'; data = (json.dumps(result,indent=2)+'\n').encode()
    if p.exists(): assert p.read_bytes() == data
    else: p.write_bytes(data)
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()
