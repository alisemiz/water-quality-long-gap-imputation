"""Four positive experts, separate direct selection/calibration labels."""
import math
from collections import defaultdict
from hybrid_quantile_pool_development_v1 import case_weights, weighted_quantile, adjust_intervals

COMPONENTS = ('anchor_tcn', 'anchor_v', 'anchor_bigru', 'anchor_patch_transformer')


def candidates():
    rows = [{'id': 'equal_four', 'weights': [.25] * 4}]
    for a in range(1, 8):
        for b in range(1, 9 - a):
            for c in range(1, 10 - a - b):
                d = 10 - a - b - c
                if d > 0: rows.append({'id': f'positive_{a}_{b}_{c}_{d}', 'weights': [a / 10, b / 10, c / 10, d / 10]})
    if len(rows) != 85: raise AssertionError('Four-member positive grid differs')
    return rows


def pool(np, q, weights):
    if q.ndim != 3 or q.shape[1:] != (4, 5) or len(weights) != 4 or min(weights) < 0 or not math.isclose(sum(weights), 1., abs_tol=1e-12):
        raise ValueError('Expected four-component marginal quantiles and convex weights')
    out = np.zeros((len(q), 5), dtype=np.float64)
    for i, weight in enumerate(weights):
        if weight: out += q[:, i, :] * weight
    if not np.isfinite(out).all() or np.any(np.diff(out, axis=1) < -1e-12): raise ValueError('Invalid pooled marginal quantiles')
    return out


def select_weights(np, records):
    if not records or any(r['partition_role'] != 'weight_selection' for r in records): raise PermissionError('Weight fitting accepts selection records only')
    cw = case_weights(records); grid = candidates(); costs = []
    for candidate in grid:
        costs.append(math.fsum(weight * float(np.mean(np.abs(pool(np, r['q'], candidate['weights'])[:, 2] - r['target']))) / r['iqr'] for r, weight in zip(records, cw)))
    best = min(costs); choices = [i for i, value in enumerate(costs) if value <= best + 1e-12]
    winner = min(choices, key=lambda i: (grid[i]['id'] != 'equal_four', grid[i]['id']))
    return {**grid[winner], 'selection_nmae': costs[winner], 'candidate_count': 85}


def calibrate(np, records, weights):
    if not records or any(r['partition_role'] != 'interval_calibration' for r in records): raise PermissionError('Delta fitting accepts calibration records only')
    a50, a90, ww = [], [], []
    for r, weight in zip(records, case_weights(records)):
        q = pool(np, r['q'], weights); y = r['target']
        a50.append(np.maximum(q[:, 1] - y, y - q[:, 3]) / r['iqr'])
        a90.append(np.maximum(q[:, 0] - y, y - q[:, 4]) / r['iqr'])
        ww.append(np.full(len(y), weight / len(y), dtype=np.float64))
    w = np.concatenate(ww)
    return {'delta50_iqr': weighted_quantile(np, np.concatenate(a50), w, .5),
        'delta90_iqr': weighted_quantile(np, np.concatenate(a90), w, .9)}


def fit(np, records):
    groups = defaultdict(list)
    for r in records: groups[r['outer_id'], r['parameter_code'], r['window_family']].append(r)
    specs = []
    for key, items in sorted(groups.items()):
        selection = [r for r in items if r['partition_role'] == 'weight_selection']
        calibration = [r for r in items if r['partition_role'] == 'interval_calibration']
        expected = set(items[0]['outer_fit_station_ids'])
        if expected != {r['station_id'] for r in selection} or expected != {r['station_id'] for r in calibration} or any(r['station_id'] == r['outer_heldout_station_id'] for r in items):
            raise PermissionError('Each direct fit role requires four inner stations excluding outer')
        if {(r['station_id'], r['example_id']) for r in selection} & {(r['station_id'], r['example_id']) for r in calibration}:
            raise PermissionError('Selection/calibration label overlap')
        selected = select_weights(np, selection)
        for pipeline, weights in (('equal_four', [.25] * 4), ('weighted_four', selected['weights'])):
            if min(weights) < .1: raise AssertionError('A required architecture disappeared')
            specs.append({'outer_id': key[0], 'parameter_code': key[1], 'window_family': key[2], 'pipeline': pipeline,
                'weights': dict(zip(COMPONENTS, weights)), 'candidate_id': 'equal_four' if pipeline == 'equal_four' else selected['id'],
                'selection_nmae': selected['selection_nmae'] if pipeline == 'weighted_four' else None,
                'selection_case_count': len(selection), 'calibration_case_count': len(calibration),
                'fit_station_ids': sorted(expected), **calibrate(np, calibration, weights)})
    if len(specs) != 150: raise ValueError('Expected75 groups for each of two four-member pipelines')
    return {'contract_id': 'four_arch_inner_fusion_fit_v1', 'component_order': list(COMPONENTS), 'groups': specs,
        'direct_selection_calibration_labels_disjoint': True, 'outer_targets_used_for_fit': False,
        'full_meta_pipeline_independence_or_conformal_guarantee': False, 'validation_used': False, 'final_test_used': False}
