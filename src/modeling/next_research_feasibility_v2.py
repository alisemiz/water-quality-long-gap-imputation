"""Read-only V1 audit and TRAIN-only support inventory for research V2.

No model training, inference, final loader, or target distribution inspection.
CSV numerical columns are not parsed here; only TRAIN timestamps/eligibility.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
if not importlib.util.find_spec('numpy'):
    sys.path.insert(0, str(ROOT / 'data/interim/modeling/local_numeric_runtime_v1'))
import numpy as np

CODES = ['00010', '00095', '00300', '00400', '63680']
OUT = ROOT / 'data/interim/modeling/reports/next_research_feasibility_v2'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def put(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError(f'Refusing to overwrite different artifact: {path}')
    path.write_bytes(raw)


def table(path, rows):
    if not rows:
        return
    import io
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = buf.getvalue().encode('utf-8')
    if p.exists() and p.read_bytes() != raw:
        raise FileExistsError(str(p))
    p.write_bytes(raw)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def v1_audit(source_zip):
    from src.modeling.audit_project_delivery_archive_v1 import validate
    validation = validate(ROOT, source_zip)[0]
    if not isinstance(validation, dict) or 'status' not in validation:
        raise RuntimeError('Unexpected delivery auditor return contract')
    expected = {}
    proto = read(ROOT / 'configs/modeling/four_arch_final_evaluation_protocol_v1.json')
    expected.update(proto['payload_dependency_sha256'])
    split = read(ROOT / 'data/processed/multistation_v1/manifest.json')
    masks = read(ROOT / 'data/processed/masks_multistation_v1/manifest.json')
    for s in split['stations']:
        expected[s['output_csv'].replace('\\', '/')] = s['output_sha256']
    for s in masks['station_outputs']:
        expected[s['path'].replace('\\', '/')] = s['sha256']
    for name in ['four_arch_full_training_v1', 'four_arch_final_evaluation_v1', 'project_delivery_export_v1']:
        folder = ROOT / 'data/interim/modeling/reports' / name
        report = read(folder / 'report.json')
        for a in report.get('output_artifacts', []):
            p = folder / a['path']
            if p.exists():
                expected[rel(p)] = a['sha256']
    manifest = read(ROOT / 'dist/CEVRE_PRO_DELIVERY/bundle_manifest.json')
    expected.update({'dist/CEVRE_PRO_DELIVERY/' + p: h for p, h in manifest['file_sha256'].items()})
    for p in (ROOT / 'dist').glob('*release.json'):
        d = read(p)
        if 'package' in d and 'package_sha256' in d:
            expected[d['package']] = d['package_sha256']
    # Protect the entire original modeling source/config/report tree by byte digest.
    for base in ['src/modeling', 'configs/modeling', 'data/interim/modeling/reports']:
        for p in (ROOT / base).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and 'next_research' not in str(p):
                expected.setdefault(rel(p), sha(p))
    checks = []
    for p, h in sorted(expected.items()):
        actual = sha(ROOT / p)
        if actual != h:
            raise ValueError('Frozen artifact hash mismatch: ' + p)
        checks.append({'path': p, 'sha256': h})
    validation.update({'audit_mode': 'read_only_no_install', 'frozen_file_count': len(checks),
                       'source_zip': str(source_zip), 'historical_scored_arrays_recomputed': False})
    put(OUT / 'v1_delivery_reverification.json', validation)
    put(OUT / 'v1_preservation_before.json', {'files': checks})
    print('V1 audit passed:', len(checks), 'files', flush=True)
    return split


def packing(starts, width=2880, embargo=0):
    chosen, end = [], -1
    for start in starts:
        if int(start) >= end:
            chosen.append(int(start))
            end = int(start) + width + embargo
    return chosen


def components(starts, width=2880):
    count, end = 0, -1
    for start in starts:
        if start >= end:
            count += 1
        end = max(end, int(start) + width)
    return count


def dt(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00'))


def season(t):
    return ['DJF', 'MAM', 'JJA', 'SON'][(t.month % 12) // 3]


def support(split):
    patterns = read(ROOT / 'configs/data_engineering/mask_scenarios_multistation_v1.json')['mask_patterns']
    rows, selected, gaps, sources, station_rows = [], [], [], {}, []
    for station in split['stations']:
        if station['role'] != 'train':
            continue
        sid = station['station_id']
        p = ROOT / station['output_csv']
        n = station['row_count']
        elig = np.zeros((n, 5), dtype=bool)
        observed = np.zeros((n, 5), dtype=bool)
        first = None
        count = 0
        with p.open(encoding='utf-8-sig', newline='') as f:
            for i, row in enumerate(csv.DictReader(f)):
                t = dt(row['timestamp_utc'])
                first = first or t
                if row['split'] != 'train' or t != first + timedelta(minutes=15*i):
                    raise ValueError('TRAIN grid/role differs')
                for c, code in enumerate(CODES):
                    elig[i, c] = row[code + '_target_mask'] == '1'
                    observed[i, c] = row[code + '_observed'] == '1'
                count += 1
        assert count == n
        assert elig.sum(axis=0).tolist() == [station['target_eligible_counts_by_parameter'][c] for c in CODES]
        sources[rel(p)] = sha(p)
        starts = np.arange(0, n - 2880 + 1, 96)
        for c, code in enumerate(CODES):
            station_rows.append({'station_id': sid, 'class': station['station_class'], 'channel': code,
                                 'rows': n, 'eligible': int(elig[:, c].sum()),
                                 'natural_missing': int((~observed[:, c]).sum()),
                                 'quality_excluded': int((observed[:, c] & ~elig[:, c]).sum())})
        for pattern in patterns:
            ci = [CODES.index(c) for c in pattern['parameter_codes']]
            good = np.all(elig[:, ci], axis=1)
            prefix = np.r_[0, np.cumsum(~good)]
            full = prefix[starts+2880] == prefix[starts]
            for days in range(12, 19):
                length = days * 96
                left = (2880 - length) // 2
                a, b = starts + left, starts + left + length
                ok = (prefix[b] == prefix[a])
                # Explicit common interpolation support; not V1's selection rule.
                left_good = (prefix[a] - prefix[starts]) < left
                right_good = (prefix[starts+2880] - prefix[b]) < (2880-left-length)
                supported = ok & left_good & right_good
                candidates = starts[supported]
                packed = packing(candidates)
                purged = packing(candidates, embargo=7*96)
                rec = {'station_id': sid, 'class': station['station_class'], 'pattern': pattern['id'],
                       'block_days': days, 'masked_channel_fraction': days/30,
                       'panel_synthetic_fraction': days/30*len(ci)/5,
                       'daily_grid_candidates': len(starts), 'eligible_block_windows': int(ok.sum()),
                       'boundary_supported_windows': len(candidates), 'rejected_target_ineligible': int((~ok).sum()),
                       'rejected_missing_boundary': int((ok & ~supported).sum()),
                       'overlap_connected_components': components(candidates),
                       'max_nonoverlap_30d_windows': len(packed), 'nonoverlap_plus_7d_embargo': len(purged),
                       'fully_eligible_30d_windows': int(full.sum())}
                for seas in ['DJF', 'MAM', 'JJA', 'SON']:
                    rec['packed_'+seas] = sum(season(first+timedelta(minutes=15*s+15*1440)) == seas for s in purged)
                rows.append(rec)
        # The small balanced mask-control pilot requires full five-channel windows.
        full_prefix = np.r_[0, np.cumsum(~elig.all(axis=1))]
        candidates = starts[full_prefix[starts+2880] == full_prefix[starts]]
        ranked = sorted(map(int, candidates), key=lambda x: hashlib.sha256(f'20261217|{sid}|{x}'.encode()).hexdigest())
        chosen = []
        for s in ranked:
            if all(abs(s-other) >= 37*96 for other in chosen):
                chosen.append(s)
            if len(chosen) == 2:
                break
        for k, s in enumerate(chosen):
            selected.append({'window_id': f'{sid}_w{k}', 'station_id': sid, 'class': station['station_class'],
                             'role': 'train_diagnostic_heldout_within_loso', 'source_csv': rel(p),
                             'source_sha256': sources[rel(p)], 'start_row': s, 'steps': 2880,
                             'start_utc': (first+timedelta(minutes=15*s)).isoformat(),
                             'end_exclusive_utc': (first+timedelta(minutes=15*(s+2880))).isoformat(),
                             'all_five_eligible': True, 'selection_uses_values': False})
        for kind in ['natural', 'joint']:
            ep = ROOT / f'data/interim/stations/{sid}/analysis/{kind}_gap_eda_multistation_train_v1_events.csv'
            sources[rel(ep)] = sha(ep)
            with ep.open(encoding='utf-8-sig') as f:
                events = list(csv.DictReader(f))
            groups = defaultdict(list)
            for e in events:
                groups[(e.get('parameter_code', e.get('pattern_id')), e.get('gap_type', 'joint_target_unavailable'))].append(e)
            for (channel, typ), ev in groups.items():
                gaps.append({'station_id': sid, 'channel_or_pattern': channel, 'gap_type': typ,
                             'events': len(ev), 'events_12_to_18_days_uncensored': sum(288 <= float(e['duration_hours']) <= 432 for e in ev if e['duration_hours'] and e.get('left_censored', 'False') == 'False' and e.get('right_censored', 'False') == 'False'),
                             'censored_events': sum(not e['duration_hours'] or e.get('left_censored') == 'True' or e.get('right_censored') == 'True' for e in ev),
                             'maximum_observed_duration_days_lower_bound_if_censored': max((dt(e['end_exclusive_utc'])-dt(e['start_utc'])).total_seconds()/86400 for e in ev),
                             'failure_cause_verified': False, 'independent_environmental_events': False,
                             'source': rel(ep)})
        print('TRAIN support:', sid, 'pilot windows',len(chosen), flush=True)
    table(OUT/'long_block_support.csv', rows)
    table(OUT/'train_channel_support.csv', station_rows)
    table(OUT/'natural_gap_support.csv', gaps)
    put(OUT/'pilot_frame.json', {'selection': 'SHA256 metadata rank; full eligible 30d; 37d separation; two per TRAIN station',
                                'selection_bias': 'complete-window pilot tests machinery; not representative natural gaps or events',
                                'windows': selected})
    put(OUT/'data_manifest.json', {'input_sha256': sources, 'train_only': True,
                                 'test_numeric_columns_parsed': False, 'support_counts_are_not_independence_proof': True})
    return rows, selected


def prior_usage():
    rows = []
    for p in sorted((ROOT/'data/interim/modeling/station_holdout_pilot_v1').glob('*/evaluation_selection.json')):
        d = read(p)
        rows.append({'source': rel(p), 'sha256': sha(p), 'role': 'reused_TRAIN_LOSO_development',
                     'masks': d['example_count'], 'strata': d['stratum_count']})
    p = ROOT/'data/interim/modeling/reports/four_arch_final_evaluation_v1/metadata_frame.json'
    d = read(p)
    rows.append({'source': rel(p), 'sha256': sha(p), 'role': 'historical_California_final',
                 'masks': d['selected_mask_count'], 'strata': len(d['strata'])})
    put(OUT/'historical_usage.json', {'cohorts': rows, 'old_scores_used_for_new_selection': False,
                                    'old_train_masks': sum(r['masks'] for r in rows[:-1]),
                                    'new_final_stations_verified': 0})


def preservation():
    records = read(OUT/'v1_preservation_before.json')['files']
    changed = [x['path'] for x in records if sha(ROOT/x['path']) != x['sha256']]
    put(OUT/'v1_preservation_after.json', {'checked_files': len(records), 'changed_files': changed,
                                         'passed': not changed})
    assert not changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-zip', type=Path)
    parser.add_argument('--check-preservation', action='store_true')
    args = parser.parse_args()
    if args.check_preservation:
        preservation()
        return
    if not args.source_zip:
        parser.error('--source-zip required')
    split = v1_audit(args.source_zip)
    rows, selected = support(split)
    prior_usage()
    put(OUT/'support_summary.json', {'status': 'completed_train_only_support_audit',
                                    'environment': {'python': platform.python_version(), 'numpy': np.__version__},
                                    'support_rows': len(rows), 'pilot_windows': len(selected),
                                    'pilot_gate': len(selected) == 10, 'window_days': 30, 'grid_minutes': 15,
                                    'candidate_stride_days': 1, 'durations_audited_days': list(range(12,19)),
                                    'training_or_final_or_export_restarted': False,
                                    'new_final_numeric_access': False})
    preservation()


if __name__ == '__main__':
    main()
