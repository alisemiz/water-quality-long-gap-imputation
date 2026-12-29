"""Station-disjoint development views, fit-only scaling and target receipts.

The global frozen role stays TRAIN. These views deliberately use new role
names so the old all-five-station training runners cannot silently accept them.
No validation/final-test dataset is constructed, and frozen files are not edited.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from multistation_dataset import CHANNEL_CODES, MaskedExample, parse_utc, resolve_project_path
from multistation_scaling import ChannelScaler, MultistationScaler


PLAN_REL = 'configs/modeling/train_station_holdout_development_plan_v1.json'
FAMILIES = ('short', 'medium', 'long')
PREDICTION_CONTRACT = 'station_holdout_target_free_predictions_v1'
_RECEIPT_TOKEN = object()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def read_json(path):
    result = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(result, dict):
        raise ValueError('Expected a JSON object')
    return result


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


@dataclass(frozen=True)
class FoldSpec:
    fold_id: str
    fit_station_ids: tuple[str, ...]
    heldout_station_id: str
    reporting_group: str
    plan_sha256: str
    split_manifest_sha256: str
    mask_manifest_sha256: str

    @classmethod
    def from_plan(cls, root, base, fold_id, *, plan_path=None):
        root = Path(root).resolve()
        path = Path(plan_path) if plan_path else root / PLAN_REL
        plan = read_json(path)
        if base.role != 'train':
            raise PermissionError('Development folds may only wrap the frozen TRAIN role')
        if plan.get('plan_id') != 'train_station_holdout_development_plan_v1' or tuple(plan.get('channel_order', [])) != CHANNEL_CODES:
            raise ValueError('Unexpected development plan identity/channel order')
        if plan.get('california_access_permitted') or plan.get('florida_loaded'):
            raise ValueError('Development plan indicates forbidden global holdout access')
        for name, expected in plan['source_manifest_sha256'].items():
            if sha256(resolve_project_path(root, name)) != expected:
                raise ValueError('Development source manifest hash differs')
        stations = set(base.stations)
        if set(plan['source_train_station_ids']) != stations or len(stations) != 5:
            raise ValueError('Development station universe differs from frozen TRAIN')
        entries = [f for f in plan['folds'] if f['fold_id'] == fold_id]
        if len(entries) != 1:
            raise ValueError('Expected one exact development fold')
        entry = entries[0]
        fit = tuple(sorted(entry['fit_station_ids']))
        held = entry['heldout_station_id']
        if len(fit) != 4 or len(set(fit)) != 4 or held in fit or set(fit) | {held} != stations:
            raise ValueError('Fit/heldout station partition is not disjoint and exhaustive')
        if set(entry['scaler_fit_station_ids']) != set(fit) or set(entry['metric_normalizer_fit_station_ids']) != set(fit):
            raise ValueError('Scaler/normalizer allowlist differs from optimizer fit stations')
        if entry['source_station_role'] != 'train':
            raise ValueError('A global holdout cannot become a development station')
        return cls(fold_id, fit, held, entry['reporting_group'], sha256(path),
                   plan['source_manifest_sha256']['data/processed/multistation_v1/manifest.json'],
                   plan['source_manifest_sha256']['data/processed/masks_multistation_v1/manifest.json'])

    def identity(self):
        return {'fold_id': self.fold_id, 'fit_station_ids': list(self.fit_station_ids),
                'heldout_station_id': self.heldout_station_id, 'reporting_group': self.reporting_group,
                'plan_sha256': self.plan_sha256, 'split_manifest_sha256': self.split_manifest_sha256,
                'mask_manifest_sha256': self.mask_manifest_sha256}


class DevelopmentView:
    """An explicit fit or target-free heldout view over a checked global TRAIN.

    This guards supported APIs against accidental mixing. Like the original
    Python loader, it is not a security sandbox against code accessing internals.
    """
    __slots__ = ('_base', '_spec', '_kind', '_source_indices', '_station_ids')

    def __init__(self, base, spec, kind):
        if base.role != 'train' or kind not in ('fit', 'heldout'):
            raise PermissionError('Only development fit/heldout views of TRAIN are allowed')
        if len(spec.fit_station_ids) != 4 or len(set(spec.fit_station_ids)) != 4 or set(spec.fit_station_ids) | {spec.heldout_station_id} != set(base.stations) or spec.heldout_station_id in spec.fit_station_ids:
            raise ValueError('Fold station partition differs from source dataset')
        self._base, self._spec, self._kind = base, spec, kind
        self._station_ids = spec.fit_station_ids if kind == 'fit' else (spec.heldout_station_id,)
        self._source_indices = tuple(i for i, (sid, _) in enumerate(base.examples) if sid in self._station_ids)
        if not self._source_indices:
            raise ValueError('Empty development view')

    @property
    def role(self):
        return 'development_' + self._kind

    @property
    def fold(self):
        return self._spec

    @property
    def station_ids(self):
        return self._station_ids

    @property
    def source_indices(self):
        return self._source_indices

    def __len__(self):
        return len(self._source_indices)

    def _source_index(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError('Development index must lie inside its own view')
        source = self._source_indices[index]
        if self._base.examples[source][0] not in self._station_ids:
            raise ValueError('Development index crossed a station allowlist')
        return source

    def metadata_at(self, index):
        source = self._source_index(index)
        sid, record = self._base.examples[source]
        return {**copy.deepcopy(record), 'station_id': sid, 'source_dataset_index': source,
                'development_fold_id': self.fold.fold_id, 'development_role': self.role}

    def identity(self):
        return {**self.fold.identity(), 'role': self.role, 'global_source_role': 'train',
                'station_ids': list(self.station_ids), 'example_count': len(self),
                'source_csv_sha256_by_station': {sid: self._base.stations[sid].source_csv_sha256 for sid in self.station_ids},
                'mask_jsonl_sha256_by_station': {o['station_id']: o['sha256'] for o in self._base.mask_manifest['station_outputs'] if o['station_id'] in self.station_ids}}

    @property
    def identity_sha256(self):
        return digest_json(self.identity())

    def model_inputs_at(self, index):
        return self._base.model_inputs_at(self._source_index(index))

    def loss_targets_at(self, index):
        if self._kind != 'fit':
            raise PermissionError('Heldout targets require a verified completed prediction receipt')
        return self._base.loss_targets_at(self._source_index(index))

    def __getitem__(self, index):
        if self._kind != 'fit':
            raise PermissionError('Use target-free model_inputs_at for development heldout')
        example = self._base[self._source_index(index)]
        return MaskedExample(self.metadata_at(index), example.model_inputs, example.loss_targets_raw, example.loss_mask)

    def iter_fit_channel_values(self, code):
        if self._kind != 'fit':
            raise PermissionError('Heldout values cannot enter scaler fitting')
        channel = CHANNEL_CODES.index(code)
        for sid in self.station_ids:
            station = self._base.stations[sid]
            for value, eligible in zip(station.targets_by_channel[channel], station.eligible_by_channel[channel]):
                if eligible:
                    if not math.isfinite(value):
                        raise ValueError('Eligible source value is nonfinite')
                    yield float(value)

    def eligible_counts(self):
        if self._kind != 'fit':
            raise PermissionError('Scaler support comes only from fit stations')
        return {sid: {code: sum(self._base.stations[sid].eligible_by_channel[c]) for c, code in enumerate(CHANNEL_CODES)} for sid in self.station_ids}

    def targets_after_predictions(self, manifest_path, *, expected_manifest_sha256):
        if self._kind != 'heldout':
            raise PermissionError('Prediction receipts are only for development heldout')
        return CompletedPredictionTargets.verify(self, manifest_path, expected_manifest_sha256)


@dataclass(frozen=True)
class DevelopmentBatch:
    batch_index: int
    window_family: str
    example_indices: tuple[int, ...]


def balanced_fit_schedule(view, *, batch_size, num_batches, seed):
    if not isinstance(view, DevelopmentView) or view.role != 'development_fit':
        raise PermissionError('Optimizer sampling requires an explicit development FIT view')
    if batch_size <= 0 or num_batches <= 0:
        raise ValueError('Batch size/count must be positive')
    grouped = {}
    for index in range(len(view)):
        record = view.metadata_at(index)
        key = (record['window_family'], record['station_id'], record['pattern_id'], int(record['masked_steps_per_channel']))
        grouped.setdefault(key, []).append(index)
    if {key[0] for key in grouped} != set(FAMILIES):
        raise ValueError('Fit view lacks a V1 family')
    rng = random.Random(seed)
    families = []
    while len(families) < num_batches:
        cycle = list(FAMILIES)
        rng.shuffle(cycle)
        families.extend(cycle)
    output = []
    for number, family in enumerate(families[:num_batches]):
        indices = []
        for _ in range(batch_size):
            station = rng.choice(sorted({key[1] for key in grouped if key[0] == family}))
            pattern = rng.choice(sorted({key[2] for key in grouped if key[:2] == (family, station)}))
            duration = rng.choice(sorted({key[3] for key in grouped if key[:3] == (family, station, pattern)}))
            indices.append(rng.choice(grouped[(family, station, pattern, duration)]))
        output.append(DevelopmentBatch(number, family, tuple(indices)))
    return tuple(output)


def schedule_manifest(view, schedule, *, batch_size, seed):
    if view.role != 'development_fit':
        raise PermissionError('Cannot write an optimizer schedule for heldout')
    batches = []
    for position, batch in enumerate(schedule):
        if batch.batch_index != position or len(batch.example_indices) != batch_size:
            raise ValueError('Invalid development schedule batch')
        examples = []
        for index in batch.example_indices:
            record = view.metadata_at(index)
            if record['window_family'] != batch.window_family:
                raise ValueError('Development batch mixed window families')
            examples.append({'view_index': index, 'source_dataset_index': record['source_dataset_index'],
                             'example_id': record['example_id'], 'station_id': record['station_id']})
        batches.append({'batch_index': position, 'window_family': batch.window_family, 'examples': examples})
    return {'contract_id': 'station_holdout_fit_schedule_v1', 'view_identity_sha256': view.identity_sha256,
            'fold_id': view.fold.fold_id, 'role': view.role, 'batch_size': batch_size, 'seed': seed, 'batches': batches}


def fit_scaler_candidates(view, *, progress=None):
    if not isinstance(view, DevelopmentView) or view.role != 'development_fit':
        raise PermissionError('Scaler fitting requires a development FIT view')
    from fit_train_scaler_candidates import summarize, _candidate_parameters
    statistics = {}
    for code in CHANNEL_CODES:
        statistics[code] = summarize(list(view.iter_fit_channel_values(code)))
        if progress:
            progress(code)
    turbidity = list(view.iter_fit_channel_values('63680'))
    negatives = sum(value < 0 for value in turbidity)
    log_summary = summarize([math.log1p(v) for v in turbidity]) if negatives == 0 else None
    signed_summary = summarize([math.copysign(math.log1p(abs(v)), v) for v in turbidity])
    return {'contract_id': 'station_holdout_scaler_candidates_v1', 'status': 'fit_candidate_only_unselected',
            'fold_identity': view.fold.identity(), 'fit_view_identity': view.identity(),
            'fit_view_identity_sha256': view.identity_sha256, 'role_used_for_fit': view.role,
            'fit_station_ids': list(view.station_ids), 'heldout_station_id': view.fold.heldout_station_id,
            'fit_scope': 'unique eligible fit-station CSV cells, never repeated mask windows',
            'pooling_policy': 'pooled_by_eligible_cell_count', 'channel_order': list(CHANNEL_CODES),
            'eligible_counts_by_station_channel': view.eligible_counts(), 'pooled_fit_statistics': statistics,
            'metric_normalizer_iqr_by_channel': {code: statistics[code]['iqr'] for code in CHANNEL_CODES},
            'negative_eligible_fit_turbidity_count': negatives,
            'candidates': _candidate_parameters(statistics, log_summary, signed_summary),
            'selected_candidate': None, 'clipping': False, 'heldout_used_for_fit': False,
            'validation_used': False, 'final_test_used': False, 'model_training_performed': False}


class FoldScaler:
    """Reuse checked transform arithmetic, with fold-bound fit-target access."""
    def __init__(self, base_scaler, spec):
        self._scaler, self._spec = base_scaler, spec

    @classmethod
    def from_report(cls, path, fit_view, candidate_id, *, expected_sha256):
        if fit_view.role != 'development_fit':
            raise PermissionError('A fold scaler must bind to a FIT view')
        if sha256(path) != expected_sha256:
            raise ValueError('Fold scaler report byte hash differs')
        report = read_json(path)
        expected = {'contract_id': 'station_holdout_scaler_candidates_v1', 'status': 'fit_candidate_only_unselected',
                    'role_used_for_fit': 'development_fit', 'fit_view_identity_sha256': fit_view.identity_sha256,
                    'fit_view_identity': fit_view.identity(), 'fold_identity': fit_view.fold.identity(),
                    'fit_station_ids': list(fit_view.station_ids), 'heldout_station_id': fit_view.fold.heldout_station_id,
                    'selected_candidate': None, 'clipping': False, 'heldout_used_for_fit': False,
                    'validation_used': False, 'final_test_used': False, 'model_training_performed': False}
        if any(report.get(k) != v for k, v in expected.items()):
            raise ValueError('Scaler provenance differs from this exact fold')
        if report['channel_order'] != list(CHANNEL_CODES) or report['eligible_counts_by_station_channel'] != fit_view.eligible_counts():
            raise ValueError('Scaler channel/support scope differs')
        candidate = report['candidates'].get(candidate_id)
        if not candidate or candidate['status'] != 'available' or set(candidate['parameters']) != set(CHANNEL_CODES):
            raise ValueError('Requested fold scaler candidate unavailable')
        parameters = {}
        for code, raw in candidate['parameters'].items():
            if raw['transform'] not in ('identity', 'log1p', 'signed_log1p') or not math.isfinite(raw['center']) or not math.isfinite(raw['scale']) or raw['scale'] <= 0:
                raise ValueError('Invalid fold scaler parameter')
            parameters[code] = ChannelScaler(raw['transform'], raw['center'], raw['scale'])
        return cls(MultistationScaler(candidate_id, CHANNEL_CODES, parameters, expected_sha256), fit_view.fold)

    @property
    def candidate_id(self): return self._scaler.candidate_id
    @property
    def channel_order(self): return self._scaler.channel_order
    @property
    def parameters_by_channel(self): return self._scaler.parameters_by_channel
    @property
    def train_report_sha256(self): return self._scaler.train_report_sha256
    @property
    def fold_id(self): return self._spec.fold_id
    def transform_visible_inputs(self, inputs): return self._scaler.transform_visible_inputs(inputs)
    def inverse_predictions(self, *args, **kwargs): return self._scaler.inverse_predictions(*args, **kwargs)

    def transform_loss_targets(self, example):
        meta = example.metadata
        if meta.get('development_role') != 'development_fit' or meta.get('development_fold_id') != self.fold_id or meta.get('station_id') not in self._spec.fit_station_ids:
            raise PermissionError('Only targets of this fold FIT view may enter training loss')
        return self._scaler.transform_loss_targets(example)


class CompletedPredictionTargets:
    """Scoring access after persisted predictions cover the selected heldout keys."""
    def __init__(self, view, selected_indices, receipt_sha, *, _token=None):
        if _token is not _RECEIPT_TOKEN:
            raise PermissionError('Scoring access must come from verification of persisted predictions')
        self._view, self._indices, self.receipt_sha256 = view, selected_indices, receipt_sha

    @classmethod
    def verify(cls, view, manifest_path, expected_sha):
        if not isinstance(view, DevelopmentView) or view.role != 'development_heldout':
            raise PermissionError('A prediction receipt must bind to a heldout view')
        path = Path(manifest_path)
        if sha256(path) != expected_sha:
            raise ValueError('Prediction receipt byte hash differs')
        receipt = read_json(path)
        if receipt.get('contract_id') != PREDICTION_CONTRACT or receipt.get('status') != 'completed_target_free_predictions' or receipt.get('view_identity_sha256') != view.identity_sha256:
            raise ValueError('Prediction receipt belongs to another view or is incomplete')
        ids = receipt.get('example_ids')
        if not isinstance(ids, list) or not ids or ids != sorted(set(ids)):
            raise ValueError('Prediction example IDs must be unique and sorted')
        lookup = {view.metadata_at(i)['example_id']: i for i in range(len(view))}
        if not set(ids) <= set(lookup):
            raise ValueError('Prediction receipt includes an example outside heldout view')
        prediction = resolve_project_path(path.parent.resolve(), receipt['prediction_csv'])
        if sha256(prediction) != receipt['prediction_csv_sha256']:
            raise ValueError('Prediction CSV bytes differ')
        columns = receipt.get('prediction_columns')
        if columns not in (['prediction'], ['q05', 'q25', 'q50', 'q75', 'q95']):
            raise ValueError('Unsupported development prediction column contract')
        def expected_keys():
            for example_id in ids:
                record = view.metadata_at(lookup[example_id])
                start = parse_utc(record['mask_start_utc'])
                codes = [c for c in CHANNEL_CODES if c in record['parameter_codes']]
                for step in range(record['masked_steps_per_channel']):
                    stamp = (start + timedelta(minutes=15 * step)).isoformat(timespec='seconds').replace('+00:00', 'Z')
                    for code in codes:
                        yield (record['station_id'], example_id, stamp, code)
        keys = iter(expected_keys())
        count = 0
        with prediction.open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ['station_id', 'example_id', 'timestamp_utc', 'parameter_code', *columns]:
                raise ValueError('Prediction CSV schema differs')
            for row in reader:
                key = tuple(row[k] for k in ('station_id', 'example_id', 'timestamp_utc', 'parameter_code'))
                if next(keys, None) != key:
                    raise ValueError('Prediction CSV misses, duplicates or reorders target keys')
                values = [float(row[c]) for c in columns]
                if not all(math.isfinite(v) for v in values) or values != sorted(values):
                    raise ValueError('Prediction values nonfinite or quantiles nonmonotone')
                count += 1
        if next(keys, None) is not None or count != receipt.get('prediction_row_count'):
            raise ValueError('Prediction CSV is incomplete')
        return cls(view, frozenset(lookup[eid] for eid in ids), expected_sha, _token=_RECEIPT_TOKEN)

    def loss_targets_at(self, index):
        if index not in self._indices:
            raise PermissionError('Example was not in the completed prediction receipt')
        return self._view._base.loss_targets_at(self._view._source_index(index))
