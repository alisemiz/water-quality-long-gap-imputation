"""Isolation/receipt checks with small independent synthetic station fixtures."""
import array
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/modeling'))
from multistation_dataset import CHANNEL_CODES, MaskedExample, ModelInputs
from station_holdout_development_v1 import (
    CompletedPredictionTargets, DevelopmentView, FoldScaler, FoldSpec,
    PREDICTION_CONTRACT, atomic_json, balanced_fit_schedule, fit_scaler_candidates,
    schedule_manifest, sha256,
)


class FakeTrain:
    role = 'train'

    def __init__(self):
        self.stations, self.examples, self.target_reads = {}, [], []
        for number in range(5):
            sid = f's{number}'
            values = tuple(array.array('d', [number + c, number + c + 2, number + c + 4]) for c in range(5))
            self.stations[sid] = SimpleNamespace(source_csv_sha256='csv-' + sid,
                targets_by_channel=values, eligible_by_channel=tuple(bytearray([1, 1, 1]) for _ in range(5)))
            for family in ('short', 'medium', 'long'):
                self.examples.append((sid, {'station_id': sid, 'example_id': sid + '-' + family,
                    'window_family': family, 'pattern_id': 'single_00010', 'masked_steps_per_channel': 1,
                    'window_steps': 3, 'mask_start_utc': '2020-01-01T00:15:00Z', 'parameter_codes': ['00010']}))
        self.mask_manifest = {'station_outputs': [{'station_id': s, 'sha256': 'mask-' + s} for s in self.stations]}

    def model_inputs_at(self, index):
        visible = bytearray([1] * 15)
        visible[5] = 0
        artificial = bytearray(15)
        artificial[5] = 1
        values = array.array('d', [2.0] * 15)
        values[5] = 0
        return ModelInputs((3, 5), CHANNEL_CODES, values, visible, artificial, bytearray(15), bytearray(15))

    def loss_targets_at(self, index):
        self.target_reads.append(index)
        targets, mask = array.array('d', [0] * 15), bytearray(15)
        targets[5], mask[5] = 3.0, 1
        return targets, mask

    def __getitem__(self, index):
        targets, mask = self.loss_targets_at(index)
        return MaskedExample(self.examples[index][1], self.model_inputs_at(index), targets, mask)


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.base = FakeTrain()
        self.spec = FoldSpec('holdout_s0', ('s1', 's2', 's3', 's4'), 's0', 'primary_core', 'plan', 'split', 'mask')
        self.fit = DevelopmentView(self.base, self.spec, 'fit')
        self.held = DevelopmentView(self.base, self.spec, 'heldout')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def scaler(self):
        path = self.folder / 'scaler.json'
        atomic_json(path, fit_scaler_candidates(self.fit))
        return FoldScaler.from_report(path, self.fit, 'robust_iqr_global_pooled', expected_sha256=sha256(path))

    def test_heldout_poison_cannot_change_fit_scaler(self):
        first = fit_scaler_candidates(self.fit)
        self.base.stations['s0'].targets_by_channel[0][0] = 1e90
        self.assertEqual(first, fit_scaler_candidates(self.fit))
        self.assertEqual(self.base.target_reads, [])
        self.assertEqual(sum(first['eligible_counts_by_station_channel']['s1'].values()), 15)
        with self.assertRaises(PermissionError): fit_scaler_candidates(self.held)
        with self.assertRaises(PermissionError): self.held[0]
        with self.assertRaises(PermissionError): self.held.loss_targets_at(0)

    def test_schedule_is_reproducible_balanced_and_disjoint(self):
        args = dict(batch_size=2, num_batches=30, seed=4)
        first = balanced_fit_schedule(self.fit, **args)
        self.assertEqual(first, balanced_fit_schedule(self.fit, **args))
        manifest = schedule_manifest(self.fit, first, batch_size=2, seed=4)
        for family in ('short', 'medium', 'long'):
            self.assertEqual(sum(b.window_family == family for b in first), 10)
        self.assertEqual({e['station_id'] for b in manifest['batches'] for e in b['examples']}, set(self.spec.fit_station_ids))
        with self.assertRaises(PermissionError): balanced_fit_schedule(self.held, **args)
        with self.assertRaises(IndexError): self.fit.model_inputs_at(-1)

    def test_scaler_binds_exact_fold_and_training_target_role(self):
        scaler = self.scaler()
        self.assertEqual(scaler.transform_loss_targets(self.fit[0]).loss_mask, bytes(self.fit[0].loss_mask))
        with self.assertRaises(PermissionError): scaler.transform_loss_targets(self.base[0])
        other = DevelopmentView(self.base, FoldSpec('holdout_s1', ('s0', 's2', 's3', 's4'), 's1', 'primary_core', 'plan', 'split', 'mask'), 'fit')
        with self.assertRaises(ValueError): FoldScaler.from_report(self.folder / 'scaler.json', other, 'robust_iqr_global_pooled', expected_sha256=sha256(self.folder / 'scaler.json'))
        with self.assertRaises(PermissionError): scaler.transform_loss_targets(other[0])
        visible = self.fit.model_inputs_at(0)
        scaled = scaler.transform_visible_inputs(visible)
        inverse = scaler.inverse_predictions(scaled.values_scaled, CHANNEL_CODES, include_mask=visible.input_mask)
        self.assertEqual(inverse[5], 0)
        for i, flag in enumerate(visible.input_mask):
            if flag: self.assertAlmostEqual(inverse[i], visible.values_raw[i])

    def receipt(self, *, incomplete=False):
        prediction = self.folder / 'predictions.csv'
        with prediction.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['station_id', 'example_id', 'timestamp_utc', 'parameter_code', 'prediction'])
            if not incomplete: writer.writerow(['s0', 's0-short', '2020-01-01T00:15:00Z', '00010', 2])
        path = self.folder / 'receipt.json'
        atomic_json(path, {'contract_id': PREDICTION_CONTRACT, 'status': 'completed_target_free_predictions',
            'view_identity_sha256': self.held.identity_sha256, 'example_ids': ['s0-short'],
            'prediction_csv': prediction.name, 'prediction_csv_sha256': sha256(prediction),
            'prediction_columns': ['prediction'], 'prediction_row_count': 1})
        return path

    def test_receipt_only_unlocks_complete_selected_prediction_keys(self):
        with self.assertRaises(PermissionError): CompletedPredictionTargets(self.held, {0}, 'fake')
        path = self.receipt(incomplete=True)
        with self.assertRaises(ValueError): self.held.targets_after_predictions(path, expected_manifest_sha256=sha256(path))
        self.assertEqual(self.base.target_reads, [])
        path = self.receipt()
        access = self.held.targets_after_predictions(path, expected_manifest_sha256=sha256(path))
        self.assertEqual(self.base.target_reads, [])
        access.loss_targets_at(0)
        self.assertEqual(self.base.target_reads, [0])
        with self.assertRaises(PermissionError): access.loss_targets_at(1)
        (self.folder / 'predictions.csv').write_text('tampered', encoding='utf-8')
        with self.assertRaises(ValueError): self.held.targets_after_predictions(path, expected_manifest_sha256=sha256(path))

    def test_receipt_rejects_another_fold_or_path_escape(self):
        path = self.receipt()
        data = json.loads(path.read_text(encoding='utf-8'))
        for key, value in [('view_identity_sha256', 'another'), ('example_ids', ['s1-short']), ('prediction_csv', '../escape.csv')]:
            bad = {**data, key: value}
            atomic_json(path, bad)
            with self.assertRaises(ValueError): self.held.targets_after_predictions(path, expected_manifest_sha256=sha256(path))
        self.assertEqual(self.base.target_reads, [])


if __name__ == '__main__': unittest.main()
