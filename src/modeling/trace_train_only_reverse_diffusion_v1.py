"""Versioned, target-gated reverse-chain trace for ten frozen TRAIN masks.

Standalone upload: only existing V3 modules are required. The preregistered
protocol is embedded verbatim below; the repository JSON is its readable mirror.
The original sampler, model files, checkpoints and scaler remain unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch


PROTOCOL = json.loads(r'''{
  "protocol_id": "train_only_reverse_trace_v1",
  "status": "preregistered_preflight_only_gpu_trace_pending",
  "role": "train",
  "optimizer_steps": 0,
  "training_run_id": "conditional_diffusion_matched_train_screen_v1_20261123T162119Z",
  "training_run_manifest_sha256": "2e8b0aaa5e6367e6c884daaca0b86b81fbd70d68709e58709bd7ac49ee6bca36",
  "checkpoint_sha256": {
    "diffusion": "5a2d7f6f8c56b00cbbc10003d022a39f6ccf009ef16007d6f640c4fc66b2e00e",
    "control": "e545e0358fa2e3a1897e12b4a66084ab1c2fc9c66adfacec02bf2c31a7712f3c"
  },
  "frozen_file_sha256": {
    "configs/modeling/generative_diffusion_protocol_v1.json": "86c5c59cbfd6a2114ff4dd4540423f6f2689693c70caaa50d8903961909b44fb",
    "data/interim/modeling/multistation_train_scaler_candidates_v1.json": "ac91d3dcaee78f7d0d26c5a11660ec68732f1b94a7d12089904598a81d3bffad",
    "data/processed/multistation_v1/manifest.json": "8be2724200df08e93ced33997cf508bd98ecf8500d203d3143a2aa7e5c63277d",
    "data/processed/multistation_v1/split_validation.json": "a19e3cfb320f91867c51db42fd2999185989a922ca4fd2abd4e8c08155286848",
    "data/processed/masks_multistation_v1/manifest.json": "09d051fb8880c3d1ffd214e33fb7a55bfc52bab4dbf10492e49c45bf56513fe8",
    "configs/data_engineering/station_split_multistation_v1.json": "b03bf9d2516620a8b10ff26142229e44e60f507e22ab250b3790b99773ea16a2",
    "configs/data_engineering/mask_scenarios_multistation_v1.json": "d91bcb86668741bf6c6e635783665eada20f117dfbdd6688a5cdaf71b778bd57",
    "src/modeling/generate_conditional_diffusion_predictions.py": "5a0ff7c1355152964ffcc5ddb4892fca081e6a2b1c42fe75fd6d0ed4e1d9d1fe",
    "src/modeling/train_conditional_diffusion_screen.py": "91b753b07a32028727bd102302c8eedc67235f289c92ca273771beca71dc9319",
    "src/modeling/multistation_conditional_diffusion.py": "bd92efd0c8fa944664336f4c2a4908e6ae3d04ec3095f6affb875e68de556962",
    "src/modeling/multistation_control_tcn.py": "5bd5b0a6fc1061aaa3f9ad495f6b3428402e23542cc3e58b8ca8ae5c959d9288",
    "src/modeling/multistation_torch_data.py": "d6e04d2bfa08150a8f92f1ffb9c939a9b5f69e42a9ce1cc6aafa2114853686e0",
    "src/modeling/multistation_scaling.py": "9ed0e1fe74a36a543e44f1752f845a8cddd07106b07f875a3f6ce74458c78ea9",
    "src/modeling/multistation_dataset.py": "228aa511f9193a17a2bb91cefd2b4b81b6be953eb5281592d19e78f121343a8f"
  },
  "train_file_sha256": {
    "data/processed/multistation_v1/train/USGS-01632900.csv": "ed67fcb0b9429956aa2a7aa2dcec262a9ba552e85ac724f1de3acac5d410835a",
    "data/processed/masks_multistation_v1/train/USGS-01632900.jsonl": "7dc9134ad332ece229a23256eaf5454c1455329e6f17fd1a3d46eadbbf091712",
    "data/processed/multistation_v1/train/USGS-02035000.csv": "fcd7513f12bae70e871d5162a1b578e7f3d9e392b787856894fa27235b2de98e",
    "data/processed/masks_multistation_v1/train/USGS-02035000.jsonl": "c9a3e940c9329cf9989051798e1dc23ef030d50dc6cb7643533bf85d6a85f249",
    "data/processed/multistation_v1/train/USGS-02054750.csv": "7e9fdac0f6a15f8321147a1ee1af08b5ba8543d1f809471f0a2177c6caa5b3fa",
    "data/processed/masks_multistation_v1/train/USGS-02054750.jsonl": "23fd6a832819bf1e78db6eb1239f1d2d28536daa98b162273b7591bd156de718",
    "data/processed/multistation_v1/train/USGS-05543010.csv": "ae27742fd69be7263e59d3cede34c25988115240091bf074a6e9834ef3052e89",
    "data/processed/masks_multistation_v1/train/USGS-05543010.jsonl": "15aa67cf75213f5b4c29b0f4df88131f93df4b5ba17e292efcb5b327b61c229e",
    "data/processed/multistation_v1/train/USGS-04027000.csv": "b4b33596ecd829719f365a3df01a2200dc2581ee8620aa9270856c70f8f8e7a7",
    "data/processed/masks_multistation_v1/train/USGS-04027000.jsonl": "6949c926a68f0d92fe6ff83961e7493043092a267405786f28dc260f67bbe09b"
  },
  "training_code_files": {
    "trainer": "src/modeling/train_conditional_diffusion_screen.py",
    "diffusion_model": "src/modeling/multistation_conditional_diffusion.py",
    "control_model": "src/modeling/multistation_control_tcn.py",
    "torch_data": "src/modeling/multistation_torch_data.py",
    "scaler": "src/modeling/multistation_scaling.py",
    "dataset": "src/modeling/multistation_dataset.py"
  },
  "selection_rule": "Metadata-only subset of the previous fixed 150; one long single-channel temperature and DO per train station. Prefer 14/17 days alternating by sorted station/channel, then SHA256(20261206|example_id); available-duration fallback recorded in selection.",
  "previous_selection_sha256": "6516aa1245042ce8449f1165129464629c093142c5939be0773a5fd00391055e",
  "selected_examples": [
    {
      "dataset_index": 148,
      "station_id": "USGS-01632900",
      "window_family": "long",
      "example_id": "train_USGS-01632900_long_single_00010_14d_00013",
      "pattern_id": "single_00010",
      "masked_steps_per_channel": 1344,
      "parameter_codes": [
        "00010"
      ],
      "window_start_utc": "2019-04-26T00:00:00Z",
      "mask_start_utc": "2019-05-02T12:00:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2019-05-16T12:00:00Z",
      "window_end_exclusive_utc": "2019-05-26T00:00:00Z"
    },
    {
      "dataset_index": 74,
      "station_id": "USGS-01632900",
      "window_family": "long",
      "example_id": "train_USGS-01632900_long_single_00300_14d_00006",
      "pattern_id": "single_00300",
      "masked_steps_per_channel": 1344,
      "parameter_codes": [
        "00300"
      ],
      "window_start_utc": "2018-06-29T00:00:00Z",
      "mask_start_utc": "2018-07-07T22:45:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2018-07-21T22:45:00Z",
      "window_end_exclusive_utc": "2018-07-29T00:00:00Z"
    },
    {
      "dataset_index": 10308,
      "station_id": "USGS-02035000",
      "window_family": "long",
      "example_id": "train_USGS-02035000_long_single_00010_17d_00035",
      "pattern_id": "single_00010",
      "masked_steps_per_channel": 1632,
      "parameter_codes": [
        "00010"
      ],
      "window_start_utc": "2018-08-14T04:00:00Z",
      "mask_start_utc": "2018-08-20T04:30:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2018-09-06T04:30:00Z",
      "window_end_exclusive_utc": "2018-09-13T04:00:00Z"
    },
    {
      "dataset_index": 10337,
      "station_id": "USGS-02035000",
      "window_family": "long",
      "example_id": "train_USGS-02035000_long_single_00300_14d_00046",
      "pattern_id": "single_00300",
      "masked_steps_per_channel": 1344,
      "parameter_codes": [
        "00300"
      ],
      "window_start_utc": "2018-12-18T04:00:00Z",
      "mask_start_utc": "2018-12-26T17:15:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2019-01-09T17:15:00Z",
      "window_end_exclusive_utc": "2019-01-17T04:00:00Z"
    },
    {
      "dataset_index": 20953,
      "station_id": "USGS-02054750",
      "window_family": "long",
      "example_id": "train_USGS-02054750_long_single_00010_14d_00033",
      "pattern_id": "single_00010",
      "masked_steps_per_channel": 1344,
      "parameter_codes": [
        "00010"
      ],
      "window_start_utc": "2025-07-18T17:15:00Z",
      "mask_start_utc": "2025-07-25T20:45:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2025-08-08T20:45:00Z",
      "window_end_exclusive_utc": "2025-08-17T17:15:00Z"
    },
    {
      "dataset_index": 21029,
      "station_id": "USGS-02054750",
      "window_family": "long",
      "example_id": "train_USGS-02054750_long_single_00300_17d_00049",
      "pattern_id": "single_00300",
      "masked_steps_per_channel": 1632,
      "parameter_codes": [
        "00300"
      ],
      "window_start_utc": "2026-09-04T17:15:00Z",
      "mask_start_utc": "2026-09-11T17:15:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2026-09-28T17:15:00Z",
      "window_end_exclusive_utc": "2026-10-04T17:15:00Z"
    },
    {
      "dataset_index": 39160,
      "station_id": "USGS-04027000",
      "window_family": "long",
      "example_id": "train_USGS-04027000_long_single_00010_17d_00012",
      "pattern_id": "single_00010",
      "masked_steps_per_channel": 1632,
      "parameter_codes": [
        "00010"
      ],
      "window_start_utc": "2013-02-28T05:00:00Z",
      "mask_start_utc": "2013-03-06T18:45:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2013-03-23T18:45:00Z",
      "window_end_exclusive_utc": "2013-03-30T05:00:00Z"
    },
    {
      "dataset_index": 39255,
      "station_id": "USGS-04027000",
      "window_family": "long",
      "example_id": "train_USGS-04027000_long_single_00300_17d_00023",
      "pattern_id": "single_00300",
      "masked_steps_per_channel": 1632,
      "parameter_codes": [
        "00300"
      ],
      "window_start_utc": "2014-09-18T05:00:00Z",
      "mask_start_utc": "2014-09-25T03:15:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2014-10-12T03:15:00Z",
      "window_end_exclusive_utc": "2014-10-18T05:00:00Z"
    },
    {
      "dataset_index": 29727,
      "station_id": "USGS-05543010",
      "window_family": "long",
      "example_id": "train_USGS-05543010_long_single_00010_14d_00075",
      "pattern_id": "single_00010",
      "masked_steps_per_channel": 1344,
      "parameter_codes": [
        "00010"
      ],
      "window_start_utc": "2023-09-14T06:00:00Z",
      "mask_start_utc": "2023-09-21T21:15:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2023-10-05T21:15:00Z",
      "window_end_exclusive_utc": "2023-10-14T06:00:00Z"
    },
    {
      "dataset_index": 29568,
      "station_id": "USGS-05543010",
      "window_family": "long",
      "example_id": "train_USGS-05543010_long_single_00300_17d_00005",
      "pattern_id": "single_00300",
      "masked_steps_per_channel": 1632,
      "parameter_codes": [
        "00300"
      ],
      "window_start_utc": "2020-11-12T06:00:00Z",
      "mask_start_utc": "2020-11-18T08:30:00Z",
      "window_steps": 2880,
      "mask_end_exclusive_utc": "2020-12-05T08:30:00Z",
      "window_end_exclusive_utc": "2020-12-12T06:00:00Z"
    }
  ],
  "selection_sha256": "cdd57ea7f035aaaf6302992161d69628a8bfed1474d286ee228e0a0701dc8e84",
  "sample_seed": 20261121,
  "seed_namespace": "train_only_diffusion_in_sample_diagnostic_v1",
  "samples_per_example": 100,
  "sample_chunk_size": 8,
  "diffusion_steps": 50,
  "selected_reverse_steps_zero_based": [
    49,
    39,
    29,
    19,
    9,
    4,
    1,
    0
  ],
  "retained_trajectory_draw_indices": [
    0,
    1,
    2
  ],
  "quantiles": [
    0.05,
    0.5,
    0.95
  ],
  "sampler": "Call unchanged sample(); temporarily observe forward inputs/epsilon without consuming RNG or altering return values; require exact equality with an unobserved same-seed sample for every example.",
  "target_gate": "Persist and hash every selected target-free prediction/trace before the first loss_targets_at call.",
  "interpretation_limit": "Descriptive in-sample train trace. Intermediate x_t is noisy, x0_hat is a diagnostic estimate; neither is a calibrated interval. No known true epsilon exists on a generated reverse chain. No CI, retraining, scaler change, hybrid fitting, validation or final-test dataset."
}''')


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return value


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def _atomic_npz(path: Path, arrays: dict) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def _offset(chosen: dict) -> int:
    from multistation_dataset import parse_utc
    seconds = (parse_utc(chosen['mask_start_utc']) - parse_utc(chosen['window_start_utc'])).total_seconds()
    length = int(chosen['masked_steps_per_channel'])
    if seconds < 0 or seconds % 900 or seconds // 900 + length > chosen['window_steps']:
        raise ValueError('Frozen trace mask is off-grid or outside its window')
    return int(seconds // 900)


def _boundary_context(inputs, chosen: dict, scaler) -> dict:
    from multistation_dataset import CHANNEL_CODES, parse_utc
    code = chosen['parameter_codes'][0]
    channel = CHANNEL_CODES.index(code)
    start, length = _offset(chosen), chosen['masked_steps_per_channel']
    left = next((t for t in range(start - 1, -1, -1) if inputs.input_mask[t * 5 + channel]), None)
    right = next((t for t in range(start + length, inputs.shape[0]) if inputs.input_mask[t * 5 + channel]), None)
    if left is None or right is None:
        raise ValueError('Preregistered trace requires two visible boundaries; no replacement example')
    parameter = scaler.parameters_by_channel[code]
    if parameter.transform != 'identity':
        raise ValueError('This trace is bound to the identity robust-IQR transform')
    out = {'parameter_code': code, 'mask_offset': start, 'mask_length': length,
           'scaler_center': parameter.center, 'scaler_scale': parameter.scale,
           'scaler_transform': parameter.transform}
    for side, step in [('left', left), ('right', right)]:
        value = float(inputs.values_raw[step * 5 + channel])
        if not math.isfinite(value):
            raise ValueError('A visible boundary is nonfinite')
        out[side] = {
            'window_step': step,
            'timestamp_utc': (parse_utc(chosen['window_start_utc']) + timedelta(minutes=15 * step)).isoformat().replace('+00:00', 'Z'),
            'value_raw': value, 'value_scaled_float64': (value - parameter.center) / parameter.scale,
            'steps_from_mask_edge': start - step if side == 'left' else step - (start + length - 1),
        }
    return out


def _check_selection(dataset) -> None:
    if dataset.role != 'train' or len(dataset) != 49652 or len(dataset.stations) != 5:
        raise ValueError('Expected the frozen five-station train role')
    selected = PROTOCOL['selected_examples']
    if len(selected) != 10 or _digest(selected) != PROTOCOL['selection_sha256']:
        raise ValueError('Embedded trace selection is corrupt')
    pairs = set()
    for chosen in selected:
        sid, record = dataset.examples[chosen['dataset_index']]
        if sid != chosen['station_id'] or any(record.get(k) != v for k, v in chosen.items() if k != 'dataset_index'):
            raise ValueError(f'Frozen selection metadata differs: {chosen["example_id"]}')
        code = chosen['parameter_codes'][0]
        if chosen['window_family'] != 'long' or code not in ('00010', '00300') or chosen['pattern_id'] != f'single_{code}':
            raise ValueError('Trace selection is not a single-channel long temperature/DO mask')
        if len(chosen['parameter_codes']) != 1 or (sid, code) in pairs:
            raise ValueError('Trace has duplicate or multi-channel cases')
        pairs.add((sid, code))
        inputs = dataset.model_inputs_at(chosen['dataset_index'])
        start, length = _offset(chosen), chosen['masked_steps_per_channel']
        expected = {(start + t) * 5 + inputs.channel_codes.index(code) for t in range(length)}
        if {i for i, flag in enumerate(inputs.artificial_mask) if flag} != expected:
            raise ValueError('Artificial mask and trace positions differ')
        if any(inputs.input_mask[i] or math.isfinite(inputs.values_raw[i]) for i in expected):
            raise ValueError('Hidden target is present in the model input')
    if pairs != {(sid, code) for sid in dataset.stations for code in ('00010', '00300')}:
        raise ValueError('Trace does not cover all train station/channel pairs')


def _preflight(root: Path):
    for relative, expected in {**PROTOCOL['frozen_file_sha256'], **PROTOCOL['train_file_sha256']}.items():
        if _sha256(root / relative) != expected:
            raise ValueError(f'Frozen source hash differs: {relative}')
    mirror = root / 'configs/modeling/train_only_reverse_trace_protocol_v1.json'
    if mirror.exists() and _read(mirror) != PROTOCOL:
        raise ValueError('Embedded protocol and repository mirror differ')
    from multistation_dataset import MultistationMaskedDataset
    from multistation_scaling import MultistationScaler
    dataset = MultistationMaskedDataset(root, 'train')
    _check_selection(dataset)
    scaler = MultistationScaler.from_train_report(root, 'robust_iqr_global_pooled')
    contexts = [_boundary_context(dataset.model_inputs_at(c['dataset_index']), c, scaler)
                for c in PROTOCOL['selected_examples']]
    return dataset, scaler, contexts


def _verify_run(run_dir: Path, dataset, scaler) -> dict:
    path = run_dir / 'run_manifest.json'
    if _sha256(path) != PROTOCOL['training_run_manifest_sha256']:
        raise ValueError('Completed training-run manifest hash differs')
    manifest = _read(path)
    expected = {
        'run_id': PROTOCOL['training_run_id'], 'status': 'completed_fixed_step_train_only',
        'role_loaded': 'train', 'model_status': {'diffusion': 'completed', 'control': 'completed'},
        'train_example_count': len(dataset), 'split_id': dataset.split_manifest['split_id'],
        'mask_plan_id': dataset.mask_manifest['mask_plan_id'],
        'protocol_sha256': PROTOCOL['frozen_file_sha256']['configs/modeling/generative_diffusion_protocol_v1.json'],
        'scaler_train_report_sha256': scaler.train_report_sha256,
        'checkpoint_sha256': PROTOCOL['checkpoint_sha256'],
        'train_source_csv_sha256_by_station': {sid: s.source_csv_sha256 for sid, s in sorted(dataset.stations.items())},
        'train_mask_jsonl_sha256_by_station': {x['station_id']: x['sha256'] for x in dataset.mask_manifest['station_outputs'] if x['station_role'] == 'train'},
        'training_code_sha256': {k: PROTOCOL['frozen_file_sha256'][v] for k, v in PROTOCOL['training_code_files'].items()},
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f'Training identity differs: {key}')
    for key in ('validation_dataset_constructed', 'validation_targets_loaded', 'final_test_used', 'final_test_dataset_constructed'):
        if manifest.get(key):
            raise ValueError(f'Training manifest indicates forbidden role access: {key}')
    for kind, expected_hash in PROTOCOL['checkpoint_sha256'].items():
        if _sha256(run_dir / kind / 'latest_checkpoint.pt') != expected_hash:
            raise ValueError(f'Terminal {kind} checkpoint hash differs')
    return manifest


def _output_guard(root: Path, run_dir: Path | None, output: Path) -> None:
    protected = [root / x for x in ('src', 'configs', 'docs', 'data/processed')]
    if run_dir is not None:
        protected.append(run_dir)
    for path in protected:
        if output.resolve().is_relative_to(path.resolve()):
            raise ValueError(f'Trace output lies inside a protected source/run directory: {path}')


def _validate_marker(case_dir: Path, identity_hash: str, chosen: dict) -> dict:
    marker = _read(case_dir / 'prediction_complete.json')
    if marker.get('identity_sha256') != identity_hash or marker.get('selection') != chosen or marker.get('exact_sampler_parity') is not True:
        raise ValueError('Prediction marker identity or sampler parity differs')
    if set(marker.get('files', {})) != {'predictions.npz', 'predictions.csv', 'reverse_steps.csv', 'context.json'}:
        raise ValueError('Prediction marker file set differs')
    for name, expected in marker['files'].items():
        if _sha256(case_dir / name) != expected:
            raise ValueError(f'Prediction trace hash differs: {case_dir / name}')
    return marker


def _target_gate(run_output: Path, identity_hash: str) -> list[dict]:
    """Validate ALL immutable target-free artifacts before exposing any target."""
    return [_validate_marker(run_output / c['example_id'], identity_hash, c)
            for c in PROTOCOL['selected_examples']]


def _observed_sample(model, condition, *, generator, channel: int, start: int, length: int):
    """Observe the unchanged sampler, including next-step inputs as post states.

    sample() calls self.forward directly, so a module forward hook would not
    observe it. This temporary wrapper returns the exact original epsilon and
    consumes no random numbers. All retained tensors are detached CPU copies.
    """
    import numpy as np
    import torch
    steps = PROTOCOL['selected_reverse_steps_zero_based']
    captured = {name: {step: [] for step in steps} for name in ('xt', 'epsilon', 'x0_hat', 'mean', 'post')}
    original = model.forward
    call_steps = []

    def extract(tensor):
        return tensor[:, channel, start:start + length].detach().cpu().numpy().copy()

    def observe(cond, current, timesteps):
        step = int(timesteps[0].item())
        if not torch.all(timesteps == step).item():
            raise ValueError('Unexpected mixed diffusion steps in sampler')
        call_steps.append(step)
        epsilon = original(cond, current, timesteps)
        # Input of step t-1 is the actual post-update state of step t.
        if step + 1 in steps:
            captured['post'][step + 1].append(extract(current))
        if step in steps:
            beta = model.betas[step].to(dtype=current.dtype)
            alpha = model.alphas[step].to(dtype=current.dtype)
            alpha_bar = model.alpha_bars[step].to(dtype=current.dtype)
            mean = (current - beta / (1.0 - alpha_bar).sqrt() * epsilon) / alpha.sqrt()
            x0 = (current - (1.0 - alpha_bar).sqrt() * epsilon) / alpha_bar.sqrt()
            for name, value in [('xt', current), ('epsilon', epsilon), ('x0_hat', x0), ('mean', mean)]:
                captured[name][step].append(extract(value))
        return epsilon

    with patch.object(model, 'forward', observe):
        draws = model.sample(condition, num_samples=PROTOCOL['samples_per_example'],
                             sample_chunk_size=PROTOCOL['sample_chunk_size'], generator=generator)
    chunks = math.ceil(PROTOCOL['samples_per_example'] / PROTOCOL['sample_chunk_size'])
    if call_steps != list(range(PROTOCOL['diffusion_steps'] - 1, -1, -1)) * chunks:
        raise ValueError('Observed sampler call sequence differs from the frozen sampler')
    final = draws[0, :, channel, start:start + length].detach().cpu().numpy().copy()
    captured['post'][0] = [final]
    arrays = {}
    for name, by_step in captured.items():
        all_steps = np.stack([np.concatenate(by_step[step], axis=0) for step in steps])
        if all_steps.shape != (len(steps), PROTOCOL['samples_per_example'], length) or not np.isfinite(all_steps).all():
            raise ValueError(f'Incomplete/nonfinite sampler trace: {name}')
        arrays[f'{name}_quantiles_scaled'] = np.quantile(all_steps, PROTOCOL['quantiles'], axis=1, method='linear').transpose(1, 0, 2)
        arrays[f'{name}_trajectories_scaled'] = all_steps[:, PROTOCOL['retained_trajectory_draw_indices'], :]
    if not np.array_equal(arrays['post_trajectories_scaled'][-1], final[PROTOCOL['retained_trajectory_draw_indices']]):
        raise ValueError('Terminal traced state differs from returned samples')
    return draws, arrays


def _write_csv(path: Path, names: list[str], rows) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerows(rows)
    tmp.replace(path)


def _generate_case(dataset, scaler, diffusion, control, device, chosen: dict, context: dict, case_dir: Path, identity_hash: str) -> dict:
    import numpy as np
    import torch
    from generate_conditional_diffusion_predictions import _batch_seed, _inverse_channel
    from multistation_dataset import CHANNEL_CODES, parse_utc
    from multistation_torch_data import collate_model_inputs
    inputs = dataset.model_inputs_at(chosen['dataset_index'])
    condition = collate_model_inputs([inputs], scaler).to(device)
    code = chosen['parameter_codes'][0]
    channel = CHANNEL_CODES.index(code)
    start, length = context['mask_offset'], context['mask_length']
    if not torch.equal(condition[0, 10:15].bool().cpu(),
                       torch.tensor(list(inputs.artificial_mask), dtype=torch.bool).reshape(-1, 5).T):
        raise ValueError('Condition tensor has a shifted artificial mask')
    if torch.count_nonzero(condition[0, :5][condition[0, 10:15].bool()]).item():
        raise ValueError('Condition tensor contains nonzero hidden value placeholders')
    seed = _batch_seed(PROTOCOL['sample_seed'], f"{PROTOCOL['seed_namespace']}|{chosen['example_id']}")
    with torch.inference_mode():
        control_scaled = control(condition)[0, channel, start:start + length].detach().cpu().numpy()
        observed, arrays = _observed_sample(diffusion, condition, generator=torch.Generator(device=device).manual_seed(seed),
                                            channel=channel, start=start, length=length)
        plain = diffusion.sample(condition, num_samples=100, sample_chunk_size=8,
                                 generator=torch.Generator(device=device).manual_seed(seed))
        if not torch.equal(observed, plain):
            raise ValueError('Observed sampler changed draws; targets remain sealed')
    draws_scaled = observed[0, :, channel, start:start + length].detach().cpu().numpy().copy()
    parameter = scaler.parameters_by_channel[code]
    draws_raw = _inverse_channel(draws_scaled, parameter)
    quantiles_raw = np.quantile(draws_raw, PROTOCOL['quantiles'], axis=0, method='linear')
    control_raw = _inverse_channel(control_scaled, parameter)
    left, right = context['left'], context['right']
    interpolation_raw = np.asarray([left['value_raw'] + (t - left['window_step']) / (right['window_step'] - left['window_step']) * (right['value_raw'] - left['value_raw']) for t in range(start, start + length)])
    arrays.update({'condition_planes': condition[0].detach().cpu().numpy(),
                   'reverse_steps': np.asarray(PROTOCOL['selected_reverse_steps_zero_based']),
                   'draws_scaled': draws_scaled, 'final_quantiles_raw': quantiles_raw,
                   'control_raw': control_raw, 'interpolation_raw': interpolation_raw})
    for name, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(f'Nonfinite target-free artifact: {name}')
    case_dir.mkdir(parents=True, exist_ok=True)
    _atomic_npz(case_dir / 'predictions.npz', arrays)
    _atomic_json(case_dir / 'context.json', {**context, 'sample_seed': seed, 'selection': chosen,
                 'condition_planes_order': ['visible_scaled', 'input_mask', 'artificial_mask', 'natural_missing_mask', 'quality_excluded_mask'],
                 'trace_axes': 'stage arrays: selected_reverse_step, quantile_or_trajectory_draw, target_time',
                 'quantiles': PROTOCOL['quantiles'], 'trajectory_draw_indices': PROTOCOL['retained_trajectory_draw_indices'],
                 'units': 'epsilon is dimensionless noise; xt/mean/post are noisy scaled states; x0_hat is an unclipped clean-state diagnostic estimate; final predictions are physical units'})
    time0 = parse_utc(chosen['mask_start_utc'])
    _write_csv(case_dir / 'predictions.csv', ['timestamp_utc', 'parameter_code', 'diffusion_q05', 'diffusion_q50', 'diffusion_q95', 'control', 'interpolation'],
               (( (time0 + timedelta(minutes=15 * t)).isoformat().replace('+00:00', 'Z'), code,
                  *quantiles_raw[:, t].tolist(), float(control_raw[t]), float(interpolation_raw[t])) for t in range(length)))
    x0_quantiles_raw = _inverse_channel(arrays['x0_hat_quantiles_scaled'], parameter)
    _write_csv(case_dir / 'reverse_steps.csv',
               ['reverse_step', 'timestamp_utc', 'parameter_code', 'xt_q50_scaled', 'epsilon_q50',
                'reverse_mean_q50_scaled', 'post_q50_scaled', 'x0_hat_q05_raw', 'x0_hat_q50_raw', 'x0_hat_q95_raw'],
               ((step, (time0 + timedelta(minutes=15 * t)).isoformat().replace('+00:00', 'Z'), code,
                 float(arrays['xt_quantiles_scaled'][j, 1, t]), float(arrays['epsilon_quantiles_scaled'][j, 1, t]),
                 float(arrays['mean_quantiles_scaled'][j, 1, t]), float(arrays['post_quantiles_scaled'][j, 1, t]),
                 *x0_quantiles_raw[j, :, t].tolist())
                for j, step in enumerate(PROTOCOL['selected_reverse_steps_zero_based']) for t in range(length)))
    marker = {'identity_sha256': identity_hash, 'selection': chosen, 'exact_sampler_parity': True,
              'target_view_accessed': False, 'files': {name: _sha256(case_dir / name) for name in ('predictions.npz', 'predictions.csv', 'reverse_steps.csv', 'context.json')}}
    _atomic_json(case_dir / 'prediction_complete.json', marker)
    return marker


def _score_case(dataset, scaler, chosen: dict, case_dir: Path, iqr: float) -> dict:
    import numpy as np
    from multistation_dataset import CHANNEL_CODES, parse_utc
    from generate_conditional_diffusion_predictions import _inverse_channel
    # Caller must have completed _target_gate for every preregistered example.
    inputs = dataset.model_inputs_at(chosen['dataset_index'])
    raw, loss_mask = dataset.loss_targets_at(chosen['dataset_index'])
    if bytes(loss_mask) != bytes(inputs.artificial_mask):
        raise ValueError('Target mask differs from the target-free mask')
    code = chosen['parameter_codes'][0]
    channel = CHANNEL_CODES.index(code)
    start, length = _offset(chosen), chosen['masked_steps_per_channel']
    target = np.asarray([raw[(start + t) * 5 + channel] for t in range(length)], dtype=np.float64)
    if not np.isfinite(target).all() or not math.isfinite(iqr) or iqr <= 0:
        raise ValueError('Invalid train target or train IQR')
    with np.load(case_dir / 'predictions.npz', allow_pickle=False) as stored:
        q = stored['final_quantiles_raw']
        result = {'selection': chosen, 'target_cell_count': length,
                  'coverage_90': float(np.mean((q[0] <= target) & (target <= q[2]))), 'point_metrics': {}, 'x0_hat_trace': []}
        for kind, values in [('diffusion_q50', q[1]), ('control', stored['control_raw']), ('interpolation', stored['interpolation_raw'])]:
            result['point_metrics'][kind] = {'nmae': float(np.mean(np.abs(values - target)) / iqr),
                                           'signed_bias_iqr': float(np.mean(values - target) / iqr)}
        for j, step in enumerate(PROTOCOL['selected_reverse_steps_zero_based']):
            estimate = _inverse_channel(stored['x0_hat_quantiles_scaled'][j, 1], scaler.parameters_by_channel[code])
            result['x0_hat_trace'].append({'reverse_step': step, 'q50_nmae': float(np.mean(np.abs(estimate - target)) / iqr),
                                         'q50_signed_bias_iqr': float(np.mean(estimate - target) / iqr),
                                         'xt_scaled_mean_over_time_q50': float(stored['xt_quantiles_scaled'][j, 1].mean()),
                                         'epsilon_mean_over_time_q50': float(stored['epsilon_quantiles_scaled'][j, 1].mean())})
    time0 = parse_utc(chosen['mask_start_utc'])
    _write_csv(case_dir / 'train_targets.csv', ['timestamp_utc', 'parameter_code', 'target_raw'],
               (((time0 + timedelta(minutes=15 * t)).isoformat().replace('+00:00', 'Z'), code, float(value)) for t, value in enumerate(target)))
    result['train_target_csv_sha256'] = _sha256(case_dir / 'train_targets.csv')
    _atomic_json(case_dir / 'diagnostic_scores.json', result)
    return result


def run(root: Path, training_run_dir: Path | None, output_dir: Path | None, *, preflight_only: bool) -> dict:
    root = root.resolve()
    sys.path.insert(0, str(root / 'src/modeling'))
    print('Checking frozen files, train masks and visible boundaries...', flush=True)
    dataset, scaler, contexts = _preflight(root)
    summary = {'status': 'prepared_train_only_reverse_trace_no_inference', 'role_loaded': 'train',
               'script_sha256': _sha256(Path(__file__)),
               'protocol_sha256_canonical_json': _digest(PROTOCOL), 'selection_sha256': PROTOCOL['selection_sha256'],
               'selected_example_count': 10, 'target_cell_count': sum(c['masked_steps_per_channel'] for c in PROTOCOL['selected_examples']),
               'two_sided_boundary_count': len(contexts), 'contexts': contexts,
               'optimizer_steps': 0, 'train_target_view_accessed': False, 'validation_dataset_constructed': False,
               'validation_targets_accessed': False, 'final_test_dataset_constructed': False, 'final_test_used': False}
    if preflight_only:
        if output_dir is not None:
            output = output_dir.resolve() / 'preflight_report.json'
            _output_guard(root, training_run_dir, output)
            _atomic_json(output, summary)
        return {k: v for k, v in summary.items() if k != 'contexts'}
    if training_run_dir is None or output_dir is None:
        raise ValueError('--training-run-dir and --output-dir are required for GPU trace')
    training_run_dir = training_run_dir.resolve()
    run_output = output_dir.resolve() / f"{PROTOCOL['protocol_id']}_{PROTOCOL['training_run_id']}"
    _output_guard(root, training_run_dir, run_output)
    print('Verifying completed run and both terminal checkpoint bytes...', flush=True)
    _verify_run(training_run_dir, dataset, scaler)
    import numpy as np
    import torch
    from generate_conditional_diffusion_predictions import _load_model_weights
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'Tesla T4':
        raise RuntimeError('Trace requires the profiled Tesla T4 runtime')
    if sys.version_info[:2] != (3, 13) or np.__version__ != '2.1.3' or torch.__version__.split('+')[0] != '2.11.0':
        raise RuntimeError('Expected Python 3.13.x / NumPy 2.1.3 / PyTorch 2.11.0; do not pip-change Torch/CUDA')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda')
    training_protocol = _read(root / 'configs/modeling/generative_diffusion_protocol_v1.json')
    diffusion, _ = _load_model_weights(run_dir=training_run_dir, model_kind='diffusion', protocol=training_protocol, device=device)
    control, _ = _load_model_weights(run_dir=training_run_dir, model_kind='control', protocol=training_protocol, device=device)
    for model in (diffusion, control):
        model.requires_grad_(False)
    beta = torch.linspace(math.sqrt(0.0001), math.sqrt(0.5), 50, dtype=torch.float32).square()
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    alpha_bar_prev = torch.cat([torch.ones(1), alpha_bar[:-1]])
    expected_buffers = {'betas': beta, 'alphas': alpha, 'alpha_bars': alpha_bar, 'alpha_bars_prev': alpha_bar_prev,
                        'posterior_variance': (beta * (1 - alpha_bar_prev) / (1 - alpha_bar)).clamp_min(0)}
    # Schedule buffers were originally constructed on CPU before .to(cuda).
    for name, expected in expected_buffers.items():
        if not torch.equal(getattr(diffusion, name), expected.to(device)):
            raise ValueError(f'Loaded checkpoint schedule differs: {name}')
    identity = {'protocol': PROTOCOL, 'script_sha256': _sha256(Path(__file__)),
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
                            'cuda_build': torch.version.cuda, 'cudnn_version': torch.backends.cudnn.version(), 'device': torch.cuda.get_device_name(0)},
                'deterministic_cudnn': True, 'benchmark': False, 'tf32': False,
                'optimizer_steps': 0, 'validation_targets_accessed': False, 'final_test_used': False}
    identity_hash = _digest(identity)
    manifest_path = run_output / 'selection_manifest.json'
    expected_manifest = {'identity': identity, 'identity_sha256': identity_hash, 'contexts': contexts}
    if manifest_path.exists() and _read(manifest_path) != expected_manifest:
        raise ValueError('Existing trace identity differs; refusing mixed resume')
    if not manifest_path.exists():
        _atomic_json(manifest_path, expected_manifest)
    reused = 0
    for number, (chosen, context) in enumerate(zip(PROTOCOL['selected_examples'], contexts), 1):
        case_dir = run_output / chosen['example_id']
        if (case_dir / 'prediction_complete.json').exists():
            _validate_marker(case_dir, identity_hash, chosen)
            reused += 1
        else:
            _generate_case(dataset, scaler, diffusion, control, device, chosen, context, case_dir, identity_hash)
        print(f'Target-free traces saved: {number}/10 (resumed {reused}); train target view sealed.', flush=True)
    markers = _target_gate(run_output, identity_hash)
    _atomic_json(run_output / 'all_predictions_complete.json', {'identity_sha256': identity_hash, 'example_count': len(markers),
                 'prediction_marker_sha256': {c['example_id']: _sha256(run_output / c['example_id'] / 'prediction_complete.json') for c in PROTOCOL['selected_examples']},
                 'train_target_view_accessed': False})
    print('All 10 predictions hashed; opening train target views for diagnostic comparisons only.', flush=True)
    train_stats = _read(root / 'data/interim/modeling/multistation_train_scaler_candidates_v1.json')['pooled_train_statistics']
    results = [_score_case(dataset, scaler, c, run_output / c['example_id'], float(train_stats[c['parameter_codes'][0]]['iqr']))
               for c in PROTOCOL['selected_examples']]
    schedule = [{'reverse_step': step, 'beta': float(diffusion.betas[step].item()), 'alpha_bar': float(diffusion.alpha_bars[step].item()),
                 'x0_state_multiplier': float(diffusion.alpha_bars[step].rsqrt().item()),
                 'x0_epsilon_multiplier': float(((1 - diffusion.alpha_bars[step]) / diffusion.alpha_bars[step]).sqrt().item())}
                for step in PROTOCOL['selected_reverse_steps_zero_based']]
    report = {'status': 'completed_train_only_reverse_trace_v1', 'created_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'identity_sha256': identity_hash, 'selection_manifest_sha256': _sha256(manifest_path),
              'all_predictions_complete_sha256': _sha256(run_output / 'all_predictions_complete.json'),
              'selected_example_count': len(results), 'resumed_prediction_count': reused, 'exact_sampler_parity_all_examples': True,
              'optimizer_steps': 0, 'role_loaded': 'train', 'train_targets_accessed_after_all_predictions': True,
              'validation_targets_accessed': False, 'final_test_used': False, 'schedule': schedule, 'examples': results,
              'score_file_sha256': {c['example_id']: _sha256(run_output / c['example_id'] / 'diagnostic_scores.json') for c in PROTOCOL['selected_examples']},
              'interpretation_limit': PROTOCOL['interpretation_limit']}
    _atomic_json(run_output / 'report.json', report)
    return {k: v for k, v in report.items() if k in ('status', 'selected_example_count', 'resumed_prediction_count', 'optimizer_steps', 'exact_sampler_parity_all_examples', 'validation_targets_accessed', 'final_test_used')} | {'report': str(run_output / 'report.json')}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--training-run-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.training_run_dir, args.output_dir, preflight_only=args.preflight_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
