"""Train-only balanced sampling and PyTorch collation for multistation V1.

The model input tensor is constructed only from ``model_inputs``. Scaled loss
targets and their mask are returned as separate fields and are never appended
to the forward-input tensor.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from multistation_dataset import CHANNEL_CODES, MaskedExample, ModelInputs, MultistationMaskedDataset
from multistation_scaling import MultistationScaler


@dataclass(frozen=True)
class ScheduledBatch:
    batch_index: int
    window_family: str
    example_indices: tuple[int, ...]


@dataclass(frozen=True)
class ModelBatch:
    """Forward inputs and training targets remain separate tensor fields."""

    model_inputs: Tensor
    loss_targets_scaled: Tensor
    loss_mask: Tensor
    metadata: tuple[Mapping[str, object], ...]
    window_family: str


def _train_mask_hashes(dataset: MultistationMaskedDataset) -> dict[str, str]:
    hashes = {
        str(item["station_id"]): str(item["sha256"])
        for item in dataset.mask_manifest.get("station_outputs", [])
        if item.get("station_role") == "train"
    }
    if set(hashes) != set(dataset.stations):
        raise ValueError("Train mask manifest hashes do not match the loaded train stations")
    return dict(sorted(hashes.items()))


def build_balanced_index_schedule(
    dataset: MultistationMaskedDataset,
    *,
    batch_size: int,
    num_batches: int,
    seed: int = 20261116,
) -> list[ScheduledBatch]:
    """Create a repeatable, balanced schedule from the train role only.

    Every batch contains one window family. Families are cycled in shuffled
    blocks so their batch counts differ by at most one. Within a batch, each
    example is drawn hierarchically: station, pattern, duration, then example.
    Sampling is with replacement so small long-gap groups remain represented.
    """

    if dataset.role != "train":
        raise ValueError(f"Balanced optimizer sampling requires role='train', got {dataset.role!r}")
    if batch_size <= 0 or num_batches <= 0:
        raise ValueError("batch_size and num_batches must be positive")

    grouped: dict[str, dict[str, dict[str, dict[int, list[int]]]]] = {}
    window_steps_by_family: dict[str, set[int]] = {}
    for index, (station_id, record) in enumerate(dataset.examples):
        family = str(record["window_family"])
        pattern = str(record["pattern_id"])
        duration = int(record["masked_steps_per_channel"])
        if record.get("station_id") != station_id:
            raise ValueError(f"Station ID differs between dataset index and mask record at index {index}")
        grouped.setdefault(family, {}).setdefault(station_id, {}).setdefault(pattern, {}).setdefault(duration, []).append(index)
        window_steps_by_family.setdefault(family, set()).add(int(record["window_steps"]))

    families = sorted(grouped)
    if set(families) != {"short", "medium", "long"}:
        raise ValueError(f"Expected all V1 window families, found {families!r}")
    inconsistent_lengths = {family: sorted(steps) for family, steps in window_steps_by_family.items() if len(steps) != 1}
    if inconsistent_lengths:
        raise ValueError(f"A family contains multiple window lengths; family batching would require padding: {inconsistent_lengths}")

    rng = random.Random(seed)
    family_schedule: list[str] = []
    while len(family_schedule) < num_batches:
        cycle = list(families)
        rng.shuffle(cycle)
        family_schedule.extend(cycle)
    family_schedule = family_schedule[:num_batches]

    schedule: list[ScheduledBatch] = []
    for batch_index, family in enumerate(family_schedule):
        stations = sorted(grouped[family])
        indices: list[int] = []
        for _ in range(batch_size):
            station_id = rng.choice(stations)
            patterns = sorted(grouped[family][station_id])
            pattern = rng.choice(patterns)
            durations = sorted(grouped[family][station_id][pattern])
            duration = rng.choice(durations)
            indices.append(rng.choice(grouped[family][station_id][pattern][duration]))
        schedule.append(ScheduledBatch(batch_index, family, tuple(indices)))
    return schedule


def index_schedule_manifest(
    dataset: MultistationMaskedDataset,
    schedule: Sequence[ScheduledBatch],
    *,
    batch_size: int,
    seed: int,
) -> dict:
    """Create an auditable schedule record bound to stable example IDs."""

    if dataset.role != "train":
        raise ValueError("An optimizer schedule manifest may only be created from the train role")
    batches = []
    for batch in schedule:
        examples = []
        for index in batch.example_indices:
            if index < 0 or index >= len(dataset.examples):
                raise IndexError(f"Scheduled train example index is out of range: {index}")
            station_id, record = dataset.examples[index]
            if record.get("window_family") != batch.window_family:
                raise ValueError(f"Scheduled example family mismatch at index {index}")
            examples.append(
                {
                    "index": index,
                    "example_id": record["example_id"],
                    "station_id": station_id,
                    "pattern_id": record["pattern_id"],
                    "masked_steps_per_channel": int(record["masked_steps_per_channel"]),
                }
            )
        if len(examples) != batch_size:
            raise ValueError(f"Scheduled batch {batch.batch_index} has {len(examples)} examples, expected {batch_size}")
        batches.append(
            {
                "batch_index": batch.batch_index,
                "window_family": batch.window_family,
                "examples": examples,
            }
        )
    return {
        "schedule_id": "multistation_train_balanced_index_schedule_v1",
        "status": "train_only_schedule",
        "role": dataset.role,
        "seed": seed,
        "split_id": dataset.split_manifest.get("split_id"),
        "mask_plan_id": dataset.mask_manifest.get("mask_plan_id"),
        "train_mask_jsonl_sha256_by_station": _train_mask_hashes(dataset),
        "source_csv_sha256_by_station": {
            station_id: station.source_csv_sha256
            for station_id, station in sorted(dataset.stations.items())
        },
        "batch_size": batch_size,
        "batch_count": len(batches),
        "family_batch_counts": {
            family: sum(batch["window_family"] == family for batch in batches)
            for family in ("short", "medium", "long")
        },
        "batches": batches,
    }


def write_index_schedule_manifest(
    path: Path,
    dataset: MultistationMaskedDataset,
    schedule: Sequence[ScheduledBatch],
    *,
    batch_size: int,
    seed: int,
) -> dict:
    """Persist the paired train schedule without touching source data."""

    manifest = index_schedule_manifest(dataset, schedule, batch_size=batch_size, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)
    return manifest


def load_index_schedule_manifest(path: Path, dataset: MultistationMaskedDataset) -> tuple[list[ScheduledBatch], dict]:
    """Reload a saved schedule only when its train data identity still matches."""

    if dataset.role != "train":
        raise ValueError("An optimizer schedule may only be loaded against the train role")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read index schedule {path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Index schedule must be a JSON object")

    current_hashes = {
        station_id: station.source_csv_sha256
        for station_id, station in sorted(dataset.stations.items())
    }
    expected_identity = {
        "schedule_id": "multistation_train_balanced_index_schedule_v1",
        "status": "train_only_schedule",
        "role": "train",
        "split_id": dataset.split_manifest.get("split_id"),
        "mask_plan_id": dataset.mask_manifest.get("mask_plan_id"),
        "train_mask_jsonl_sha256_by_station": _train_mask_hashes(dataset),
        "source_csv_sha256_by_station": current_hashes,
    }
    mismatches = {
        key: (expected, manifest.get(key))
        for key, expected in expected_identity.items()
        if manifest.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Index schedule does not match the current frozen train data: {mismatches}")

    batch_size = int(manifest.get("batch_size", 0))
    raw_batches = manifest.get("batches")
    if batch_size <= 0 or not isinstance(raw_batches, list):
        raise ValueError("Index schedule has an invalid batch size or batch list")
    schedule: list[ScheduledBatch] = []
    for position, raw_batch in enumerate(raw_batches):
        if not isinstance(raw_batch, dict) or int(raw_batch.get("batch_index", -1)) != position:
            raise ValueError(f"Invalid batch record at schedule position {position}")
        family = str(raw_batch.get("window_family", ""))
        raw_examples = raw_batch.get("examples")
        if not isinstance(raw_examples, list) or len(raw_examples) != batch_size:
            raise ValueError(f"Invalid example list at schedule position {position}")
        indices = []
        for item in raw_examples:
            index = int(item["index"])
            if index < 0 or index >= len(dataset.examples):
                raise IndexError(f"Scheduled example index is out of range: {index}")
            station_id, record = dataset.examples[index]
            expected_item = {
                "example_id": record["example_id"],
                "station_id": station_id,
                "pattern_id": record["pattern_id"],
                "masked_steps_per_channel": int(record["masked_steps_per_channel"]),
            }
            if any(item.get(key) != value for key, value in expected_item.items()):
                raise ValueError(f"Scheduled example identity mismatch at dataset index {index}")
            if record.get("window_family") != family:
                raise ValueError(f"Scheduled family mismatch at dataset index {index}")
            indices.append(index)
        schedule.append(ScheduledBatch(position, family, tuple(indices)))

    if int(manifest.get("batch_count", -1)) != len(schedule):
        raise ValueError("Index schedule batch_count does not match its batch records")
    expected_family_counts = {
        family: sum(batch.window_family == family for batch in schedule)
        for family in ("short", "medium", "long")
    }
    if manifest.get("family_batch_counts") != expected_family_counts:
        raise ValueError("Index schedule family batch counts do not match its batch records")
    return schedule, manifest


def _channel_time_tensor(values: Sequence[float], time_steps: int, channels: int) -> Tensor:
    return torch.tensor(list(values), dtype=torch.float32).reshape(time_steps, channels).transpose(0, 1).contiguous()


def collate_model_inputs(
    examples: Sequence[ModelInputs],
    scaler: MultistationScaler,
) -> Tensor:
    """Scale only visible inputs and return [batch, 25, time] model tensors.

    This target-free path is for validation/inference: it never reads or
    transforms blackout target values. Callers can score targets only after
    the forward pass has completed.
    """

    if not examples:
        raise ValueError("Cannot collate an empty batch")
    first_inputs = examples[0]
    time_steps, channels = first_inputs.shape
    if channels != len(CHANNEL_CODES) or tuple(first_inputs.channel_codes) != CHANNEL_CODES:
        raise ValueError("Unexpected loader channel layout")

    model_rows: list[Tensor] = []
    for inputs in examples:
        if inputs.shape != first_inputs.shape or tuple(inputs.channel_codes) != CHANNEL_CODES:
            raise ValueError("All examples in a batch must share the same time/channel shape and order")

        scaled_inputs = scaler.transform_visible_inputs(inputs)
        value_plane = _channel_time_tensor(scaled_inputs.values_scaled, time_steps, channels)
        mask_planes = [
            _channel_time_tensor(getattr(scaled_inputs, name), time_steps, channels)
            for name in (
                "input_mask",
                "artificial_mask",
                "natural_missing_mask",
                "quality_excluded_mask",
            )
        ]
        model_rows.append(torch.cat([value_plane, *mask_planes], dim=0))

    return torch.stack(model_rows, dim=0)


def collate_masked_examples(
    examples: Sequence[MaskedExample],
    scaler: MultistationScaler,
    *,
    expected_window_family: str | None = None,
) -> ModelBatch:
    """Scale and collate train examples into separated model/loss tensors."""

    if not examples:
        raise ValueError("Cannot collate an empty batch")
    family = str(examples[0].metadata["window_family"])
    if expected_window_family is not None and family != expected_window_family:
        raise ValueError(f"Batch family {family!r} differs from scheduled family {expected_window_family!r}")
    if any(str(example.metadata["window_family"]) != family for example in examples):
        raise ValueError("A batch cannot mix window families")

    model_inputs = collate_model_inputs(
        [example.model_inputs for example in examples],
        scaler,
    )
    first_inputs = examples[0].model_inputs
    time_steps, channels = first_inputs.shape
    target_rows: list[Tensor] = []
    loss_mask_rows: list[Tensor] = []
    metadata: list[Mapping[str, object]] = []
    for example in examples:
        scaled_targets = scaler.transform_loss_targets(example)
        target_rows.append(_channel_time_tensor(scaled_targets.values_scaled, time_steps, channels))
        loss_mask_rows.append(_channel_time_tensor(scaled_targets.loss_mask, time_steps, channels))
        metadata.append(example.metadata)

    return ModelBatch(
        model_inputs=model_inputs,
        loss_targets_scaled=torch.stack(target_rows, dim=0),
        loss_mask=torch.stack(loss_mask_rows, dim=0),
        metadata=tuple(metadata),
        window_family=family,
    )


def masked_huber_loss(
    predictions: Tensor,
    targets_scaled: Tensor,
    loss_mask: Tensor,
    *,
    delta: float = 1.0,
) -> Tensor:
    """Huber loss averaged by example, then channel, then batch.

    Only true ``loss_mask`` positions enter the elementwise loss. This prevents
    longer blackouts and multi-channel patterns from receiving extra weight
    simply because they contain more target cells.
    """

    if predictions.shape != targets_scaled.shape or predictions.shape != loss_mask.shape:
        raise ValueError(
            f"Prediction/target/mask shapes must match; got {predictions.shape}, "
            f"{targets_scaled.shape}, {loss_mask.shape}"
        )
    if predictions.ndim != 3:
        raise ValueError("Expected tensors with shape [batch, channel, time]")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("Huber delta must be finite and positive")
    if not torch.all((loss_mask == 0) | (loss_mask == 1)).item():
        raise ValueError("loss_mask must contain only 0 and 1")

    selected = loss_mask.to(dtype=torch.bool)
    batch_size, channel_count, _ = predictions.shape
    batch_indices, channel_indices, _ = selected.nonzero(as_tuple=True)
    if batch_indices.numel() == 0:
        raise ValueError("Batch contains no loss targets")
    selected_predictions = predictions[selected]
    selected_targets = targets_scaled[selected]
    if not torch.isfinite(selected_predictions).all().item():
        raise ValueError("A prediction at a loss target is nonfinite")
    if not torch.isfinite(selected_targets).all().item():
        raise ValueError("A scaled target at a loss target is nonfinite")

    element_losses = F.huber_loss(selected_predictions, selected_targets, reduction="none", delta=delta)
    group_indices = batch_indices * channel_count + channel_indices
    group_sums = torch.zeros(
        batch_size * channel_count,
        dtype=element_losses.dtype,
        device=element_losses.device,
    ).index_add(0, group_indices, element_losses)
    group_counts = torch.zeros(
        batch_size * channel_count,
        dtype=element_losses.dtype,
        device=element_losses.device,
    ).index_add(0, group_indices, torch.ones_like(element_losses))
    channel_valid = group_counts > 0
    channel_means = (group_sums / group_counts.clamp_min(1)).reshape(batch_size, channel_count)
    channel_valid = channel_valid.reshape(batch_size, channel_count)
    valid_channels_per_example = channel_valid.sum(dim=1)
    example_valid = valid_channels_per_example > 0
    per_example = (
        (channel_means * channel_valid).sum(dim=1)
        / valid_channels_per_example.clamp_min(1)
    )
    return per_example[example_valid].mean()
