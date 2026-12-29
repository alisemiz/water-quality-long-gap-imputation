"""Mask-preserving transforms for the frozen multistation V1 loader.

Scaler parameters are read from the train-only candidate report. This module
does not fit parameters, change the loader's raw arrays, or access final-test
data. Model inputs and loss targets have separate APIs by design.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from multistation_dataset import CHANNEL_CODES, MaskedExample, ModelInputs


SCALER_REPORT_REL = "data/interim/modeling/multistation_train_scaler_candidates_v1.json"
EXPECTED_REPORT_STATUS = "candidate_only_unselected"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ChannelScaler:
    transform: str
    center: float
    scale: float


@dataclass(frozen=True)
class ScaledModelInputs:
    """Scaled values and copied masks allowed into model forward."""

    shape: tuple[int, int]
    channel_codes: tuple[str, ...]
    values_scaled: array.array
    input_mask: bytes
    artificial_mask: bytes
    natural_missing_mask: bytes
    quality_excluded_mask: bytes


@dataclass(frozen=True)
class ScaledLossTargets:
    """Scaled blackout-only targets, kept separate from model inputs."""

    shape: tuple[int, int]
    channel_codes: tuple[str, ...]
    values_scaled: array.array
    loss_mask: bytes


@dataclass(frozen=True)
class MultistationScaler:
    candidate_id: str
    channel_order: tuple[str, ...]
    parameters_by_channel: Mapping[str, ChannelScaler]
    train_report_sha256: str

    @classmethod
    def from_train_report(cls, root: Path, candidate_id: str) -> "MultistationScaler":
        """Load one available candidate without fitting on any role."""

        root = root.resolve()
        report_path = root / SCALER_REPORT_REL
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read train-only scaler report {report_path}: {exc}") from exc
        if not isinstance(report, dict):
            raise ValueError(f"Expected a JSON object in train-only scaler report {report_path}")

        expected_provenance = {
            "status": EXPECTED_REPORT_STATUS,
            "role_used_for_fit": "train",
            "validation_used_for_fit": False,
            "final_test_used": False,
            "clipping": False,
            "model_training_performed": False,
        }
        mismatches = {
            key: (expected, report.get(key))
            for key, expected in expected_provenance.items()
            if report.get(key) != expected
        }
        if mismatches or report.get("selected_candidate") is not None:
            raise ValueError(f"Unexpected scaler-report provenance: {mismatches}")

        channel_order = tuple(report.get("channel_order", ()))
        if channel_order != CHANNEL_CODES:
            raise ValueError(
                f"Scaler channel order {channel_order!r} does not match loader order {CHANNEL_CODES!r}"
            )
        entry = report.get("candidates", {}).get(candidate_id)
        if not isinstance(entry, dict) or entry.get("status") != "available":
            raise ValueError(f"Scaler candidate is absent or unavailable: {candidate_id!r}")
        raw_parameters = entry.get("parameters")
        if not isinstance(raw_parameters, dict) or set(raw_parameters) != set(channel_order):
            raise ValueError(f"Candidate {candidate_id!r} must define every loader channel")

        parameters: dict[str, ChannelScaler] = {}
        for code in channel_order:
            raw = raw_parameters[code]
            transform = raw.get("transform")
            if transform not in {"identity", "log1p", "signed_log1p"}:
                raise ValueError(f"Unsupported transform {transform!r} for channel {code}")
            center = float(raw["center"])
            scale = float(raw["scale"])
            if not math.isfinite(center) or not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid center/scale for candidate {candidate_id!r}, channel {code}")
            parameters[code] = ChannelScaler(transform, center, scale)

        return cls(
            candidate_id=candidate_id,
            channel_order=channel_order,
            parameters_by_channel=parameters,
            train_report_sha256=_sha256(report_path),
        )

    def _validate_layout(
        self,
        values: Sequence[float],
        channel_codes: Sequence[str],
        shape: tuple[int, int] | None = None,
    ) -> tuple[int, int]:
        codes = tuple(channel_codes)
        if codes != self.channel_order:
            raise ValueError(f"Channel order mismatch: got {codes!r}, expected {self.channel_order!r}")
        if shape is None:
            if len(values) % len(codes):
                raise ValueError("Flattened array length is not divisible by the channel count")
            shape = (len(values) // len(codes), len(codes))
        if len(shape) != 2 or shape[1] != len(codes) or shape[0] * shape[1] != len(values):
            raise ValueError(f"Array length {len(values)} does not match time-major shape {shape!r}")
        return int(shape[0]), int(shape[1])

    @staticmethod
    def _validate_mask(mask: Sequence[int], expected_length: int, field: str) -> None:
        if len(mask) != expected_length:
            raise ValueError(f"{field} length {len(mask)} does not match value length {expected_length}")
        if any(flag not in (0, 1) for flag in mask):
            raise ValueError(f"{field} must contain only 0 and 1")

    @staticmethod
    def _forward_transform(value: float, transform: str) -> float:
        if not math.isfinite(value):
            raise ValueError("A cell marked available contains a nonfinite raw value")
        if transform == "identity":
            return value
        if transform == "log1p":
            if value < 0:
                raise ValueError("log1p received a negative value; the train-fitted candidate is out of domain")
            return math.log1p(value)
        if transform == "signed_log1p":
            return math.copysign(math.log1p(abs(value)), value)
        raise ValueError(f"Unsupported transform: {transform!r}")

    @staticmethod
    def _inverse_transform(value: float, transform: str) -> float:
        if transform == "identity":
            return value
        if transform == "log1p":
            try:
                return math.expm1(value)
            except OverflowError as exc:
                raise ValueError("Inverse log1p prediction overflowed; no clipping was applied") from exc
        if transform == "signed_log1p":
            try:
                return math.copysign(math.expm1(abs(value)), value)
            except OverflowError as exc:
                raise ValueError("Inverse signed_log1p prediction overflowed; no clipping was applied") from exc
        raise ValueError(f"Unsupported transform: {transform!r}")

    def transform_visible_inputs(self, inputs: ModelInputs) -> ScaledModelInputs:
        """Transform only cells with input_mask=1; zero-fill all other inputs."""

        shape = self._validate_layout(inputs.values_raw, inputs.channel_codes, inputs.shape)
        cells = len(inputs.values_raw)
        masks = {
            "input_mask": inputs.input_mask,
            "artificial_mask": inputs.artificial_mask,
            "natural_missing_mask": inputs.natural_missing_mask,
            "quality_excluded_mask": inputs.quality_excluded_mask,
        }
        for name, mask in masks.items():
            self._validate_mask(mask, cells, name)
        if any(visible and artificial for visible, artificial in zip(inputs.input_mask, inputs.artificial_mask)):
            raise ValueError("A cell cannot be both visible to the model and artificially masked")
        if any(visible and excluded for visible, excluded in zip(inputs.input_mask, inputs.quality_excluded_mask)):
            raise ValueError("A quality-excluded cell cannot be visible to the model")

        scaled = array.array("d", [0.0]) * cells
        channel_count = len(self.channel_order)
        for flat_index, visible in enumerate(inputs.input_mask):
            if not visible:
                continue
            channel_code = self.channel_order[flat_index % channel_count]
            parameter = self.parameters_by_channel[channel_code]
            raw_value = float(inputs.values_raw[flat_index])
            transformed = self._forward_transform(raw_value, parameter.transform)
            scaled_value = (transformed - parameter.center) / parameter.scale
            if not math.isfinite(scaled_value):
                raise ValueError(f"Nonfinite scaled input at flat index {flat_index}, channel {channel_code}")
            scaled[flat_index] = scaled_value

        return ScaledModelInputs(
            shape=shape,
            channel_codes=self.channel_order,
            values_scaled=scaled,
            input_mask=bytes(inputs.input_mask),
            artificial_mask=bytes(inputs.artificial_mask),
            natural_missing_mask=bytes(inputs.natural_missing_mask),
            quality_excluded_mask=bytes(inputs.quality_excluded_mask),
        )

    def transform_loss_targets(self, example: MaskedExample) -> ScaledLossTargets:
        """Transform only blackout targets; never combine them with model inputs."""

        inputs = example.model_inputs
        raw_targets = example.loss_targets_raw
        loss_mask = example.loss_mask
        shape = self._validate_layout(raw_targets, inputs.channel_codes, inputs.shape)
        self._validate_layout(inputs.values_raw, inputs.channel_codes, inputs.shape)
        cells = len(raw_targets)
        if len(inputs.input_mask) != cells or len(inputs.artificial_mask) != cells:
            raise ValueError("Input/target mask lengths do not match target values")
        self._validate_mask(inputs.input_mask, cells, "input_mask")
        self._validate_mask(inputs.artificial_mask, cells, "artificial_mask")
        self._validate_mask(loss_mask, cells, "loss_mask")
        if bytes(inputs.artificial_mask) != bytes(loss_mask):
            raise ValueError("For this loader contract, artificial_mask and loss_mask must identify the same cells")

        scaled = array.array("d", [0.0]) * cells
        channel_count = len(self.channel_order)
        for flat_index, is_target in enumerate(loss_mask):
            if not is_target:
                continue
            if not inputs.artificial_mask[flat_index]:
                raise ValueError("A loss target is not marked artificial/blackout")
            if inputs.input_mask[flat_index]:
                raise ValueError("A loss target is also marked visible to the model")
            channel_code = self.channel_order[flat_index % channel_count]
            parameter = self.parameters_by_channel[channel_code]
            raw_value = float(raw_targets[flat_index])
            transformed = self._forward_transform(raw_value, parameter.transform)
            scaled_value = (transformed - parameter.center) / parameter.scale
            if not math.isfinite(scaled_value):
                raise ValueError(f"Nonfinite scaled target at flat index {flat_index}, channel {channel_code}")
            scaled[flat_index] = scaled_value

        return ScaledLossTargets(
            shape=shape,
            channel_codes=self.channel_order,
            values_scaled=scaled,
            loss_mask=bytes(loss_mask),
        )

    def inverse_predictions(
        self,
        values_scaled: Sequence[float],
        channel_codes: Sequence[str],
        *,
        include_mask: Sequence[int] | None = None,
    ) -> array.array:
        """Return predictions in raw units; excluded cells become zero placeholders.

        Pass ``loss_mask`` as ``include_mask`` when only scored blackout cells
        need inversion. With no include mask, every finite prediction is inverted.
        """

        self._validate_layout(values_scaled, channel_codes)
        if include_mask is not None:
            self._validate_mask(include_mask, len(values_scaled), "include_mask")
        channel_count = len(self.channel_order)
        raw = array.array("d", [0.0]) * len(values_scaled)
        for flat_index, scaled_value in enumerate(values_scaled):
            if include_mask is not None and not include_mask[flat_index]:
                continue
            scaled_value = float(scaled_value)
            if not math.isfinite(scaled_value):
                raise ValueError(f"Nonfinite scaled prediction at flat index {flat_index}")
            channel_code = self.channel_order[flat_index % channel_count]
            parameter = self.parameters_by_channel[channel_code]
            transformed = scaled_value * parameter.scale + parameter.center
            value = self._inverse_transform(transformed, parameter.transform)
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite inverse prediction at flat index {flat_index}, channel {channel_code}")
            raw[flat_index] = value
        return raw
