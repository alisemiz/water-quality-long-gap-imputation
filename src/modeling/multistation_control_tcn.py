"""Small deterministic, mask-conditioned temporal convolution control model."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


CONTROL_MODEL_ID = "mask_conditioned_residual_dilated_tcn_v1"
INPUT_PLANES = 25
OUTPUT_CHANNELS = 5
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


class DilatedResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, groups: int = 8) -> None:
        super().__init__()
        if channels % groups:
            raise ValueError(f"channels={channels} must be divisible by groups={groups}")
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)

    def forward(self, inputs: Tensor) -> Tensor:
        residual = inputs
        hidden = self.conv1(F.gelu(self.norm1(inputs)))
        hidden = self.conv2(F.gelu(self.norm2(hidden)))
        return residual + hidden


class MaskConditionedResidualDilatedTCN(nn.Module):
    """Fully convolutional point predictor with symmetric temporal context.

    The model expects five scaled value planes followed by four five-channel
    availability/mask planes, for 25 total input planes. It returns five
    scaled point-prediction planes. It receives no station ID or loss targets.
    """

    def __init__(
        self,
        *,
        base_channels: int = 32,
        groups: int = 8,
        dilations: tuple[int, ...] = DEFAULT_DILATIONS,
    ) -> None:
        super().__init__()
        if base_channels <= 0 or base_channels % groups:
            raise ValueError("base_channels must be positive and divisible by groups")
        if not dilations or any(dilation <= 0 for dilation in dilations):
            raise ValueError("dilations must be a nonempty sequence of positive integers")
        self.input_planes = INPUT_PLANES
        self.output_channels = OUTPUT_CHANNELS
        self.base_channels = base_channels
        self.groups = groups
        self.dilations = tuple(int(dilation) for dilation in dilations)
        self.input_projection = nn.Conv1d(INPUT_PLANES, base_channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            DilatedResidualBlock(base_channels, dilation, groups=groups)
            for dilation in self.dilations
        )
        self.output_norm = nn.GroupNorm(groups, base_channels)
        self.output_projection = nn.Conv1d(base_channels, OUTPUT_CHANNELS, kernel_size=1)

    @property
    def receptive_field_steps(self) -> int:
        # Each block has two kernel-3 convolutions with the same dilation.
        return 1 + sum(4 * dilation for dilation in self.dilations)

    def forward(self, model_inputs: Tensor) -> Tensor:
        if model_inputs.ndim != 3 or model_inputs.shape[1] != INPUT_PLANES:
            raise ValueError(
                f"Expected model inputs [batch, {INPUT_PLANES}, time], got {tuple(model_inputs.shape)}"
            )
        hidden = self.input_projection(model_inputs)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_projection(F.gelu(self.output_norm(hidden)))
