"""Conditional DDPM utilities for the multistation V1 gap-imputation task.

The public model forward accepts only the conditioning planes, a noise-corrupted
target state, and the diffusion timestep. Clean target values are consumed by
the separate training-loss helper to construct that corrupted state; they are
never passed as a forward argument. Inference sampling uses conditioning planes
only and derives its target mask from the artificial-mask planes.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


DIFFUSION_MODEL_ID = "mask_conditioned_residual_dilated_tcn_diffusion_v1"
CONTROL_MODEL_ID = "mask_conditioned_residual_dilated_tcn_v1"
CONDITION_PLANES = 25
CHANNELS = 5
INPUT_MASK_START = CHANNELS
ARTIFICIAL_MASK_START = 2 * CHANNELS
NATURAL_MISSING_MASK_START = 3 * CHANNELS
QUALITY_EXCLUDED_MASK_START = 4 * CHANNELS
DIFFUSION_INPUT_PLANES = CONDITION_PLANES + CHANNELS
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
DEFAULT_DIFFUSION_STEPS = 50


def _sinusoidal_timestep_embedding(timesteps: Tensor, embedding_dim: int) -> Tensor:
    if timesteps.ndim != 1:
        raise ValueError(f"Expected timesteps [batch], got {tuple(timesteps.shape)}")
    if embedding_dim <= 0:
        raise ValueError("Timestep embedding dimension must be positive")
    half_dim = embedding_dim // 2
    if half_dim == 0:
        return timesteps.to(dtype=torch.float32).unsqueeze(1)
    denominator = max(half_dim - 1, 1)
    frequencies = torch.exp(
        -math.log(10000.0)
        * torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
        / denominator
    )
    angles = timesteps.to(dtype=torch.float32).unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    if embedding.shape[1] < embedding_dim:
        embedding = F.pad(embedding, (0, embedding_dim - embedding.shape[1]))
    return embedding


class DiffusionConditionedResidualBlock(nn.Module):
    """Kernel-3 dilated residual block modulated by a diffusion-step embedding."""

    def __init__(
        self,
        channels: int,
        dilation: int,
        *,
        groups: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        if channels <= 0 or groups <= 0 or channels % groups:
            raise ValueError("channels must be positive and divisible by groups")
        if dilation <= 0:
            raise ValueError("dilation must be positive")
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.step_to_scale_shift = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embedding_dim, channels * 2),
        )

    def forward(self, inputs: Tensor, step_embedding: Tensor) -> Tensor:
        residual = inputs
        scale_shift = self.step_to_scale_shift(step_embedding)
        scale, shift = scale_shift.chunk(2, dim=1)
        hidden = self.norm1(inputs)
        hidden = hidden * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        hidden = self.conv1(F.gelu(hidden))
        hidden = self.conv2(F.gelu(self.norm2(hidden)))
        return residual + hidden


class MaskConditionedResidualDilatedDiffusion(nn.Module):
    """Epsilon-predicting temporal denoiser for mask-conditioned DDPM sampling.

    Conditioning channels follow the existing 25-plane convention. Five noisy
    target channels are appended internally before the first projection. The
    model receives no station identifier and has no API argument for clean
    target values or scoring targets.
    """

    def __init__(
        self,
        *,
        base_channels: int = 32,
        groups: int = 8,
        dilations: Sequence[int] = DEFAULT_DILATIONS,
        diffusion_steps: int = DEFAULT_DIFFUSION_STEPS,
        beta_start: float = 0.0001,
        beta_end: float = 0.5,
        timestep_embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        dilations = tuple(int(value) for value in dilations)
        if base_channels <= 0 or groups <= 0 or base_channels % groups:
            raise ValueError("base_channels must be positive and divisible by groups")
        if not dilations or any(value <= 0 for value in dilations):
            raise ValueError("dilations must be a nonempty sequence of positive integers")
        if diffusion_steps <= 1:
            raise ValueError("diffusion_steps must be greater than one")
        if not (0 < beta_start < beta_end < 1):
            raise ValueError("Require 0 < beta_start < beta_end < 1")
        if timestep_embedding_dim <= 0:
            raise ValueError("timestep_embedding_dim must be positive")

        # Match the official CSDI quadratic schedule: interpolate sqrt(beta),
        # then square the result. Buffers move with model.to(device) and are
        # included in state_dict checkpoints.
        beta = torch.linspace(
            math.sqrt(beta_start),
            math.sqrt(beta_end),
            diffusion_steps,
            dtype=torch.float32,
        ).square()
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float32), alpha_bar[:-1]])
        posterior_variance = beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

        self.register_buffer("betas", beta)
        self.register_buffer("alphas", alpha)
        self.register_buffer("alpha_bars", alpha_bar)
        self.register_buffer("alpha_bars_prev", alpha_bar_prev)
        self.register_buffer("posterior_variance", posterior_variance.clamp_min(0.0))

        self.condition_planes = CONDITION_PLANES
        self.target_channels = CHANNELS
        self.base_channels = int(base_channels)
        self.groups = int(groups)
        self.dilations = dilations
        self.diffusion_steps = int(diffusion_steps)
        self.timestep_embedding_dim = int(timestep_embedding_dim)

        self.timestep_mlp = nn.Sequential(
            nn.Linear(timestep_embedding_dim, timestep_embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(timestep_embedding_dim * 4, timestep_embedding_dim),
        )
        self.input_projection = nn.Conv1d(DIFFUSION_INPUT_PLANES, base_channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            DiffusionConditionedResidualBlock(
                base_channels,
                dilation,
                groups=groups,
                embedding_dim=timestep_embedding_dim,
            )
            for dilation in dilations
        )
        self.output_norm = nn.GroupNorm(groups, base_channels)
        self.output_projection = nn.Conv1d(base_channels, CHANNELS, kernel_size=1)

    @property
    def receptive_field_steps(self) -> int:
        # Each block has two kernel-3 convolutions with the same dilation.
        return 1 + sum(4 * dilation for dilation in self.dilations)

    def forward(self, conditioning_inputs: Tensor, noisy_target_state: Tensor, timesteps: Tensor) -> Tensor:
        if conditioning_inputs.ndim != 3 or conditioning_inputs.shape[1] != CONDITION_PLANES:
            raise ValueError(
                f"Expected condition [batch, {CONDITION_PLANES}, time], got {tuple(conditioning_inputs.shape)}"
            )
        expected_target_shape = (
            conditioning_inputs.shape[0],
            CHANNELS,
            conditioning_inputs.shape[2],
        )
        if tuple(noisy_target_state.shape) != expected_target_shape:
            raise ValueError(
                f"Expected noisy target state {expected_target_shape}, got {tuple(noisy_target_state.shape)}"
            )
        if tuple(timesteps.shape) != (conditioning_inputs.shape[0],):
            raise ValueError("timesteps must have one integer value per batch row")
        if timesteps.dtype not in (torch.int32, torch.int64):
            raise ValueError("timesteps must be an integer tensor")
        if conditioning_inputs.device != noisy_target_state.device or conditioning_inputs.device != timesteps.device:
            raise ValueError("Condition, noisy target state, and timesteps must be on one device")

        step_embedding = self.timestep_mlp(
            _sinusoidal_timestep_embedding(timesteps, self.timestep_embedding_dim)
        )
        hidden = self.input_projection(torch.cat([conditioning_inputs, noisy_target_state], dim=1))
        for block in self.blocks:
            hidden = block(hidden, step_embedding)
        return self.output_projection(F.gelu(self.output_norm(hidden)))

    def q_sample(
        self,
        clean_targets_scaled: Tensor,
        loss_mask: Tensor,
        timesteps: Tensor,
        *,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Create x_t and epsilon only on masked training-target cells."""

        if clean_targets_scaled.ndim != 3 or clean_targets_scaled.shape[1] != CHANNELS:
            raise ValueError("clean_targets_scaled must have shape [batch, 5, time]")
        if loss_mask.shape != clean_targets_scaled.shape:
            raise ValueError("loss_mask and clean_targets_scaled must have identical shapes")
        if timesteps.shape != (clean_targets_scaled.shape[0],):
            raise ValueError("timesteps must have one integer value per batch row")
        if clean_targets_scaled.device != loss_mask.device or clean_targets_scaled.device != timesteps.device:
            raise ValueError("Training targets, masks, and timesteps must be on one device")
        if not torch.all((loss_mask == 0) | (loss_mask == 1)).item():
            raise ValueError("loss_mask must contain only 0 and 1")
        if torch.any(timesteps < 0).item() or torch.any(timesteps >= self.diffusion_steps).item():
            raise ValueError("A sampled timestep is outside the configured diffusion schedule")
        if not torch.isfinite(clean_targets_scaled[loss_mask.bool()]).all().item():
            raise ValueError("A scaled target at a loss cell is nonfinite")

        mask = loss_mask.to(dtype=clean_targets_scaled.dtype)
        if noise is None:
            noise = torch.randn(
                clean_targets_scaled.shape,
                dtype=clean_targets_scaled.dtype,
                device=clean_targets_scaled.device,
                generator=generator,
            )
        elif noise.shape != clean_targets_scaled.shape:
            raise ValueError("noise must have the same shape as clean_targets_scaled")
        noise = noise.to(dtype=clean_targets_scaled.dtype) * mask

        alpha_bar_t = self.alpha_bars.index_select(0, timesteps).to(dtype=clean_targets_scaled.dtype)
        alpha_bar_t = alpha_bar_t.reshape(-1, 1, 1)
        noisy_target_state = (
            alpha_bar_t.sqrt() * clean_targets_scaled * mask
            + (1.0 - alpha_bar_t).clamp_min(0.0).sqrt() * noise
        )
        return noisy_target_state * mask, noise

    def training_loss(
        self,
        conditioning_inputs: Tensor,
        clean_targets_scaled: Tensor,
        loss_mask: Tensor,
        *,
        timesteps: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return target-masked epsilon MSE with example/channel balancing.

        The clean targets are used here to form x_t and the epsilon loss only.
        They are not forwarded into ``forward``.
        """

        if conditioning_inputs.shape[0] != clean_targets_scaled.shape[0]:
            raise ValueError("Condition and clean targets must have the same batch size")
        if conditioning_inputs.shape[2] != clean_targets_scaled.shape[2]:
            raise ValueError("Condition and clean targets must have the same time length")
        if conditioning_inputs.device != clean_targets_scaled.device:
            raise ValueError("Condition and targets must be on the same device")

        target_mask_from_condition = conditioning_inputs[
            :, ARTIFICIAL_MASK_START : ARTIFICIAL_MASK_START + CHANNELS, :
        ]
        if target_mask_from_condition.shape != loss_mask.shape:
            raise ValueError("Condition artificial mask and loss mask shapes differ")
        if not torch.equal(target_mask_from_condition.to(dtype=torch.bool), loss_mask.to(dtype=torch.bool)):
            raise ValueError("Training loss_mask must match the artificial-mask planes")

        if timesteps is None:
            timesteps = torch.randint(
                low=0,
                high=self.diffusion_steps,
                size=(clean_targets_scaled.shape[0],),
                device=clean_targets_scaled.device,
                generator=generator,
            )
        noise_state, noise_target = self.q_sample(
            clean_targets_scaled,
            loss_mask,
            timesteps,
            generator=generator,
        )
        noise_prediction = self.forward(conditioning_inputs, noise_state, timesteps)
        return masked_epsilon_mse(noise_prediction, noise_target, loss_mask)

    @torch.no_grad()
    def sample(
        self,
        conditioning_inputs: Tensor,
        *,
        num_samples: int = 100,
        sample_chunk_size: int = 1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Generate target-only DDPM draws using conditioning inputs only.

        Returns [batch, samples, 5, time]. Values outside the artificial-mask
        target positions are zero placeholders and must not be scored.
        """

        if conditioning_inputs.ndim != 3 or conditioning_inputs.shape[1] != CONDITION_PLANES:
            raise ValueError(
                f"Expected condition [batch, {CONDITION_PLANES}, time], got {tuple(conditioning_inputs.shape)}"
            )
        if num_samples <= 0 or sample_chunk_size <= 0:
            raise ValueError("num_samples and sample_chunk_size must be positive")
        target_mask = conditioning_inputs[
            :, ARTIFICIAL_MASK_START : ARTIFICIAL_MASK_START + CHANNELS, :
        ]
        if not torch.all((target_mask == 0) | (target_mask == 1)).item():
            raise ValueError("Artificial-mask planes must contain only 0 and 1")
        if not torch.isfinite(conditioning_inputs).all().item():
            raise ValueError("Conditioning inputs contain nonfinite values")

        batch_size, _, time_steps = conditioning_inputs.shape
        sample_chunks: list[Tensor] = []
        for start in range(0, num_samples, sample_chunk_size):
            current_chunk = min(sample_chunk_size, num_samples - start)
            expanded_condition = conditioning_inputs.repeat_interleave(current_chunk, dim=0)
            expanded_mask = target_mask.repeat_interleave(current_chunk, dim=0).to(
                dtype=conditioning_inputs.dtype
            )
            current = torch.randn(
                (batch_size * current_chunk, CHANNELS, time_steps),
                dtype=conditioning_inputs.dtype,
                device=conditioning_inputs.device,
                generator=generator,
            ) * expanded_mask

            for step in range(self.diffusion_steps - 1, -1, -1):
                timesteps = torch.full(
                    (batch_size * current_chunk,),
                    step,
                    dtype=torch.long,
                    device=conditioning_inputs.device,
                )
                epsilon = self.forward(expanded_condition, current, timesteps)
                beta_t = self.betas[step].to(dtype=current.dtype)
                alpha_t = self.alphas[step].to(dtype=current.dtype)
                alpha_bar_t = self.alpha_bars[step].to(dtype=current.dtype)
                mean = (current - beta_t / (1.0 - alpha_bar_t).sqrt() * epsilon) / alpha_t.sqrt()
                if step > 0:
                    variance = self.posterior_variance[step].to(dtype=current.dtype)
                    noise = torch.randn(
                        current.shape,
                        dtype=current.dtype,
                        device=current.device,
                        generator=generator,
                    )
                    current = mean + variance.sqrt() * noise
                else:
                    current = mean
                current = current * expanded_mask

            sample_chunks.append(current.reshape(batch_size, current_chunk, CHANNELS, time_steps))

        samples = torch.cat(sample_chunks, dim=1)
        if not torch.isfinite(samples).all().item():
            raise ValueError("Diffusion sampler produced a nonfinite value")
        return samples


def masked_epsilon_mse(predictions: Tensor, epsilon: Tensor, loss_mask: Tensor) -> Tensor:
    """Masked MSE averaged over time, then channels, examples, then batch."""

    if predictions.shape != epsilon.shape or predictions.shape != loss_mask.shape:
        raise ValueError("Predictions, epsilon targets, and loss_mask must have the same shape")
    if predictions.ndim != 3 or predictions.shape[1] != CHANNELS:
        raise ValueError("Expected tensors with shape [batch, 5, time]")
    if not torch.all((loss_mask == 0) | (loss_mask == 1)).item():
        raise ValueError("loss_mask must contain only 0 and 1")
    selected = loss_mask.to(dtype=torch.bool)
    if not selected.any().item():
        raise ValueError("Batch contains no loss targets")
    if not torch.isfinite(predictions).all().item():
        raise ValueError("A predicted epsilon value is nonfinite")
    if not torch.isfinite(epsilon[selected]).all().item():
        raise ValueError("A target epsilon at a loss cell is nonfinite")

    squared = torch.where(
        selected,
        (predictions - epsilon).square(),
        torch.zeros_like(predictions),
    )
    counts = loss_mask.sum(dim=2)
    channel_valid = counts > 0
    channel_means = squared.sum(dim=2) / counts.clamp_min(1.0)
    valid_channels_per_example = channel_valid.sum(dim=1)
    example_valid = valid_channels_per_example > 0
    per_example = (
        (channel_means * channel_valid.to(dtype=channel_means.dtype)).sum(dim=1)
        / valid_channels_per_example.clamp_min(1)
    )
    return per_example[example_valid].mean()

