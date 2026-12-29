"""Fresh-weight epsilon/v candidates using the immutable original DDPM sampler.

forward() always returns epsilon for the inherited sampler. predict_native()
exposes the actual network output used by the chosen training objective.
No original checkpoint is loaded, and the original module is not edited.
"""
import torch

from diffusion_parameterization_math_v1 import epsilon_from_native, native_target, x0_from_native
from multistation_conditional_diffusion import MaskConditionedResidualDilatedDiffusion, masked_epsilon_mse


class ParameterizedDiffusion(MaskConditionedResidualDilatedDiffusion):
    def __init__(self, *, prediction_type, **kwargs):
        if prediction_type not in ('epsilon', 'v'):
            raise ValueError('prediction_type must be epsilon or v')
        super().__init__(**kwargs)
        self.prediction_type = prediction_type

    def coefficients(self, timesteps, dtype):
        bar = self.alpha_bars.index_select(0, timesteps).to(dtype=dtype).reshape(-1, 1, 1)
        return bar.sqrt(), (1.0 - bar).sqrt()

    def predict_native(self, conditioning_inputs, noisy_target_state, timesteps):
        return super().forward(conditioning_inputs, noisy_target_state, timesteps)

    def forward(self, conditioning_inputs, noisy_target_state, timesteps):
        prediction = self.predict_native(conditioning_inputs, noisy_target_state, timesteps)
        a, b = self.coefficients(timesteps, noisy_target_state.dtype)
        return epsilon_from_native(noisy_target_state, prediction, a, b, self.prediction_type)

    def reconstruct_x0(self, noisy_target_state, native_prediction, timesteps):
        a, b = self.coefficients(timesteps, noisy_target_state.dtype)
        return x0_from_native(noisy_target_state, native_prediction, a, b, self.prediction_type)

    def training_loss(self, conditioning_inputs, clean_targets_scaled, loss_mask, *, timesteps=None, generator=None):
        if conditioning_inputs.ndim != 3 or conditioning_inputs.shape[1] != 25:
            raise ValueError('Expected conditioning [batch,25,time]')
        if conditioning_inputs.shape[0] != clean_targets_scaled.shape[0] or conditioning_inputs.shape[2] != clean_targets_scaled.shape[2]:
            raise ValueError('Condition/target batch or time differs')
        if conditioning_inputs.device != clean_targets_scaled.device:
            raise ValueError('Condition and targets must be on the same device')
        if not torch.isfinite(conditioning_inputs).all().item():
            raise ValueError('Nonfinite conditioning input')
        if not torch.equal(conditioning_inputs[:, 10:15], loss_mask.to(dtype=conditioning_inputs.dtype)):
            raise ValueError('Training target mask differs from artificial-mask planes')
        if timesteps is None:
            timesteps = torch.randint(0, self.diffusion_steps, (clean_targets_scaled.shape[0],),
                                      device=clean_targets_scaled.device, generator=generator)
        state, noise = self.q_sample(clean_targets_scaled, loss_mask, timesteps, generator=generator)
        prediction = self.predict_native(conditioning_inputs, state, timesteps)
        a, b = self.coefficients(timesteps, state.dtype)
        target = native_target(clean_targets_scaled, noise, a, b, self.prediction_type)
        return masked_epsilon_mse(prediction, target, loss_mask)
