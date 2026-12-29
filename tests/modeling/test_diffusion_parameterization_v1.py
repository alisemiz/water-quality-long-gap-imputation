import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/modeling'))
from diffusion_parameterization_math_v1 import epsilon_from_native, native_target, x0_from_native


class ParameterizationMathTests(unittest.TestCase):
    def test_oracle_roundtrip_at_every_original_diffusion_step(self):
        rng, bar = random.Random(54), 1.0
        for step in range(50):
            beta = (math.sqrt(.0001) + (math.sqrt(.5) - math.sqrt(.0001)) * step / 49) ** 2
            bar *= 1 - beta
            a, b = math.sqrt(bar), math.sqrt(1 - bar)
            for _ in range(20):
                clean, noise = rng.uniform(-8, 8), rng.gauss(0, 1)
                state = a * clean + b * noise
                for kind in ('epsilon', 'v'):
                    target = native_target(clean, noise, a, b, kind)
                    self.assertAlmostEqual(epsilon_from_native(state, target, a, b, kind), noise, places=12)
                    self.assertAlmostEqual(x0_from_native(state, target, a, b, kind), clean, places=11)

    def test_v_x0_error_sensitivity_is_bounded(self):
        a, b, error = .0058, math.sqrt(1 - .0058 ** 2), .1
        self.assertLess(abs(x0_from_native(0, error, a, b, 'v')), error)
        self.assertGreater(abs(x0_from_native(0, error, a, b, 'epsilon')), 17)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch unavailable locally; GPU profile executes these checks in Colab')
class TorchIntegrationTests(unittest.TestCase):
    def test_inherited_epsilon_sampler_and_loss_match_original(self):
        from multistation_conditional_diffusion import MaskConditionedResidualDilatedDiffusion
        from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
        old = MaskConditionedResidualDilatedDiffusion(base_channels=8, groups=2, dilations=(1,), diffusion_steps=4)
        new = ParameterizedDiffusion(prediction_type='epsilon', base_channels=8, groups=2, dilations=(1,), diffusion_steps=4)
        new.load_state_dict(old.state_dict())
        condition = torch.zeros(1, 25, 12)
        condition[:, 10:15, 3:6] = 1
        mask = condition[:, 10:15]
        clean = torch.randn(1, 5, 12) * mask
        t = torch.tensor([3])
        args = (condition, clean, mask)
        one = old.training_loss(*args, timesteps=t, generator=torch.Generator().manual_seed(8))
        two = new.training_loss(*args, timesteps=t, generator=torch.Generator().manual_seed(8))
        self.assertTrue(torch.equal(one, two))
        old.eval(); new.eval()
        self.assertTrue(torch.equal(old.sample(condition, num_samples=2, sample_chunk_size=2, generator=torch.Generator().manual_seed(7)),
                                    new.sample(condition, num_samples=2, sample_chunk_size=2, generator=torch.Generator().manual_seed(7))))


if __name__ == '__main__': unittest.main()
