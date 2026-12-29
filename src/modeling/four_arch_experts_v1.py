"""Two genuinely new experts: patch-BiGRU and patch-Transformer, visible-only."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from interpolation_anchored_models_v1 import visible_anchor, validate_condition

NEW_MODELS = ('anchor_bigru', 'anchor_patch_transformer')
FOUR_FAMILIES = ('anchored_tcn', 'conditional_v_diffusion', 'bidirectional_gru', 'patch_transformer')


class AnchoredPatchExpert(nn.Module):
    public_prediction_coordinates = 'absolute_scaled'

    def __init__(self, kind, *, patch_size=16, width=64, gru_hidden=32, transformer_layers=2, heads=4):
        super().__init__()
        if kind not in NEW_MODELS or patch_size < 1 or width % 2 or width % heads:
            raise ValueError('Invalid distinct expert configuration')
        self.kind, self.patch_size, self.width = kind, patch_size, width
        self.tokenize = nn.Conv1d(25, width, patch_size, stride=patch_size)
        if kind == 'anchor_bigru':
            self.encoder = nn.GRU(width, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
            encoded_width = 2 * gru_hidden
        else:
            layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=2 * width,
                dropout=0., batch_first=True, norm_first=True, activation='gelu')
            self.encoder = nn.TransformerEncoder(layer, transformer_layers, enable_nested_tensor=False)
            # Encoder clones must receive separate random matrix initializations.
            for block in self.encoder.layers:
                for value in block.parameters():
                    if value.ndim > 1: nn.init.xavier_uniform_(value)
            encoded_width = width
        self.decode = nn.Linear(encoded_width, 5 * patch_size)

    def residual(self, condition):
        length = condition.shape[-1]; padding = (-length) % self.patch_size
        tokens = self.tokenize(F.pad(condition, (0, padding))).transpose(1, 2)
        position = torch.arange(tokens.shape[1], device=tokens.device, dtype=tokens.dtype).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, self.width, 2, device=tokens.device, dtype=tokens.dtype) * (-math.log(10000.) / self.width))
        positional = torch.empty(tokens.shape[1], self.width, device=tokens.device, dtype=tokens.dtype)
        positional[:, 0::2] = torch.sin(position * frequency); positional[:, 1::2] = torch.cos(position * frequency)
        tokens = tokens + positional.unsqueeze(0)
        encoded = self.encoder(tokens)
        if self.kind == 'anchor_bigru': encoded = encoded[0]
        decoded = self.decode(encoded).reshape(condition.shape[0], tokens.shape[1], 5, self.patch_size)
        return decoded.permute(0, 2, 1, 3).reshape(condition.shape[0], 5, -1)[..., :length]

    def forward(self, condition):
        validate_condition(condition)
        return visible_anchor(condition).values + self.residual(condition)


def make_expert(kind, settings):
    return AnchoredPatchExpert(kind, **settings)


def run_contract_checks(torch_module, settings, lengths):
    """Executed in Colab before any real data targets/optimizer steps."""
    from multistation_torch_data import masked_huber_loss
    from train_interpolation_anchor_pilot_v1 import checkpoint_codec_smoke
    checkpoint_codec_smoke(torch_module)
    device = torch_module.device('cuda:0'); records = []
    for kind in NEW_MODELS:
        for length in sorted(set((37, *lengths))):
            torch_module.manual_seed(191); model = make_expert(kind, settings).to(device)
            condition = torch_module.zeros(2, 25, length, device=device)
            condition[:, 5:10] = 1.; condition[:, :5] = .2
            first, last = length // 3, 2 * length // 3
            condition[:, 5:10, first:last] = 0.; condition[:, :5, first:last] = 0.
            condition[:, 10:15, first:last] = 1.; mask = condition[:, 10:15]
            prediction = model(condition)
            if prediction.shape != (2, 5, length) or not torch_module.isfinite(prediction).all():
                raise AssertionError('Expert full-length/finite output failed')
            loss = masked_huber_loss(prediction, .6 * mask, mask); loss.backward()
            if not all(p.grad is not None and torch_module.isfinite(p.grad).all() for p in model.parameters()):
                raise AssertionError('Expert finite backward failed')
            poisoned = condition.detach().clone(); poisoned[:, :5, first:last] = 987654.
            try: model(poisoned)
            except ValueError: pass
            else: raise AssertionError('Hidden numeric condition was accepted')
            with torch_module.no_grad():
                model.decode.weight.zero_(); model.decode.bias.zero_()
                if not torch_module.equal(model(condition), visible_anchor(condition).values):
                    raise AssertionError('Zero residual did not add anchor exactly once')
            records.append({'model': kind, 'length': length, 'parameter_count': sum(p.numel() for p in model.parameters()),
                'shape_finite_backward_hidden_value_rejection_anchor_once': True})
            del model, prediction, loss, condition, poisoned, mask
            torch_module.cuda.empty_cache()
    return {'status': 'passed_four_arch_new_experts_runtime_v1', 'records': records,
        'linear_optimizer_resume_codec_passed': True, 'real_target_views': 0, 'real_optimizer_steps': 0}
