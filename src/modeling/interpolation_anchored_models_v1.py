"""Visible-only anchor and fresh residual-v/point candidates.

Diffusion forward predicts epsilon for a noisy RESIDUAL state. sample() and
point forward return ABSOLUTE scaled predictions, anchor added exactly once.
"""
from dataclasses import dataclass
import torch
from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
from multistation_control_tcn import MaskConditionedResidualDilatedTCN
from interpolation_anchor_reference_v1 import ANCHOR_POLICY_SHA256
from interpolation_anchor_pilot_contract_v1 import MODEL_IDS

@dataclass(frozen=True)
class AnchorResult:
    values: torch.Tensor
    target_channels: torch.Tensor
    both_boundaries: torch.Tensor
    fallback: torch.Tensor

    def counts(self):
        return {'target_channel_draws':int(self.target_channels.sum().item()),
                'two_boundary_draws':int(self.both_boundaries.sum().item()),
                'median_fallback_draws':int(self.fallback.sum().item())}

def validate_condition(condition):
    if condition.ndim!=3 or condition.shape[1]!=25 or condition.shape[2]<1 or not condition.is_floating_point():
        raise ValueError('Expected floating condition [batch,25,time]')
    if not torch.isfinite(condition).all().item():raise ValueError('Nonfinite condition')
    masks=condition[:,5:]
    if not torch.all((masks==0)|(masks==1)).item():raise ValueError('Condition masks must be binary')
    visible=condition[:,5:10].bool();artificial=condition[:,10:15].bool()
    natural=condition[:,15:20].bool();quality=condition[:,20:25].bool()
    if torch.any(visible&(artificial|natural|quality)).item() or torch.any(artificial&(natural|quality)).item() or torch.any(natural&quality).item():
        raise ValueError('Condition availability masks overlap')
    if torch.any(condition[:,:5].masked_select(~visible)!=0).item():
        raise ValueError('Hidden value plane must be zero before a model entry point')

@torch.no_grad()
def visible_anchor(condition,*,strict=True):
    """Compute one anchor per target cell; no clean/loss target argument exists.

    strict=False is the operator oracle path: nonvisible poisoned values are
    ignored. Public model training/sampling/point entry points use strict=True.
    """
    if strict:validate_condition(condition)
    elif condition.ndim!=3 or condition.shape[1]!=25:raise ValueError('Unexpected anchor condition layout')
    visible=condition[:,5:10].bool();mask=condition[:,10:15].bool()
    time=condition.shape[2]
    grid=torch.arange(time,device=condition.device,dtype=torch.long).reshape(1,1,time)
    has_target=mask.any(dim=2)
    first=torch.where(mask,grid,time).amin(dim=2)
    last=torch.where(mask,grid,-1).amax(dim=2)
    expected_length=torch.where(has_target,last-first+1,torch.zeros_like(first))
    if not torch.equal(mask.sum(dim=2),expected_length):raise ValueError('Artificial target block is noncontiguous')
    left=torch.where(visible&(grid<first.unsqueeze(-1)),grid,-1).amax(dim=2)
    right=torch.where(visible&(grid>last.unsqueeze(-1)),grid,time).amin(dim=2)
    both=has_target&(left>=0)&(right<time)
    values=torch.where(visible,condition[:,:5],torch.zeros_like(condition[:,:5]))
    if not torch.isfinite(values).all().item():raise ValueError('Nonfinite visible anchor boundary')
    y0=values.gather(2,left.clamp(0,time-1).unsqueeze(-1))
    y1=values.gather(2,right.clamp(0,time-1).unsqueeze(-1))
    fraction=(grid.to(condition.dtype)-left.unsqueeze(-1).to(condition.dtype))/(right-left).clamp_min(1).unsqueeze(-1).to(condition.dtype)
    line=y0+(y1-y0)*fraction
    anchor=torch.where(mask&both.unsqueeze(-1),line,torch.zeros_like(line))
    if not torch.isfinite(anchor).all().item():raise ValueError('Nonfinite scaled anchor; no clipping applied')
    return AnchorResult(anchor,has_target,both,has_target&~both)

class InterpolationAnchoredVDiffusion(ParameterizedDiffusion):
    semantic_model_id=MODEL_IDS['anchor_v']
    anchor_policy_sha256=ANCHOR_POLICY_SHA256

    def __init__(self,**kwargs):
        super().__init__(prediction_type='v',**kwargs)

    def training_loss_with_anchor(self,condition,clean_absolute_scaled,loss_mask,*,timesteps=None,generator=None):
        result=visible_anchor(condition)
        expected=condition[:,10:15]
        if clean_absolute_scaled.shape!=expected.shape or loss_mask.shape!=expected.shape:
            raise ValueError('Residual clean target/mask shape differs')
        if clean_absolute_scaled.device!=condition.device or loss_mask.device!=condition.device or clean_absolute_scaled.dtype!=condition.dtype:
            raise ValueError('Residual clean target dtype/device differs')
        if not torch.equal(expected,loss_mask.to(condition.dtype)):raise ValueError('Residual loss mask differs from condition')
        clean=torch.where(loss_mask.bool(),clean_absolute_scaled,torch.zeros_like(clean_absolute_scaled))
        residual=clean-result.values
        loss=super().training_loss(condition,residual,loss_mask,timesteps=timesteps,generator=generator)
        return loss,result

    def training_loss(self,condition,clean_absolute_scaled,loss_mask,*,timesteps=None,generator=None):
        return self.training_loss_with_anchor(condition,clean_absolute_scaled,loss_mask,timesteps=timesteps,generator=generator)[0]

    @torch.no_grad()
    def sample(self,condition,*,num_samples=100,sample_chunk_size=1,generator=None):
        anchor=visible_anchor(condition).values
        residual=super().sample(condition,num_samples=num_samples,sample_chunk_size=sample_chunk_size,generator=generator)
        return residual+anchor.unsqueeze(1)

class InterpolationAnchoredTCN(MaskConditionedResidualDilatedTCN):
    semantic_model_id=MODEL_IDS['anchor_tcn']
    anchor_policy_sha256=ANCHOR_POLICY_SHA256

    def predict_with_anchor(self,condition):
        result=visible_anchor(condition)
        return super().forward(condition)+result.values,result

    def forward(self,condition):
        return self.predict_with_anchor(condition)[0]
