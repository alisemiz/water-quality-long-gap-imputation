"""Standard-library oracle for a target-free, robust-IQR-scaled anchor."""
from __future__ import annotations
import array
import math
from station_holdout_development_v1 import digest_json
from multistation_dataset import CHANNEL_CODES

ANCHOR_POLICY={
    'policy_id':'visible_linear_else_fit_median_v1',
    'input_contract':'25 scaled visible/mask planes, canonical five-channel order',
    'boundary_rule':'nearest same-channel input_mask=1 strictly outside the artificial block inside window',
    'gap_contract':'at most one contiguous artificial block per channel',
    'two_boundary_anchor':'linear in 15-minute grid index, in scaled coordinates',
    'missing_either_boundary_anchor_scaled':0.0,
    'fallback_interpretation':'median of this fold four FIT stations under identity robust-IQR scaler',
    'outside_artificial_mask':0.0,
    'blackout_target_values_used':False,
    'right_boundary_use':'retrospective imputation',
    'tensor_dtype':'float32, consistent with frozen model condition; not byte-identical to float64 raw interpolation'
}
ANCHOR_POLICY_SHA256=digest_json(ANCHOR_POLICY)

def anchor_reference(values_scaled,input_mask,artificial_mask,shape):
    """Time-major flat single example; hidden values are never inspected."""
    time,channels=shape
    if channels!=5 or time<=0 or any(len(x)!=time*5 for x in (values_scaled,input_mask,artificial_mask)):
        raise ValueError('Unexpected anchor layout')
    if any(v not in (0,1) for mask in (input_mask,artificial_mask) for v in mask):
        raise ValueError('Anchor masks must be binary')
    if any(v and a for v,a in zip(input_mask,artificial_mask)):raise ValueError('Visible/artificial masks overlap')
    if any(not math.isfinite(values_scaled[i]) for i,v in enumerate(input_mask) if v):raise ValueError('Nonfinite visible value')
    anchor=array.array('d',[0.0])*(time*5)
    details={}
    for c,code in enumerate(CHANNEL_CODES):
        target=[t for t in range(time) if artificial_mask[t*5+c]]
        if not target:continue
        first,last=target[0],target[-1]
        if target!=list(range(first,last+1)):raise ValueError('Artificial block must be contiguous per channel')
        left=next((t for t in range(first-1,-1,-1) if input_mask[t*5+c]),None)
        right=next((t for t in range(last+1,time) if input_mask[t*5+c]),None)
        both=left is not None and right is not None
        details[code]={'both_boundaries':both,'fallback':not both,'left':left,'right':right}
        if both:
            y0,y1=values_scaled[left*5+c],values_scaled[right*5+c]
            for t in target:anchor[t*5+c]=y0+(y1-y0)*(t-left)/(right-left)
    return anchor,details

def physical_residual_decode(anchor_scaled,residual_scaled,center,scale):
    if not all(math.isfinite(v) for v in (anchor_scaled,residual_scaled,center,scale)) or scale<=0:
        raise ValueError('Invalid physical residual decode')
    return center+scale*(anchor_scaled+residual_scaled)
