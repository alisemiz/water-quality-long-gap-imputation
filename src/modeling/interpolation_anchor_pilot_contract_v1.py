"""Versioned residual coordinate/checkpoint bindings; no Torch dependency."""
from collections import Counter
from interpolation_anchor_reference_v1 import ANCHOR_POLICY_SHA256
from multistation_dataset import CHANNEL_CODES, parse_utc
from station_holdout_pilot_contract_v1 import validate_checkpoint_metadata as validate_original

PROTOCOL_REL='configs/modeling/interpolation_anchor_pilot_protocol_v1.json'
MODELS=('anchor_v','anchor_tcn')
MODEL_IDS={'anchor_v':'visible_interpolation_residual_v_diffusion_v1',
           'anchor_tcn':'visible_interpolation_residual_tcn_v1'}
COUNTERS=('target_channel_draws','two_boundary_draws','median_fallback_draws')

def checkpoint_binding(protocol_sha,run_identity_sha,fold,model,schedule_sha,scaler_sha,total_steps):
    if model not in MODELS:raise ValueError('Unknown anchored model')
    return {'checkpoint_contract_id':'interpolation_anchor_pilot_checkpoint_v1',
        'protocol_sha256':protocol_sha,'run_identity_sha256':run_identity_sha,
        'fold_identity':fold.identity(),'model':model,'semantic_model_id':MODEL_IDS[model],
        'prediction_type':'residual_v' if model=='anchor_v' else 'residual_point',
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'native_coordinates':'residual_scaled=(target_raw-anchor_raw)/fold_FIT_IQR',
        'public_prediction_coordinates':'absolute_scaled=anchor_scaled+native_residual_scaled',
        'schedule_sha256':schedule_sha,'scaler_report_sha256':scaler_sha,'total_steps':total_steps,
        'heldout_station_excluded_from_weight_lineage':True,'warm_start_from_old_checkpoint':False}

def validate_checkpoint_metadata(checkpoint,expected):
    validate_original(checkpoint,expected)
    counts=checkpoint.get('anchor_usage',{})
    if set(counts)!=set(COUNTERS) or any(type(v) is not int or v<0 for v in counts.values()):
        raise ValueError('Checkpoint anchor usage counts invalid')
    if counts['target_channel_draws']!=counts['two_boundary_draws']+counts['median_fallback_draws']:
        raise ValueError('Checkpoint anchor usage partition differs')

def boundary_prefix(base,fit,batches,expected_total):
    """Read eligible flags only; never access numeric blackout targets."""
    cache={};prefix=[dict.fromkeys(COUNTERS,0)]
    for batch in batches:
        counts=Counter(prefix[-1])
        for item in batch['examples']:
            meta=fit.metadata_at(item['view_index'])
            if any(meta[k]!=item[k] for k in ('source_dataset_index','station_id','example_id')):
                raise ValueError('Boundary schedule identity differs')
            sid=meta['station_id']
            if sid not in fit.fold.fit_station_ids:raise ValueError('Boundary probe outside FIT')
            index=item['source_dataset_index']
            if index not in cache:
                source_sid,record=base.examples[index]
                if source_sid!=sid:raise ValueError('Boundary source station differs')
                station=base.stations[sid]
                start=int((parse_utc(record['window_start_utc'])-station.grid_start_utc).total_seconds()//900)
                first=int((parse_utc(record['mask_start_utc'])-station.grid_start_utc).total_seconds()//900)
                last=first+record['masked_steps_per_channel'];end=start+record['window_steps']
                both=0
                for code in record['parameter_codes']:
                    flags=station.eligible_by_channel[CHANNEL_CODES.index(code)]
                    both+=int(any(flags[start:first]) and any(flags[last:end]))
                n=len(record['parameter_codes'])
                cache[index]={'target_channel_draws':n,'two_boundary_draws':both,'median_fallback_draws':n-both}
            counts.update(cache[index])
        prefix.append(dict(counts))
    if prefix[-1]!=expected_total:raise ValueError('Boundary totals differ from archived TRAIN feasibility audit')
    return prefix
