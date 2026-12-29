"""Residual candidates with shared frozen CSV/receipt verification primitives."""
from station_holdout_prediction_artifacts_v1 import (
    QUANTILES,KEYS,target_layout,linear_quantile,safe_example_id,sample_seed,
    commit_completed_run as _commit_completed_run,interpolate_visible,
    header as _header,verify_csv as _verify_csv,case_binding as _case_binding,
    verify_case as _verify_case,write_case as _write_case,assemble as _assemble)
from interpolation_anchor_pilot_contract_v1 import MODELS,MODEL_IDS
from interpolation_anchor_reference_v1 import ANCHOR_POLICY_SHA256
from station_holdout_development_v1 import atomic_json,read_json
from pathlib import Path
import re

PROTOCOL_REL='configs/modeling/interpolation_anchor_predictions_protocol_v1_1.json'

def alias(kind):
    if kind not in MODELS:raise ValueError('Unknown anchored prediction kind')
    return 'v' if kind=='anchor_v' else 'deterministic_tcn'

def header(kind):return _header(alias(kind))
def verify_csv(path,metas,kind):return _verify_csv(path,metas,alias(kind))

def case_binding(identity_sha,fold,kind,meta,checkpoint,selection_sha,scaler_sha):
    binding=_case_binding(identity_sha,fold,alias(kind),meta,checkpoint,selection_sha,scaler_sha)
    return {**binding,'model':kind,'semantic_model_id':MODEL_IDS[kind],
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'public_model_output_coordinates':'absolute_scaled_anchor_already_added',
        'csv_prediction_coordinates':'physical_absolute_center_added_once'}

def validate_binding(binding,kind):
    alias(kind)
    expected={'model':kind,'semantic_model_id':MODEL_IDS[kind],
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'public_model_output_coordinates':'absolute_scaled_anchor_already_added',
        'csv_prediction_coordinates':'physical_absolute_center_added_once'}
    if any(binding.get(k)!=v for k,v in expected.items()):raise ValueError('Case anchor/output semantic binding differs')

def validate_details(meta,kind,details):
    expected={'raw_draws_saved':False,'samples_per_example':100 if kind=='anchor_v' else None,
        'physical_inverse_checked':True,'linear_quantile_oracle_checked':kind=='anchor_v',
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,'raw_center_added_once':True,
        'public_model_output_coordinates':'absolute_scaled_anchor_already_added'}
    if any(details.get(k)!=v for k,v in expected.items()):raise ValueError('Case physical conversion/anchor audit differs')
    if not re.fullmatch('[0-9a-f]{64}',details.get('condition_sha256','')):raise ValueError('Missing condition tensor digest')
    draw=details.get('raw_target_draws_sha256')
    if (kind=='anchor_v' and (not isinstance(draw,str) or not re.fullmatch('[0-9a-f]{64}',draw))) or (kind=='anchor_tcn' and draw is not None):
        raise ValueError('Unexpected raw draw digest')
    bounds=details.get('boundaries_by_channel',{})
    if set(bounds)!=set(meta['parameter_codes']):raise ValueError('Boundary audit channels differ')
    both=sum(b.get('available') is True for b in bounds.values());total=len(bounds)
    expected_counts={'target_channel_draws':total,'two_boundary_draws':both,'median_fallback_draws':total-both}
    if details.get('anchor_usage')!=expected_counts:raise ValueError('Visible boundary and model anchor counts differ')

def verify_case(folder,binding,meta,kind):
    validate_binding(binding,kind)
    marker=_verify_case(folder,binding,meta,alias(kind))
    if marker is not None:validate_details(meta,kind,marker.get('details',{}))
    return marker

def write_case(folder,binding,meta,kind,rows,details):
    validate_binding(binding,kind);validate_details(meta,kind,details)
    return _write_case(folder,binding,meta,alias(kind),rows,details)

def assemble(folder,metas,kind,bindings,*,view_identity_sha,identity_sha,selection_sha,checkpoint):
    for meta in metas:
        validate_binding(bindings[meta['example_id']],kind)
        marker=read_json(Path(folder)/'cases'/safe_example_id(meta['example_id'])/'complete.json')
        validate_details(meta,kind,marker.get('details',{}))
    manifest=_assemble(folder,metas,alias(kind),bindings,view_identity_sha=view_identity_sha,
        identity_sha=identity_sha,selection_sha=selection_sha,checkpoint=checkpoint)
    manifest.update({'model':kind,'semantic_model_id':MODEL_IDS[kind],
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,'csv_prediction_coordinates':'physical_absolute',
        'public_model_anchor_added_once':True})
    # Keep the generic receipt contract supported by the frozen heldout view.
    atomic_json(Path(folder)/'prediction_manifest.json',manifest)
    return manifest

def commit_completed_run(output,completion,report):
    path=Path(output)/'report.json'
    if path.exists():
        previous=read_json(path)
        for key in ('anchor_policy_sha256','old_absolute_or_interpolation_predictions_regenerated','conversion_smoke_passed'):
            if previous.get(key)!=report.get(key):raise ValueError('Completed anchor report semantic gates differ')
    return _commit_completed_run(output,completion,report)
