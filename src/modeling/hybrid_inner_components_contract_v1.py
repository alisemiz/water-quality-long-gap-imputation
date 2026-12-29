"""Three-station component lineage, target guards and metadata-only boundaries."""
from collections import Counter
from multistation_dataset import CHANNEL_CODES,parse_utc
from station_holdout_development_v1 import digest_json
from interpolation_anchor_reference_v1 import ANCHOR_POLICY_SHA256

PROTOCOL_REL='configs/modeling/hybrid_inner_components_protocol_v1.json'
PREP_REL='data/interim/modeling/reports/hybrid_nested_preparation_v1'
MODELS=('anchor_v','anchor_tcn','absolute_v','absolute_tcn')
COUNTERS=('target_channel_draws','two_boundary_draws','median_fallback_draws')

def binding_for(protocol_sha,identity_sha,view,kind,entry):
    if kind not in MODELS:raise ValueError('Unknown inner component')
    return {'checkpoint_contract_id':'hybrid_fit3_component_checkpoint_v1','protocol_sha256':protocol_sha,
        'run_identity_sha256':identity_sha,'fit_view_identity':view.identity(),
        'pool_id':view.pool_id,'model':kind,'total_steps':2000,
        'prediction_type':'residual_v' if kind=='anchor_v' else 'absolute_v' if kind=='absolute_v' else 'residual_point' if kind=='anchor_tcn' else 'absolute_point',
        'public_prediction_coordinates':'absolute_scaled','anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'schedule_sha256':entry['schedule_sha256'],'scaler_report_sha256':entry['scaler_sha256'],
        'initialization_seed':entry['initialization_seed'],'noise_seed':entry['noise_seed'],
        'warm_start_from_old_checkpoint':False,'both_excluded_stations_absent_from_weight_lineage':True}

def validate_checkpoint(checkpoint,binding,*,batches,prefix):
    if any(checkpoint.get(k)!=v for k,v in binding.items()):raise ValueError('Inner checkpoint binding differs')
    step=checkpoint.get('step')
    if type(step) is not int or not 0<step<=binding['total_steps']:raise ValueError('Inner checkpoint step differs')
    expected=dict(Counter(e['station_id'] for b in batches[:step] for e in b['examples']))
    if checkpoint.get('seen_station_counts')!=expected or sum(expected.values())!=2*step or set(expected)-set(binding['fit_view_identity']['fit_station_ids']):
        raise ValueError('Inner checkpoint station exposure differs')
    if checkpoint.get('visible_boundary_usage')!=prefix[step]:raise ValueError('Inner boundary counts differ')
    if checkpoint.get('excluded_station_target_views_opened')!=0:raise ValueError('Inner checkpoint opened excluded targets')

class Fit3TargetGate:
    """Only the current three-station pool may request synthetic loss targets."""
    def __init__(self,base,original):self.base,self.original,self.allowed,self.calls=base,original,frozenset(),0
    def select(self,view):
        if view.base is not self.base or view.role!='hybrid_fit3':raise PermissionError('Wrong inner target pool')
        self.allowed=frozenset(view.source_indices)
    def seal(self):self.allowed=frozenset()
    def __call__(self,index):
        if type(index) is not int or index not in self.allowed:raise PermissionError('Excluded/unselected inner target')
        self.calls+=1
        return self.original(index)

def boundary_prefix(view,batches):
    """Eligible flags only; no numeric hidden values or synthetic target views."""
    cache={};prefix=[dict.fromkeys(COUNTERS,0)]
    for batch in batches:
        counts=Counter(prefix[-1])
        for item in batch['examples']:
            meta=view.metadata_at(item['view_index']);sid=meta['station_id'];source=item['source_dataset_index']
            if sid not in view.station_ids or any(meta[k]!=item[k] for k in ('station_id','example_id','source_dataset_index')):
                raise ValueError('Inner boundary schedule crossed FIT3')
            if source not in cache:
                station=view.base.stations[sid]
                start=int((parse_utc(meta['window_start_utc'])-station.grid_start_utc).total_seconds()//900)
                first=int((parse_utc(meta['mask_start_utc'])-station.grid_start_utc).total_seconds()//900)
                end=start+meta['window_steps'];last=first+meta['masked_steps_per_channel']
                n=len(meta['parameter_codes']);both=0
                for code in meta['parameter_codes']:
                    flags=station.eligible_by_channel[CHANNEL_CODES.index(code)]
                    both+=int(any(flags[start:first]) and any(flags[last:end]))
                cache[source]={'target_channel_draws':n,'two_boundary_draws':both,'median_fallback_draws':n-both}
            counts.update(cache[source])
        prefix.append(dict(counts))
    return prefix
