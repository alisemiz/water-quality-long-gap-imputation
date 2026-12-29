"""Explicit three-station FIT pools; original four-station APIs stay immutable."""
import copy,hashlib,math,random
from pathlib import Path
from multistation_dataset import CHANNEL_CODES,MaskedExample
from multistation_scaling import ChannelScaler,MultistationScaler
from station_holdout_development_v1 import read_json,sha256,digest_json
from fit_train_scaler_candidates import quantile

PLAN_REL='configs/modeling/hybrid_station_disjoint_development_plan_v1.json'
PROTOCOL_REL='configs/modeling/hybrid_nested_preparation_protocol_v1.json'

class Fit3View:
    role='hybrid_fit3'
    def __init__(self,base,station_ids,pool_id,source_identity):
        fit=tuple(sorted(station_ids))
        if base.role!='train' or len(base.stations)!=5 or len(fit)!=3 or len(set(fit))!=3 or not set(fit)<set(base.stations):
            raise PermissionError('Nested FIT requires exactly three of the five frozen TRAIN stations')
        self.base,self.station_ids,self.pool_id,self.source_identity=base,fit,pool_id,source_identity
        self.source_indices=tuple(i for i,(sid,record) in enumerate(base.examples) if sid in fit)
        if not self.source_indices:raise ValueError('Empty nested FIT pool')
    def __len__(self):return len(self.source_indices)
    def source_index(self,index):
        if type(index) is not int or not 0<=index<len(self):raise IndexError('Nested FIT index outside pool')
        source=self.source_indices[index]
        if self.base.examples[source][0] not in self.station_ids:raise PermissionError('Nested FIT station crossing')
        return source
    def metadata_at(self,index):
        source=self.source_index(index);sid,record=self.base.examples[source]
        return {**copy.deepcopy(record),'station_id':sid,'source_dataset_index':source,
                'hybrid_pool_id':self.pool_id,'hybrid_role':self.role}
    def identity(self):
        return {'contract_id':'hybrid_fit3_view_v1','pool_id':self.pool_id,'role':self.role,
            'fit_station_ids':list(self.station_ids),'excluded_station_ids':sorted(set(self.base.stations)-set(self.station_ids)),
            'source_identity':self.source_identity,'example_count':len(self),
            'source_csv_sha256_by_fit_station':{s:self.base.stations[s].source_csv_sha256 for s in self.station_ids}}
    @property
    def identity_sha256(self):return digest_json(self.identity())
    def model_inputs_at(self,index):return self.base.model_inputs_at(self.source_index(index))
    def __getitem__(self,index):
        ex=self.base[self.source_index(index)]
        return MaskedExample(self.metadata_at(index),ex.model_inputs,ex.loss_targets_raw,ex.loss_mask)
    def eligible_counts(self):
        return {sid:{code:sum(self.base.stations[sid].eligible_by_channel[c]) for c,code in enumerate(CHANNEL_CODES)}
                for sid in self.station_ids}

def nested_pools(base,plan,source_identity):
    if base.role!='train' or len(base.stations)!=5 or not plan['final_pipeline_can_have_multiple_models']:
        raise ValueError('Nested hybrid plan/source differs')
    pools={};assignments=[];stations=set(base.stations)
    for outer in plan['outer_splits']:
        fit=set(outer['outer_fit_station_ids']);held=outer['outer_heldout_station_id']
        if len(fit)!=4 or held in fit or fit|{held}!=stations:raise ValueError('Outer station split differs')
        if len(outer['inner_splits'])!=4 or {i['inner_heldout_station_id'] for i in outer['inner_splits']}!=fit:
            raise ValueError('Inner station split grid differs')
        for inner in outer['inner_splits']:
            three=tuple(sorted(inner['fit_station_ids']));iv=inner['inner_heldout_station_id']
            if len(three)!=3 or len(set(three))!=3 or held in three or iv in three or set(three)|{iv}!=fit:
                raise ValueError('Nested fit/scoring stations are not disjoint')
            pool_id='fit3_'+digest_json({'station_ids':three,'source_identity':source_identity})[:16]
            if pool_id not in pools:pools[pool_id]=Fit3View(base,three,pool_id,source_identity)
            assignments.append({'outer_id':outer['outer_id'],'inner_id':inner['inner_id'],'pool_id':pool_id,
                'fit_station_ids':list(three),'inner_heldout_station_id':iv,'outer_heldout_station_id':held})
    if len(assignments)!=20 or len(pools)!=10 or any(sum(a['pool_id']==pid for a in assignments)!=2 for pid in pools):
        raise ValueError('Expected 20 nested assignments and 10 reusable unique FIT triples')
    return pools,assignments

def new_evaluation_selection(base,excluded,*,seed=20261210,cap=2):
    """Metadata-only TRAIN masks; new IDs remain exploratory development."""
    grouped={}
    for index,(sid,record) in enumerate(base.examples):
        key=(sid,record['window_family'],record['pattern_id'],record['masked_steps_per_channel'])
        grouped.setdefault(key,[]).append((index,record))
    result={}
    for sid in sorted(base.stations):
        groups=[];chosen=[]
        for key,original_pool in sorted(grouped.items()):
            if key[0]!=sid:continue
            pool=[pair for pair in original_pool if pair[0] not in excluded]
            order=lambda pair:hashlib.sha256(f'hybrid_nested_eval_v1|{seed}|{sid}|{pair[1]["example_id"]}'.encode()).hexdigest()
            selected=sorted(pool,key=order)[:cap]
            groups.append({'window_family':key[1],'pattern_id':key[2],'masked_steps_per_channel':key[3],
                'original_available_mask_count':len(original_pool),
                'available_mask_count_after_exclusions':len(pool),'selected_count':len(selected),
                'support_status':'complete' if len(selected)==cap else 'reduced' if selected else 'unavailable_after_id_exclusions'})
            for index,record in selected:
                chosen.append({'source_dataset_index':index,'station_id':sid,**{k:record[k] for k in
                    ('example_id','window_family','pattern_id','masked_steps_per_channel','parameter_codes',
                     'window_steps','mask_start_utc','window_start_utc')}})
        result[sid]={'contract_id':'hybrid_nested_station_selection_v1','source_role':'train','station_id':sid,
            'selection_seed':seed,'masks_per_supported_stratum':cap,'stratum_count':len(groups),
            'supported_stratum_count':sum(g['selected_count']>0 for g in groups),
            'example_count':len(chosen),'strata':groups,'examples':sorted(chosen,key=lambda e:e['example_id']),
            'selection_uses_numeric_targets':False,'prior_scored_and_fit_diagnostic_mask_ids_excluded':True,
            'selection_role':'inner_oof_development_only','original_outer_630_mask_frame_unchanged':True,
            'new_mask_ids_are_not_new_independent_test_stations':True}
    expected={'USGS-01632900':126,'USGS-02035000':126,'USGS-02054750':124,'USGS-04027000':126,'USGS-05543010':126}
    if len(result)!=5 or {sid:r['example_count'] for sid,r in result.items()}!=expected or any(r['stratum_count']!=63 for r in result.values()):
        raise ValueError('Expected 628 new inner masks with explicit one-stratum Roanoke support loss')
    return result

def fit3_schedule(view,*,steps=2000,batch_size=2,seed=20261210):
    if view.role!='hybrid_fit3':raise PermissionError('Nested schedule requires explicit FIT3 role')
    grouped={}
    for i in range(len(view)):
        m=view.metadata_at(i);key=(m['window_family'],m['station_id'],m['pattern_id'],m['masked_steps_per_channel'])
        grouped.setdefault(key,[]).append(i)
    rng=random.Random(seed);families=[]
    while len(families)<steps:
        cycle=['short','medium','long'];rng.shuffle(cycle);families.extend(cycle)
    batches=[]
    for pos,family in enumerate(families[:steps]):
        examples=[]
        for unused in range(batch_size):
            sid=rng.choice(sorted({k[1] for k in grouped if k[0]==family}))
            pattern=rng.choice(sorted({k[2] for k in grouped if k[:2]==(family,sid)}))
            duration=rng.choice(sorted({k[3] for k in grouped if k[:3]==(family,sid,pattern)}))
            index=rng.choice(grouped[(family,sid,pattern,duration)]);m=view.metadata_at(index)
            examples.append({'view_index':index,**{k:m[k] for k in ('source_dataset_index','station_id','example_id')}})
        batches.append({'batch_index':pos,'window_family':family,'examples':examples})
    return {'contract_id':'hybrid_fit3_candidate_schedule_v1','pool_id':view.pool_id,
        'fit_view_identity_sha256':view.identity_sha256,'role':view.role,'batch_size':batch_size,'seed':seed,
        'candidate_optimizer_step_count':steps,'model_training_execution_frozen':False,'batches':batches}

def fit_robust3(view,*,progress=None):
    if view.role!='hybrid_fit3' or len(view.station_ids)!=3:raise PermissionError('Scaler fitting must be restricted to FIT3')
    counts={};stats={};params={}
    for c,code in enumerate(CHANNEL_CODES):
        values=[];by_station={}
        for sid in view.station_ids:
            station=view.base.stations[sid];n=0
            for value,eligible in zip(station.targets_by_channel[c],station.eligible_by_channel[c]):
                if not eligible:continue
                if not math.isfinite(value):raise ValueError('Nonfinite eligible FIT3 observation')
                values.append(float(value));n+=1
            by_station[sid]=n
        if not values:raise ValueError('No eligible FIT3 channel support')
        values.sort();q1=quantile(values,.25);median=quantile(values,.5);q3=quantile(values,.75);iqr=q3-q1
        if not math.isfinite(iqr) or iqr<=0:raise ValueError('FIT3 IQR is nonpositive; stop rather than alter scaling')
        stats[code]={'n':len(values),'min':values[0],'q1':q1,'median':median,'q3':q3,'iqr':iqr,'max':values[-1]}
        params[code]={'transform':'identity','center':median,'scale':iqr};counts[code]=by_station
        if progress:progress(code,len(values))
        del values
    return {'contract_id':'hybrid_fit3_robust_scaler_v1','status':'fit_for_candidate_development_only',
        'pool_id':view.pool_id,'fit_view_identity':view.identity(),'fit_view_identity_sha256':view.identity_sha256,
        'fit_station_ids':list(view.station_ids),'excluded_station_ids':sorted(set(view.base.stations)-set(view.station_ids)),
        'channel_order':list(CHANNEL_CODES),'candidate_id':'robust_iqr_global_pooled',
        'parameters':params,'pooled_fit_statistics':stats,'eligible_fit_counts_by_channel_station':counts,
        'metric_normalizer_iqr_by_channel':{code:stats[code]['iqr'] for code in CHANNEL_CODES},
        'fit_scope':'Unique eligible CSV cells of exactly these three FIT stations; never repeated mask windows.',
        'clipping':False,'excluded_station_values_used_for_fit':False,'model_training_performed':False,
        'global_validation_used':False,'final_test_used':False}

class Fit3Scaler:
    """New role-bound scaler; original four-station FoldScaler stays unchanged."""
    def __init__(self,scaler,view):self.scaler,self.view=scaler,view
    @classmethod
    def from_report(cls,path,view,expected_sha):
        if sha256(path)!=expected_sha or view.role!='hybrid_fit3':raise ValueError('FIT3 scaler hash/role differs')
        report=read_json(path)
        if report['contract_id']!='hybrid_fit3_robust_scaler_v1' or report['fit_view_identity']!=view.identity() or report['fit_station_ids']!=list(view.station_ids) or report['excluded_station_ids']!=sorted(set(view.base.stations)-set(view.station_ids)) or report['fit_view_identity_sha256']!=view.identity_sha256 or report['pool_id']!=view.pool_id:
            raise ValueError('FIT3 scaler provenance differs')
        if report['excluded_station_values_used_for_fit'] or report['clipping'] or report['global_validation_used'] or report['final_test_used'] or report['model_training_performed']:
            raise ValueError('FIT3 scaler leaked or changed transformation')
        if report['channel_order']!=list(CHANNEL_CODES) or report['candidate_id']!='robust_iqr_global_pooled' or set(report['parameters'])!=set(CHANNEL_CODES):
            raise ValueError('FIT3 channel/scaler candidate differs')
        expected=view.eligible_counts()
        if {s:{code:report['eligible_fit_counts_by_channel_station'][code][s] for code in CHANNEL_CODES} for s in view.station_ids}!=expected:
            raise ValueError('FIT3 eligible counts differ')
        for code in CHANNEL_CODES:
            stats=report['pooled_fit_statistics'][code];param=report['parameters'][code]
            if (set(report['eligible_fit_counts_by_channel_station'][code])!=set(view.station_ids)
                or stats['n']!=sum(expected[s][code] for s in view.station_ids)
                or param!={'transform':'identity','center':stats['median'],'scale':stats['iqr']}
                or report['metric_normalizer_iqr_by_channel'][code]!=stats['iqr']
                or not all(math.isfinite(stats[k]) for k in ('min','q1','median','q3','max','iqr'))
                or not stats['min']<=stats['q1']<=stats['median']<=stats['q3']<=stats['max']
                or stats['iqr']<=0 or stats['q3']-stats['q1']!=stats['iqr']):
                raise ValueError('FIT3 scaler statistics/parameters differ')
        params={code:ChannelScaler(**raw) for code,raw in report['parameters'].items()}
        return cls(MultistationScaler('robust_iqr_global_pooled',CHANNEL_CODES,params,expected_sha),view)
    @property
    def parameters_by_channel(self):return self.scaler.parameters_by_channel
    def transform_visible_inputs(self,inputs):return self.scaler.transform_visible_inputs(inputs)
    def inverse_predictions(self,*args,**kwargs):return self.scaler.inverse_predictions(*args,**kwargs)
    def transform_loss_targets(self,example):
        m=example.metadata
        if m.get('hybrid_role')!='hybrid_fit3' or m.get('hybrid_pool_id')!=self.view.pool_id or m.get('station_id') not in self.view.station_ids:
            raise PermissionError('FIT3 scaler may transform only its own pool targets')
        return self.scaler.transform_loss_targets(example)
