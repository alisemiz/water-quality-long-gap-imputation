"""Frozen physical-unit pilot metrics and equal example/stratum/station means."""
from __future__ import annotations
import csv,math
from collections import defaultdict
from multistation_dataset import CHANNEL_CODES,parse_utc
from station_holdout_prediction_artifacts_v1 import KEYS,QUANTILES,header as original_header,target_layout

MODELS=('epsilon','v','deterministic_tcn','anchor_v','anchor_tcn','interpolation')

def header(kind):
    if kind in ('anchor_v','anchor_tcn'):
        from interpolation_anchor_prediction_artifacts_v1_1 import header as anchored_header
        return anchored_header(kind)
    if kind not in MODELS:raise ValueError('Unknown score model')
    return original_header(kind)
METRICS=('nmae','signed_bias_iqr','wis','coverage50','coverage90','width50_iqr','width90_iqr')
RAW_METRICS=('mae_raw','signed_bias_raw','wis_raw')

def average(values):
    values=[v for v in values if v is not None]
    return math.fsum(values)/len(values) if values else None

def interval_score(y,lower,upper,alpha):
    if not 0<alpha<1 or lower>upper:raise ValueError('Invalid central interval')
    return upper-lower+(2/alpha*(lower-y) if y<lower else 2/alpha*(y-upper) if y>upper else 0.0)

def cell_metrics(y,point,scale,quantiles=None):
    if not all(math.isfinite(x) for x in (y,point,scale)) or scale<=0:raise ValueError('Nonfinite value or nonpositive FIT IQR')
    error=point-y
    result={'nmae':abs(error)/scale,'signed_bias_iqr':error/scale,'mae_raw':abs(error),'signed_bias_raw':error,
        'wis':None,'wis_raw':None,'coverage50':None,'coverage90':None,'width50_iqr':None,'width90_iqr':None}
    if quantiles is not None:
        if len(quantiles)!=5 or not all(math.isfinite(q) for q in quantiles) or list(quantiles)!=sorted(quantiles) or point!=quantiles[2]:
            raise ValueError('Invalid physical quantiles/median')
        q05,q25,_,q75,q95=quantiles
        wis=(.5*abs(error)+.25*interval_score(y,q25,q75,.5)+.05*interval_score(y,q05,q95,.1))/2.5
        result.update(wis=wis/scale,wis_raw=wis,coverage50=float(q25<=y<=q75),coverage90=float(q05<=y<=q95),
                      width50_iqr=(q75-q25)/scale,width90_iqr=(q95-q05)/scale)
    if not all(v is None or math.isfinite(v) for v in result.values()):raise ValueError('Nonfinite score; no clipping')
    return result

def score_csv(path,metas,truths,kind,normalizers,fold_id):
    """Consume CSV in canonical key order; cache each blackout target view once."""
    rows=[]
    with open(path,encoding='utf-8',newline='') as handle:
        reader=csv.DictReader(handle)
        if reader.fieldnames!=header(kind):raise ValueError('Scoring CSV schema differs')
        for meta in metas:
            target,mask=truths[meta['example_id']]
            offset_seconds=(parse_utc(meta['mask_start_utc'])-parse_utc(meta['window_start_utc'])).total_seconds()
            offset=int(offset_seconds//900)
            if offset_seconds%900 or offset<0:raise ValueError('Scoring target offset differs')
            layout=[(key,index+offset*5) for key,index in target_layout(meta)]
            if len(target)!=meta['window_steps']*5 or len(mask)!=len(target) or {i for _,i in layout}!={i for i,v in enumerate(mask) if v}:
                raise ValueError('Loss mask does not exactly cover selected metadata target cells')
            values={c:{name:[] for name in (*METRICS,*RAW_METRICS)} for c in meta['parameter_codes']}
            scored={c:0 for c in meta['parameter_codes']}
            for key,index in layout:
                row=next(reader,None)
                if row is None or None in row or tuple(row[k] for k in KEYS)!=key:raise ValueError('Scoring prediction key differs')
                truth=float(target[index])
                if not mask[index] or not math.isfinite(truth):raise ValueError('Ineligible/nonfinite score target')
                code=key[3]
                if kind=='interpolation' and row['available']=='0':
                    if row['prediction']!='':raise ValueError('Unavailable interpolation cannot have a fallback')
                    continue
                if kind=='interpolation' and row['available']!='1':raise ValueError('Invalid interpolation support')
                quantiles=[float(row[q]) for q in QUANTILES] if kind in ('epsilon','v','anchor_v') else None
                point=quantiles[2] if quantiles else float(row['prediction'])
                metric=cell_metrics(truth,point,normalizers[code],quantiles)
                for name,value in metric.items():
                    if value is not None:values[code][name].append(value)
                scored[code]+=1
            for code in CHANNEL_CODES:
                if code not in meta['parameter_codes']:continue
                expected=meta['masked_steps_per_channel']
                if scored[code] not in (0,expected):raise ValueError('Partial example/channel scoring is forbidden')
                if kind!='interpolation' and scored[code]!=expected:raise ValueError('Learned prediction lacks targets')
                rows.append({'fold_id':fold_id,'model':kind,'station_id':meta['station_id'],'example_id':meta['example_id'],
                    'window_family':meta['window_family'],'pattern_id':meta['pattern_id'],
                    'masked_steps_per_channel':expected,'parameter_code':code,'selected_target_cell_count':expected,
                    'scored_target_cell_count':scored[code],'available':scored[code]>0,'fit_iqr_raw':normalizers[code],
                    **{name:average(items) for name,items in values[code].items()}})
        if next(reader,None) is not None:raise ValueError('Scoring CSV has extra rows')
    return rows

def make_strata(examples):
    grouped=defaultdict(list)
    fields=('fold_id','model','window_family','pattern_id','masked_steps_per_channel','parameter_code')
    for row in examples:grouped[tuple(row[k] for k in fields)].append(row)
    result=[]
    for key,group in sorted(grouped.items()):
        available=[r for r in group if r['available']]
        result.append({**dict(zip(fields,key)),'selected_example_channel_count':len(group),
            'scored_example_channel_count':len(available),'selected_target_cell_count':sum(r['selected_target_cell_count'] for r in group),
            'scored_target_cell_count':sum(r['scored_target_cell_count'] for r in group),
            **{metric:average(r[metric] for r in available) for metric in (*METRICS,*RAW_METRICS)}})
    return result

def fold_means(strata):
    grouped=defaultdict(list)
    for row in strata:grouped[(row['fold_id'],row['model'])].append(row)
    return [{'fold_id':fold,'model':kind,'selected_stratum_count':len(rows),
             'scored_stratum_count':sum(r['nmae'] is not None for r in rows),
             'scored_example_channel_count':sum(r['scored_example_channel_count'] for r in rows),
             'scored_target_cell_count':sum(r['scored_target_cell_count'] for r in rows),
             **{metric:average(r[metric] for r in rows) for metric in METRICS}}
            for (fold,kind),rows in sorted(grouped.items())]

def station_macro(fold_rows,fold_ids):
    result=[]
    for kind in MODELS:
        rows=[r for r in fold_rows if r['model']==kind and r['fold_id'] in fold_ids]
        complete=len(rows)==len(fold_ids) and bool(rows) and all(r['nmae'] is not None for r in rows)
        result.append({'model':kind,'station_count_requested':len(fold_ids),'station_count_with_point_support':sum(r['nmae'] is not None for r in rows),
            'complete_station_support':complete,
            'supported_strata_by_fold':{r['fold_id']:r['scored_stratum_count'] for r in rows},
            **{metric:average(r[metric] for r in rows) if complete and all(r[metric] is not None for r in rows) else None for metric in METRICS}})
    return result

def grouped_core(strata,core_ids,dimensions):
    keys=sorted({tuple(r[d] for d in dimensions) for r in strata if r['fold_id'] in core_ids})
    result=[]
    for key in keys:
        selected=[r for r in strata if r['fold_id'] in core_ids and tuple(r[d] for d in dimensions)==key]
        for row in station_macro(fold_means(selected),core_ids):result.append({**dict(zip(dimensions,key)),**row})
    return result

def build_summary(examples,fold_specs):
    strata=make_strata(examples);folds=fold_means(strata)
    core=[f['fold_id'] for f in fold_specs if f['fold_identity']['reporting_group']=='primary_core']
    supplemental=[f['fold_id'] for f in fold_specs if f['fold_identity']['reporting_group']=='supplemental_partial_channel']
    support={(r['fold_id'],r['example_id'],r['parameter_code']) for r in examples if r['model']=='interpolation' and r['available']}
    paired=[r for r in examples if (r['fold_id'],r['example_id'],r['parameter_code']) in support]
    paired_strata=make_strata(paired);paired_folds=fold_means(paired_strata)
    paired_core=station_macro(paired_folds,core)
    index={(r['fold_id'],r['model']):r for r in paired_folds}
    contrasts=[]
    for kind in MODELS[:-1]:
        per_fold=[]
        for fold in (*core,*supplemental):
            model=index.get((fold,kind));reference=index.get((fold,'interpolation'))
            difference=model['nmae']-reference['nmae'] if model and reference and model['nmae'] is not None and reference['nmae'] is not None else None
            per_fold.append({'fold_id':fold,'nmae_model_minus_interpolation':difference,
                'common_example_channel_count':reference['scored_example_channel_count'] if reference else 0})
        core_values=[r['nmae_model_minus_interpolation'] for r in per_fold if r['fold_id'] in core]
        contrasts.append({'model':kind,'primary_core_mean_nmae_difference':average(core_values) if len(core_values)==len(core) and all(v is not None for v in core_values) else None,
            'folds':per_fold,'confidence_interval':None,'interpretation':'descriptive paired common-support contrast; no bootstrap/CI'})
    return {'primary_core_station_macro':station_macro(folds,core),'supplemental_partial_channel_station_macro':station_macro(folds,supplemental),
        'fold_metrics':folds,'core_by_family':grouped_core(strata,core,('window_family',)),
        'core_by_channel':grouped_core(strata,core,('parameter_code',)),
        'core_by_family_channel':grouped_core(strata,core,('window_family','parameter_code')),
        'common_support_core_station_macro':paired_core,'common_support_point_contrasts':contrasts,
        'stratum_count_total':len(strata),'example_channel_score_count':len(examples),
        'interpolation_available_example_channel_count':len(support),
        'aggregation':'target cells within example/channel -> equal available examples within stratum -> equal supported strata within fold -> equal four core folds; Bad River separate',
        'confidence_intervals_computed':False,'automatic_model_selection_performed':False},strata
