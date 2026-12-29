"""Target-free prediction layout, interpolation and resumable CSV receipts."""
from __future__ import annotations
import csv
import hashlib
import math
import re
import shutil
from datetime import timedelta
from pathlib import Path

from multistation_dataset import CHANNEL_CODES, parse_utc
from station_holdout_development_v1 import atomic_json, digest_json, read_json, sha256

PROTOCOL_REL = 'configs/modeling/station_holdout_predictions_protocol_v1.json'
QUANTILES = ('q05','q25','q50','q75','q95')
KEYS = ('station_id','example_id','timestamp_utc','parameter_code')


def sample_seed(fold_id,example_id):
    return int.from_bytes(hashlib.sha256(f'pilot_sample_v1|20261212|{fold_id}|{example_id}'.encode()).digest()[:8],'big') % 2**63


def safe_example_id(example_id):
    if not re.fullmatch('[A-Za-z0-9_-]+',example_id): raise ValueError('Unsafe example ID')
    return example_id


def target_layout(meta,inputs=None):
    """Return canonical row keys and input flat indices; no target view."""
    count=int(meta['masked_steps_per_channel'])
    start=parse_utc(meta['mask_start_utc'])
    codes=[code for code in CHANNEL_CODES if code in meta['parameter_codes']]
    if count<=0 or len(codes)!=len(meta['parameter_codes']) or not codes:
        raise ValueError('Invalid mask duration/channel layout')
    offset=0
    if inputs is not None:
        seconds=(start-parse_utc(meta['window_start_utc'])).total_seconds()
        offset=int(seconds//900)
        if seconds%900 or offset<0 or offset+count>inputs.shape[0] or inputs.shape!=(meta['window_steps'],5) or tuple(inputs.channel_codes)!=CHANNEL_CODES:
            raise ValueError('Mask grid/window/channel alignment differs')
    rows=[]
    for step in range(count):
        stamp=(start+timedelta(minutes=15*step)).isoformat(timespec='seconds').replace('+00:00','Z')
        for code in codes:
            channel=CHANNEL_CODES.index(code)
            rows.append(((meta['station_id'],meta['example_id'],stamp,code),(offset+step)*5+channel))
    if inputs is not None:
        expected={index for _,index in rows}
        if expected!={i for i,flag in enumerate(inputs.artificial_mask) if flag}:
            raise ValueError('Artificial mask differs from metadata target indices')
        if any(inputs.input_mask[i] or not math.isnan(inputs.values_raw[i]) for i in expected):
            raise ValueError('Blackout value entered visible raw inputs')
    return rows


def interpolate_visible(inputs,meta):
    layout=target_layout(meta,inputs)
    start=int((parse_utc(meta['mask_start_utc'])-parse_utc(meta['window_start_utc'])).total_seconds()//900)
    end=start+meta['masked_steps_per_channel']
    boundaries={}
    for code in CHANNEL_CODES:
        if code not in meta['parameter_codes']: continue
        channel=CHANNEL_CODES.index(code)
        left=next((t for t in range(start-1,-1,-1) if inputs.input_mask[t*5+channel]),None)
        right=next((t for t in range(end,inputs.shape[0]) if inputs.input_mask[t*5+channel]),None)
        available=left is not None and right is not None
        data={'available':available,'left_window_step':left,'right_window_step':right,
              'left_value_raw':float(inputs.values_raw[left*5+channel]) if left is not None else None,
              'right_value_raw':float(inputs.values_raw[right*5+channel]) if right is not None else None}
        if any(v is not None and not math.isfinite(v) for v in (data['left_value_raw'],data['right_value_raw'])):
            raise ValueError('Nonfinite visible interpolation boundary')
        boundaries[code]=data
    values=[]
    for key,index in layout:
        boundary=boundaries[key[3]]
        if not boundary['available']: values.append(None);continue
        time=index//5
        fraction=(time-boundary['left_window_step'])/(boundary['right_window_step']-boundary['left_window_step'])
        values.append(boundary['left_value_raw']+fraction*(boundary['right_value_raw']-boundary['left_value_raw']))
    return layout,values,boundaries


def header(kind):
    return [*KEYS,*(QUANTILES if kind in ('epsilon','v') else ('prediction','available') if kind=='interpolation' else ('prediction',))]


def verify_csv(path,metas,kind):
    if kind not in ('epsilon','v','deterministic_tcn','interpolation'): raise ValueError('Unknown prediction kind')
    ids=[m['example_id'] for m in metas]
    if ids!=sorted(set(ids)): raise ValueError('Expected unique sorted prediction example IDs')
    expected=iter(key for meta in metas for key,_ in target_layout(meta))
    count,available=0,0
    support={}
    with Path(path).open(encoding='utf-8',newline='') as handle:
        reader=csv.DictReader(handle)
        if reader.fieldnames!=header(kind): raise ValueError('Prediction CSV schema differs')
        for row in reader:
            if None in row or any(v is None for v in row.values()): raise ValueError('Malformed prediction CSV row')
            key=tuple(row[k] for k in KEYS)
            if next(expected,None)!=key: raise ValueError('Prediction CSV missing/duplicate/reordered target key')
            if kind=='interpolation':
                if row['available'] not in ('0','1'): raise ValueError('Interpolation availability flag differs')
                flag=row['available']=='1'
                pair=(row['example_id'],row['parameter_code'])
                if pair in support and support[pair]!=flag: raise ValueError('Partial interpolation channel availability')
                support[pair]=flag
                if flag:
                    if not math.isfinite(float(row['prediction'])): raise ValueError('Nonfinite interpolation')
                elif row['prediction']!='': raise ValueError('Unavailable interpolation may not contain fallback values')
            else:
                values=[float(row[c]) for c in QUANTILES] if kind in ('epsilon','v') else [float(row['prediction'])]
                if not all(math.isfinite(v) for v in values) or values!=sorted(values):
                    raise ValueError('Nonfinite prediction/nonmonotone quantiles')
                flag=True
            count+=1;available+=int(flag)
    if next(expected,None) is not None: raise ValueError('Prediction CSV incomplete')
    return {'row_count':count,'available_row_count':available,
            'available_example_channel_count':sum(support.values()) if kind=='interpolation' else None,
            'unavailable_example_channel_count':sum(not v for v in support.values()) if kind=='interpolation' else None}


def case_binding(identity_sha,fold,kind,meta,checkpoint,selection_sha,scaler_sha):
    return {'generation_identity_sha256':identity_sha,'fold_id':fold,'model':kind,'example_id':safe_example_id(meta['example_id']),
        'example_metadata_sha256':digest_json(meta),'checkpoint_sha256':checkpoint.get('checkpoint_sha256'),
        'model_state_sha256':checkpoint.get('model_state_sha256'),'selection_sha256':selection_sha,
        'scaler_report_sha256':scaler_sha,'sampling_seed':sample_seed(fold,meta['example_id']) if kind in ('epsilon','v') else None}


def verify_case(folder,binding,meta,kind):
    folder=Path(folder)
    if not (folder/'complete.json').exists(): return None
    marker=read_json(folder/'complete.json')
    if marker.get('status')!='completed_target_free_case_v1' or marker.get('binding')!=binding:
        raise ValueError('Saved prediction belongs to another case/run/checkpoint')
    if sha256(folder/'predictions.csv')!=marker['prediction_csv_sha256']:
        raise ValueError('Saved case CSV bytes changed')
    checked=verify_csv(folder/'predictions.csv',[meta],kind)
    if marker['csv_checks']!=checked: raise ValueError('Saved case row/support counts differ')
    if marker.get('heldout_targets_accessed') is not False: raise ValueError('Saved case target gate differs')
    return marker


def write_case(folder,binding,meta,kind,rows,details):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'predictions.csv';temporary=folder/'predictions.csv.tmp'
    with temporary.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle,lineterminator='\n');writer.writerow(header(kind));writer.writerows(rows)
    checked=verify_csv(temporary,[meta],kind)
    temporary.replace(path)
    marker={'status':'completed_target_free_case_v1','binding':binding,'prediction_csv_sha256':sha256(path),
        'csv_checks':checked,'details':details,'heldout_targets_accessed':False}
    atomic_json(folder/'complete.json',marker)
    return marker


def assemble(folder,metas,kind,bindings,*,view_identity_sha,identity_sha,selection_sha,checkpoint):
    folder=Path(folder)
    path=folder/'predictions.csv';temporary=folder/'predictions.csv.tmp'
    first_header=None
    with temporary.open('wb') as output:
        for meta in metas:
            case=folder/'cases'/safe_example_id(meta['example_id'])
            if verify_case(case,bindings[meta['example_id']],meta,kind) is None:
                raise ValueError('Cannot complete a fold with missing prediction cases')
            with (case/'predictions.csv').open('rb') as source:
                line=source.readline()
                if first_header is None:first_header=line;output.write(line)
                elif line!=first_header:raise ValueError('Case CSV header bytes differ')
                shutil.copyfileobj(source,output)
    checked=verify_csv(temporary,metas,kind);temporary.replace(path)
    learned=kind!='interpolation'
    manifest={'contract_id':'station_holdout_target_free_predictions_v1' if learned else 'station_holdout_target_free_interpolation_v1',
        'status':'completed_target_free_predictions','view_identity_sha256':view_identity_sha,
        'generation_identity_sha256':identity_sha,'example_ids':[m['example_id'] for m in metas],
        'prediction_csv':'predictions.csv','prediction_csv_sha256':sha256(path),
        'prediction_columns':list(QUANTILES) if kind in ('epsilon','v') else ['prediction'] if learned else ['prediction','available'],
        'prediction_row_count':checked['row_count'],'csv_checks':checked,'selection_sha256':selection_sha,
        'checkpoint_sha256':checkpoint.get('checkpoint_sha256'),'model_state_sha256':checkpoint.get('model_state_sha256'),
        'heldout_targets_accessed':False}
    atomic_json(folder/'prediction_manifest.json',manifest)
    return manifest


def linear_quantile(values,p):
    values=sorted(values)
    if not values or not 0<=p<=1:raise ValueError('Invalid quantile input')
    rank=(len(values)-1)*p;lower=int(math.floor(rank));upper=int(math.ceil(rank))
    return values[lower]+(values[upper]-values[lower])*(rank-lower)


def commit_completed_run(output,completion,report):
    """A repeated verification may not rewrite an already published result."""
    output=Path(output)
    path=output/'completion.json'
    if path.exists():
        if read_json(path)!=completion:raise ValueError('Completed prediction artifacts changed; do not overwrite a completed run')
    else:atomic_json(path,completion)
    report={**report,'completion_manifest_sha256':sha256(path)}
    target=output/'report.json'
    if target.exists():
        previous=read_json(target)
        for key in ('status','identity_sha256','generation_protocol_sha256','training_report_sha256',
                    'completion_manifest_sha256','selected_example_count','learned_prediction_case_count',
                    'interpolation_case_count','terminal_checkpoint_bytes_verified','learned_prediction_row_count',
                    'optimizer_steps','model_weights_updated','heldout_targets_accessed','validation_used','final_test_used',
                    'candidate_quality_evaluated','environment','retained_diffusion_draw_count','raw_draws_saved','report'):
            if previous.get(key)!=report.get(key):raise ValueError('Completed prediction report identity/gates differ')
        previous_artifacts=[{k:v for k,v in a.items() if k not in ('resumed_case_count','fresh_case_count')} for a in previous.get('artifacts',[])]
        if previous_artifacts!=completion.get('artifacts',[]):raise ValueError('Completed report artifact list differs')
        return previous
    atomic_json(target,report)
    return report
