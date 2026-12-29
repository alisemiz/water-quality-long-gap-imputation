"""Frozen four-member inference for explicitly queried natural gaps; no fitting or scoring."""
import argparse
import array
import csv
import hashlib
import json
import math
from datetime import datetime,timedelta,timezone
from pathlib import Path

CODES=('00010','00095','00300','00400','63680')
MODELS=('anchor_tcn','anchor_v','anchor_bigru','anchor_patch_transformer')


def sha256(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):d.update(b)
    return d.hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())


def stamp(value):
    t=datetime.fromisoformat(value.replace('Z','+00:00'))
    if t.tzinfo is None or t.utcoffset()!=timedelta(0) or t.second or t.microsecond or t.minute%15:raise ValueError('Timestamps must be UTC on a15-minute grid')
    return t


def validate_query(query,config):
    if query.get('station_id')=='USGS-11447650':raise PermissionError('Frozen California final data must not be reused by the application')
    family=next((f for f in config['window_families'] if f['id']==query.get('window_family')),None)
    if family is None:raise ValueError('Unknown window_family')
    duration=query.get('masked_steps_per_channel');codes=query.get('parameter_codes')
    if type(duration) is not int or duration*15 not in family['block_minutes']:raise ValueError('Only frozen V1 gap lengths are supported')
    if not isinstance(codes,list) or len(codes)!=len(set(codes)):raise ValueError('Unique query channels required')
    ordered=[c for c in CODES if c in codes]
    pattern=next((p for p in config['mask_patterns'] if p['parameter_codes']==ordered),None)
    if pattern is None or len(ordered)!=len(codes):raise ValueError('Only the seven frozen V1 channel patterns are supported')
    start,mask_start=stamp(query['window_start_utc']),stamp(query['mask_start_utc'])
    delta=(mask_start-start).total_seconds()
    if delta%900:raise ValueError('Query offset is not on grid')
    offset=int(delta//900);length=family['window_minutes']//15;context=family['min_context_minutes_each_side']//15
    if offset<context or length-offset-duration<context:raise ValueError('Query lacks frozen visible-context window support')
    sid=query.get('station_id','user_station')
    if not isinstance(sid,str) or not sid.strip():raise ValueError('station_id must be text')
    canonical={'station_id':sid,'window_family':family['id'],'window_start_utc':start.isoformat().replace('+00:00','Z'),
        'mask_start_utc':mask_start.isoformat().replace('+00:00','Z'),'masked_steps_per_channel':duration,'parameter_codes':ordered}
    eid='natural_query_'+hashlib.sha256(json.dumps(canonical,sort_keys=True).encode()).hexdigest()[:20]
    return {**canonical,'example_id':eid,'window_steps':length,'pattern_id':pattern['id'],'query_origin':'natural_missing'},offset


def prepare_csv_window(path,query,config):
    """Read only a requested window from the32-column processed source format.

    Source natural/quality classification remains in provenance. For model
    conditioning a queried natural cell is represented by the existing query
    (legacy artificial-mask) plane; natural-plane marks unqueried natural cells.
    This application adapter does not change original processed files or GT.
    """
    from multistation_dataset import ModelInputs
    meta,offset=validate_query(query,config);length=meta['window_steps'];count=length*5
    values=array.array('d',[float('nan')])*count;visible=bytearray(count);target=bytearray(count);natural=bytearray(count);quality=bytearray(count)
    source_natural=bytearray(count);source_eligible=bytearray(count);original=[];times=[]
    start=stamp(meta['window_start_utc']);end=start+timedelta(minutes=15*length);selected=set(meta['parameter_codes']);rows=[]
    required={'timestamp_utc','split',*(c+'_'+s for c in CODES for s in ('value_raw','observed','approval_status','qualifier','target_value','target_mask'))}
    last=None
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames is None or not required<=set(reader.fieldnames):raise ValueError('Input must use the frozen32-column processed CSV format')
        for row in reader:
            t=stamp(row['timestamp_utc'])
            if last is not None and t<=last:raise ValueError('Source timestamps must be strictly increasing')
            last=t
            if t<start:continue
            if t>=end:break
            if row['split']=='test':raise PermissionError('Final-test CSVs are excluded from application inference')
            rows.append(row)
    if len(rows)!=length:raise ValueError('Source does not contain the complete requested window')
    for ti,row in enumerate(rows):
        if stamp(row['timestamp_utc'])!=start+timedelta(minutes=15*ti):raise ValueError('Missing or off-grid source rows')
        times.append(row['timestamp_utc'])
        for ci,code in enumerate(CODES):
            idx=ti*5+ci;observed=row[code+'_observed'];eligible=row[code+'_target_mask'];raw=row[code+'_value_raw'];target_value=row[code+'_target_value']
            if observed not in ('0','1') or eligible not in ('0','1'):raise ValueError('Availability fields must be binary')
            known=eligible=='1';missing=observed=='0';queried=code in selected and offset<=ti<offset+meta['masked_steps_per_channel']
            if known:
                value=float(target_value)
                if (missing or row[code+'_approval_status']!='Approved' or row[code+'_qualifier']!=''
                    or not math.isfinite(value) or not raw or float(raw)!=value):raise ValueError('Eligible source value violates Approved/empty-qualifier policy')
            else:
                value=None
                if target_value!='':raise ValueError('Ineligible source may not expose a target_value')
            if missing and (raw or row[code+'_approval_status'] or row[code+'_qualifier']):raise ValueError('Natural missing source metadata is inconsistent')
            if queried and not missing:raise PermissionError('Application queries may fill only natural missing cells, never observations or quality exclusions')
            source_natural[idx]=int(missing);source_eligible[idx]=int(known);target[idx]=int(queried)
            visible[idx]=int(known and not queried);natural[idx]=int(missing and not queried);quality[idx]=int(not missing and not known)
            if visible[idx]:values[idx]=value
            # Keep quality-excluded source text in the separate output view;
            # it stays unavailable to the model and never becomes a target.
            original.append(value if known else (raw if raw else None))
    inputs=ModelInputs((length,5),CODES,values,visible,target,natural,quality)
    proof={'source_sha256':sha256(path),'source_format':'frozen32_processed_csv','query_origin':'natural_missing',
        'query_cell_count':sum(target),'source_natural_cell_count':sum(source_natural),'quality_excluded_cell_count':sum(quality),
        'conditioning_query_plane':'Legacy artificial-mask plane means requested output locations in this adapter; source_natural provenance remains separate.',
        'queried_original_values_known':False,'source_file_modified':False,'ground_truth_score_computed':False}
    return meta,inputs,proof,original,times


def model_factory(kind,config):
    if kind in MODELS[2:]:
        from four_arch_experts_v1 import make_expert
        return make_expert(kind,config['new_architecture_settings'])
    from interpolation_anchored_models_v1 import InterpolationAnchoredTCN,InterpolationAnchoredVDiffusion
    b=config['backbone'];common={'base_channels':b['base_channels'],'groups':b['groups'],'dilations':tuple(b['dilations'])}
    if kind=='anchor_tcn':return InterpolationAnchoredTCN(**common)
    if kind!='anchor_v':raise ValueError('Unknown model')
    d=config['diffusion']
    return InterpolationAnchoredVDiffusion(**common,diffusion_steps=d['steps'],beta_start=d['beta_start'],beta_end=d['beta_end'],timestep_embedding_dim=b['diffusion_timestep_embedding_dim'])


def load_models(torch,bundle,config,device):
    bundle=Path(bundle);models={}
    for kind in MODELS:
        entry=config['checkpoints'][kind];path=bundle/entry['path']
        if sha256(path)!=entry['sha256']:raise ValueError('Model checkpoint changed: '+kind)
        state=torch.load(path,map_location='cpu',weights_only=True)
        if (state['model']!=kind or state['step']!=20000 or state['fit_station_ids']!=config['train_station_ids']
            or state['model_state_sha256']!=entry['model_state_sha256']):raise ValueError('Model lineage differs: '+kind)
        fingerprint=hashlib.sha256(json.dumps({k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k,v in state['model_state_dict'].items()},sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if fingerprint!=entry['model_state_sha256'] or not all(torch.isfinite(v).all() for v in state['model_state_dict'].values()):raise ValueError('Model tensors invalid: '+kind)
        model=model_factory(kind,config);model.load_state_dict(state['model_state_dict']);models[kind]=model.to(device).eval();del state
    return models


def scaler_from_config(config):
    from multistation_scaling import MultistationScaler,ChannelScaler
    parameters={c:ChannelScaler(**config['scaler_parameters'][c]) for c in CODES}
    if any(p.transform!='identity' or p.scale<=0 for p in parameters.values()):raise ValueError('Frozen identity robust-IQR scaler required')
    return MultistationScaler(config['scaler_candidate'],CODES,parameters,config['scaler_report_sha256'])


def infer_window(torch,np,models,config,meta,inputs,device):
    from multistation_torch_data import collate_model_inputs
    scaler=scaler_from_config(config);condition=collate_model_inputs([inputs],scaler).to(device)
    start=int((stamp(meta['mask_start_utc'])-stamp(meta['window_start_utc'])).total_seconds()//900)
    channels=[i for i,c in enumerate(CODES) if c in meta['parameter_codes']];length=meta['masked_steps_per_channel']
    indices=np.asarray([(start+t)*5+c for t in range(length) for c in channels]);ci=indices%5
    if set(indices.tolist())!={i for i,v in enumerate(inputs.artificial_mask) if v}:raise ValueError('Query and model target mask differ')
    centers=np.asarray([config['scaler_parameters'][c]['center'] for c in CODES]);scales=np.asarray([config['scaler_parameters'][c]['scale'] for c in CODES])
    q=np.zeros((len(indices),6,5),dtype='<f8');support=np.zeros(len(indices),dtype=np.uint8);boundaries={}
    for c in channels:
        left=[t for t in range(start) if inputs.input_mask[t*5+c]];right=[t for t in range(start+length,inputs.shape[0]) if inputs.input_mask[t*5+c]]
        available=bool(left and right);code=CODES[c];boundaries[code]={'available':available}
        if available:
            a,b=left[-1],right[0];y0,y1=inputs.values_raw[a*5+c],inputs.values_raw[b*5+c]
            positions=np.flatnonzero(ci==c);line=y0+(y1-y0)*(np.arange(start,start+length)-a)/(b-a)
            q[positions,0,:]=line[:,None];support[positions]=1
            boundaries[code].update(left_window_step=a,right_window_step=b,left_value_raw=y0,right_value_raw=y1)
    with torch.no_grad():
        for kind,slot in ((MODELS[0],1),(MODELS[2],3),(MODELS[3],4)):
            value=models[kind](condition)
            if tuple(value.shape)!=(1,5,inputs.shape[0]) or not torch.isfinite(value).all():raise ValueError('Invalid point inference')
            scaled=value[0].detach().cpu().numpy().T.reshape(-1)[indices].astype('<f8')
            q[:,slot,:]=(scaled*scales[ci]+centers[ci])[:,None]
        seed=int.from_bytes(hashlib.sha256(f'four_arch_final_sample_v1|2026121416|{meta["example_id"]}'.encode()).digest()[:8],'big')%2**63
        generator=torch.Generator(device=device).manual_seed(seed)
        sampled=models[MODELS[1]].sample(condition,num_samples=100,sample_chunk_size=8,generator=generator)
        if tuple(sampled.shape)!=(1,100,5,inputs.shape[0]) or not torch.isfinite(sampled).all():raise ValueError('Invalid diffusion inference')
        scaled=sampled[0].detach().cpu().numpy().transpose(0,2,1).reshape(100,-1)[:,indices].astype('<f8')
        draws=scaled*scales[ci][None,:]+centers[ci][None,:];q[:,2,:]=np.quantile(draws,[.05,.25,.5,.75,.95],axis=0,method='linear').T
    codes=[CODES[c] for c in ci]
    for code in sorted(set(codes)):
        take=np.asarray([c==code for c in codes]);g=next(g for g in config['fusion_rules']['groups'] if (g['window_family'],g['parameter_code'])==(meta['window_family'],code))
        weights=[g['weights'][k] for k in MODELS]
        if min(weights)<.1 or not math.isclose(sum(weights),1.):raise ValueError('Frozen four-member weights invalid')
        raw=np.sum(q[take][:,[1,2,3,4],:]*np.asarray(weights)[None,:,None],axis=1);out=raw.copy();iqr=config['metric_normalizer_iqr_by_channel'][code]
        out[:,1]=np.minimum(raw[:,2],raw[:,1]-g['delta50_iqr']*iqr);out[:,3]=np.maximum(raw[:,2],raw[:,3]+g['delta50_iqr']*iqr)
        out[:,0]=np.minimum(out[:,1],raw[:,0]-g['delta90_iqr']*iqr);out[:,4]=np.maximum(out[:,3],raw[:,4]+g['delta90_iqr']*iqr);q[take,5,:]=out
    if not np.isfinite(q).all() or not np.isfinite(draws).all() or np.any(np.diff(q,axis=2)<0):raise ValueError('Invalid physical quantiles')
    return q,draws,support,{'sample_seed':seed,'visible_boundaries':boundaries,'coordinate':'physical_raw','optimizer_steps':0,'ground_truth_used':False}


def verify_bundle(bundle):
    bundle=Path(bundle).resolve();manifest=read_json(bundle/'bundle_manifest.json')
    if manifest.get('contract_id')!='cevre_pro_portable_delivery_v1' or manifest.get('status')!='complete_frozen_model_bundle' or manifest.get('models_included')!=list(MODELS):raise ValueError('Complete four-model delivery manifest required')
    if not {'config/model_bundle.json','runtime/impute_window_v1.py'}<=set(manifest['file_sha256']):raise ValueError('Runtime/config missing from delivery manifest')
    for name,h in manifest['file_sha256'].items():
        path=(bundle/name).resolve()
        if bundle not in path.parents or sha256(path)!=h:raise ValueError('Delivery bundle changed: '+name)
    config=read_json(bundle/'config/model_bundle.json')
    if config['final_evaluation_report_sha256']!=manifest['final_evaluation_report_sha256']:raise ValueError('Final decision lineage differs')
    for kind in MODELS:
        e=config['checkpoints'][kind]
        if manifest['file_sha256'].get(e['path'])!=e['sha256']:raise ValueError('Four checkpoint hashes must be in the delivery manifest')
    return config


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--input',type=Path,required=True);p.add_argument('--query',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');args=p.parse_args();config=verify_bundle(args.bundle)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):raise FileExistsError('Use a new empty output directory')
    meta,inputs,source,original,times=prepare_csv_window(args.input,read_json(args.query),config)
    import numpy as np
    import torch
    if np.__version__!='2.1.3' or str(torch.__version__).split('+')[0]!='2.11.0':raise RuntimeError('Use the recorded NumPy2.1.3/Torch2.11.0 environment; do not replace Colab Torch/CUDA')
    device='cuda:0' if args.device=='cuda' or args.device=='auto' and torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    models=load_models(torch,args.bundle,config,device);q,draws,support,detail=infer_window(torch,np,models,config,meta,inputs,device)
    args.output_dir.mkdir(parents=True,exist_ok=True);codes=[c for c in CODES if c in meta['parameter_codes']];count=len(codes)
    with (args.output_dir/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['station_id','timestamp_utc','parameter_code','q05','q25','q50','q75','q95',*MODELS,'interpolation','interpolation_available','source_kind']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,values in enumerate(q):
            t=stamp(meta['mask_start_utc'])+timedelta(minutes=15*(i//count))
            w.writerow({'station_id':meta['station_id'],'timestamp_utc':t.isoformat().replace('+00:00','Z'),'parameter_code':codes[i%count],
                **dict(zip(('q05','q25','q50','q75','q95'),values[5])),**{k:values[j,2] for k,j in zip(MODELS,(1,2,3,4))},
                'interpolation':values[0,2] if support[i] else '', 'interpolation_available':int(support[i]),'source_kind':'model_imputation_of_natural_gap'})
    filled=list(original);offset=int((stamp(meta['mask_start_utc'])-stamp(meta['window_start_utc'])).total_seconds()//900)
    for i in range(len(q)):filled[(offset+i//count)*5+CODES.index(codes[i%count])]=float(q[i,5,2])
    with (args.output_dir/'filled_view.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['timestamp_utc',*(c+'_'+suffix for c in CODES for suffix in ('source_value','filled_value','is_imputed'))])
        for ti,t in enumerate(times):w.writerow([t,*(v for ci in range(5) for v in (original[ti*5+ci],filled[ti*5+ci],int(inputs.artificial_mask[ti*5+ci])))])
    with (args.output_dir/'diffusion_draws.npy').open('wb') as f:np.save(f,draws,allow_pickle=False)
    if sha256(args.input)!=source['source_sha256']:raise ValueError('Source changed during inference')
    write_json(args.output_dir/'run_manifest.json',{'status':'completed_frozen_four_arch_natural_gap_inference_v1','query':meta,'source':source,
        'inference':detail,'device':device,'checkpoint_sha256':{k:config['checkpoints'][k]['sha256'] for k in MODELS},
        'final_evaluation_report_sha256':config['final_evaluation_report_sha256'],'final_test_used':False,'optimizer_steps':0,
        'natural_gap_accuracy_known':False,'interval_coverage_guaranteed':False,'application_adapter_added_after_frozen_benchmark':True})
    print(json.dumps({'status':'completed_frozen_four_arch_natural_gap_inference_v1','predicted_cells':len(q),'output_dir':str(args.output_dir),'optimizer_steps':0,'ground_truth_used':False},indent=2))


if __name__=='__main__':main()
