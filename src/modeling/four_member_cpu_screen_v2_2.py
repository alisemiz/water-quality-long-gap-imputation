"""Bounded exploratory CPU comparison. Never loads V1 final targets."""
import argparse,csv,gzip,hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
RUNTIME=ROOT/'dist/CEVRE_PRO_DELIVERY/runtime'
sys.path.insert(0,str(RUNTIME))
import impute_window_v1 as runtime
OUT=ROOT/'data/interim/modeling/reports/four_member_cpu_screen_v2_2'
CFG=ROOT/'configs/modeling/four_member_cpu_screen_v2_2.json'
BUNDLE=ROOT/'dist/CEVRE_PRO_DELIVERY'
CODES=runtime.CODES

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(obj,indent=2,allow_nan=False)+'\n').encode()
    if p.exists() and p.read_bytes()!=b:raise FileExistsError(p)
    p.write_bytes(b)

def station_data(sid):
    if sid=='USGS-03512000':
        roots=[(ROOT/'data/raw/research_v2_2',y) for y in [2022,2023,2024]]
    elif sid=='USGS-05553700':
        roots=[(ROOT/'data/raw/research_v2_2c',y) for y in [2022,2023,2024]]+[(ROOT/'data/raw/research_v2_2e',2025)]
    else:raise ValueError('Station not authorized for this screen')
    start=datetime(2022,1,1,tzinfo=timezone.utc);end=datetime(2026 if len(roots)==4 else 2025,1,1,tzinfo=timezone.utc)
    n=int((end-start).total_seconds()/900);values=np.full((n,5),np.nan);seen=np.zeros((n,5),bool);dup=np.zeros((n,5),bool);sources={}
    for root,year in roots:
        for c,code in enumerate(CODES):
            mp=root/'sealed_observations'/sid/code/str(year)/'manifest.json';m=json.loads(mp.read_text())
            if m['status']!='complete':raise ValueError('Incomplete source')
            sources[str(mp.relative_to(ROOT))]=sha(mp)
            for page in m['pages']:
                p=mp.parent/page['file']
                if sha(p)!=page['sha256']:raise ValueError('Source changed')
                for feature in json.loads(gzip.decompress(p.read_bytes()))['features']:
                    v=feature['properties'];t=datetime.fromisoformat(v['time'].replace('Z','+00:00'));delta=(t-start).total_seconds()
                    if not 0<=delta<n*900 or delta%900:continue
                    i=int(delta//900)
                    if seen[i,c]:dup[i,c]=True
                    seen[i,c]=True
                    if v['time_series_id']!=m['series_id']:raise ValueError('Series mismatch')
                    if v.get('approval_status')!='Approved' or v.get('qualifier') not in (None,'',[]):continue
                    try:x=float(v['value'])
                    except (ValueError,TypeError):continue
                    if np.isfinite(x):values[i,c]=x
    values[dup]=np.nan
    return start,values,sources

def run():
    cfg=json.loads(CFG.read_text());config=json.loads((BUNDLE/'config/model_bundle.json').read_text())
    torch.set_num_threads(2);torch.manual_seed(cfg['seed'])
    models=runtime.load_models(torch,BUNDLE,config,'cpu');scaler=runtime.scaler_from_config(config)
    centers=np.array([config['scaler_parameters'][c]['center'] for c in CODES]);scales=np.array([config['scaler_parameters'][c]['scale'] for c in CODES])
    prepared=[];manifest=[]
    for sid in [cfg['selection_station'],cfg['check_station']]:
        start,x,sources=station_data(sid);good=np.isfinite(x).all(axis=1);prefix=np.r_[0,np.cumsum(~good)]
        starts=[i for i in range(0,len(x)-2880+1,96) if prefix[i+2880]==prefix[i]]
        if not starts:raise ValueError('No complete window '+sid)
        i=min(starts,key=lambda j:hashlib.sha256(f"{cfg['seed']}|{sid}|{j}".encode()).digest())
        prepared.append((sid,x[i:i+2880].copy()))
        manifest.append({'station_id':sid,'start_grid_index':i,'start_utc':datetime.fromtimestamp(start.timestamp()+i*900,timezone.utc).isoformat(),'source_manifests':sources})
    save(OUT/'window_manifest.json',{'config_sha256':sha(CFG),'windows':manifest})
    forecasts=[]
    for sid,x in prepared:
        for task in cfg['tasks']:
            days=task['days'];channels=task['channels'];length=days*96;left=(2880-length)//2
            mask=np.zeros((2880,5),bool);mask[left:left+length,channels]=True
            visible=~mask;scaled=np.where(visible,(x-centers)/scales,0)
            planes=np.concatenate([scaled,visible,mask,np.zeros_like(mask),np.zeros_like(mask)],axis=1).T[None].astype('float32')
            condition=torch.from_numpy(planes);indices=np.where(mask);ci=indices[1]
            pred={};line=np.zeros_like(x)
            for c in channels:
                visible_idx=np.flatnonzero(visible[:,c]);line[:,c]=np.interp(np.arange(2880),visible_idx,x[visible_idx,c])
            pred['interpolation']=line[indices]
            with torch.inference_mode():
                for kind in ['anchor_tcn','anchor_bigru','anchor_patch_transformer']:
                    z=models[kind](condition)[0].numpy().T
                    pred[kind]=z[indices]*scales[ci]+centers[ci]
                print('sampling',sid,days,flush=True)
                samples=models['anchor_v'].sample(condition,num_samples=cfg['diffusion_draws'],sample_chunk_size=1,
                    generator=torch.Generator().manual_seed(cfg['seed']))[0].numpy().transpose(0,2,1)
                pred['anchor_v']=np.median(samples[:,indices[0],ci]*scales[ci]+centers[ci],axis=0)
            if not all(np.isfinite(p).all() for p in pred.values()):raise ValueError('Nonfinite forecast')
            forecasts.append((sid,days,ci,pred,x[indices]))
    kinds=list(runtime.MODELS)
    def score(p,y,ci):return float(np.mean([np.mean(np.abs(p[ci==c]-y[ci==c]))/scales[c] for c in np.unique(ci)]))
    def fused(pred,w):return sum(pred[k]*v for k,v in zip(kinds,w))
    selection=[f for f in forecasts if f[0]==cfg['selection_station']]
    candidates=[(a,b,c,10-a-b-c) for a in range(1,8) for b in range(1,9-a) for c in range(1,10-a-b) if 10-a-b-c>=1]
    weights=min(candidates,key=lambda w:sum(score(fused(p,np.array(w)/10),y,ci) for _,_,ci,p,y in selection))
    weights=np.array(weights)/10;rows=[]
    for sid,days,ci,pred,y in forecasts:
        preds={**pred,'equal_four':fused(pred,[.25]*4),'selected_four':fused(pred,weights)}
        for name,p in preds.items():
            for c in np.unique(ci):
                err=p[ci==c]-y[ci==c]
                rows.append({'station_id':sid,'role':'selection' if sid==cfg['selection_station'] else 'exploratory_check',
                    'days':days,'channel':CODES[c],'method':name,'cells':len(err),'mae':float(np.mean(abs(err))),
                    'bias':float(np.mean(err)),'nmae':float(np.mean(abs(err))/scales[c])})
    save(OUT/'scores.json',{'weights':dict(zip(kinds,weights.tolist())),'rows':rows,'diffusion_draws':cfg['diffusion_draws'],
         'optimizer_steps':0,'independent_final':False,'limitations':cfg['limitations']})
    print('Completed',len(rows),'score rows; weights',weights,flush=True)

if __name__=='__main__':run()
