"""Small CPU-only TRAIN LOSO measurement pilot. Does not import any V1 runner."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from next_research_feasibility_v2 import ROOT, OUT, CODES, np, read, sha, put, table, rel, dt

PILOT = ROOT/'data/interim/modeling/reports/next_research_pilot_v2'
PROTOCOL = ROOT/'configs/modeling/next_research_protocol_v2.json'
METHODS = ['linear','calendar_ridge','multichannel_ridge','without_temperature_ridge']


def seed_for(text):
    return int.from_bytes(hashlib.sha256(('20261217|'+text).encode()).digest()[:8],'little')


def masks(n, days, channels, key):
    steps=days*96
    if n != 2880 or days not in [12,15,18]:
        raise ValueError('Unsupported pilot dimensions')
    block=np.zeros((n,5),bool)
    start=(n-steps)//2
    block[start:start+steps,channels]=True
    scatter=np.zeros_like(block)
    idx=np.random.default_rng(seed_for(key)).choice(np.arange(1,n-1),steps,replace=False)
    scatter[np.ix_(idx,channels)]=True
    assert np.array_equal(block.sum(axis=0),scatter.sum(axis=0))
    return {'block':block,'scattered':scatter}


def redact(values, query, remove=()):
    visible=np.isfinite(values) & ~query
    visible[:,list(remove)]=False
    out=np.where(visible,values,0.0)
    return out,visible


def calendar(start,n):
    t=dt(start)
    seconds=t.timestamp()+np.arange(n)*900
    day=2*np.pi*seconds/86400
    year=2*np.pi*seconds/(365.2425*86400)
    return np.column_stack([np.ones(n),np.sin(day),np.cos(day),np.sin(year),np.cos(year)])


def features(values, visible, cal, channel, center, scale, method):
    if method=='calendar_ridge': return cal
    helper=visible.copy()
    helper[:,channel]=False
    if method=='without_temperature_ridge': helper[:,0]=False
    scaled=np.where(helper,(values-center)/scale,0.0)
    return np.column_stack([cal,scaled,helper.astype(float)])


def linear(values,visible):
    result=values.copy()
    t=np.arange(len(values))
    for c in range(5):
        idx=np.flatnonzero(visible[:,c])
        if len(idx)<2 or idx[0]!=0 or idx[-1]!=len(values)-1:
            raise ValueError('Two boundary support required, no silent fallback')
        result[:,c]=np.interp(t,idx,values[idx,c])
    return result


def point_scores(y,p,scale):
    error=p-y
    variance=float(np.var(y))
    return {'n':len(y),'mae':float(np.mean(abs(error))),
            'nmae':float(np.mean(abs(error))/scale),'bias':float(np.mean(error)),
            'variance_ratio':float(np.var(p)/variance) if variance>1e-12 else None}


def episodes(x,threshold,sign=1,min_steps=4,merge_gap=4):
    active=sign*np.asarray(x)>sign*threshold
    transitions=np.diff(np.r_[False,active,False].astype(int))
    runs=list(zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)))
    joined=[]
    for a,b in runs:
        if joined and a-joined[-1][1]<=merge_gap:
            joined[-1]=(joined[-1][0],b)
        else: joined.append((a,b))
    result=[]
    for a,b in joined:
        if int(active[a:b].sum()) < min_steps: continue
        peak=a+int(np.argmax(sign*np.asarray(x[a:b])))
        result.append({'start':int(a),'end':int(b),'peak':peak,'magnitude':float(x[peak]),
                       'duration_hours':(b-a)*0.25,
                       'exceedance_area':float(np.maximum(sign*(np.asarray(x[a:b])-threshold),0).sum()*0.25),
                       'censored':a==0 or b==len(x)})
    return result


def event_scores(y,p,threshold,sign=1):
    truth=episodes(y,threshold,sign); predicted=episodes(p,threshold,sign)
    possible=[]
    for i,a in enumerate(truth):
        for j,b in enumerate(predicted):
            distance=abs(a['peak']-b['peak'])
            if distance<=96:
                possible.append((distance,i,j))
    used_y,used_p=set(),set(); matched=[]
    for _,i,j in sorted(possible):
        if i in used_y or j in used_p: continue
        used_y.add(i);used_p.add(j);matched.append((truth[i],predicted[j]))
    complete=[(a,b) for a,b in matched if not a['censored'] and not b['censored']]
    def average(fn): return float(np.mean([fn(a,b) for a,b in complete])) if complete else None
    return {'truth_events':len(truth),'predicted_events':len(predicted),'matched':len(matched),
            'missed':len(truth)-len(matched),'false_alarms':len(predicted)-len(matched),
            'censored_truth':sum(a['censored'] for a in truth),'complete_matches':len(complete),
            'peak_magnitude_mae':average(lambda a,b: abs(a['magnitude']-b['magnitude'])),
            'peak_time_mae_hours':average(lambda a,b: abs(a['peak']-b['peak'])*0.25),
            'duration_mae_hours':average(lambda a,b: abs(a['duration_hours']-b['duration_hours'])),
            'area_mae':average(lambda a,b: abs(a['exceedance_area']-b['exceedance_area']))}


def correlation_error(truth,prediction,rows,min_pairs=96):
    errors=[]; counts=[]
    for c in range(5):
        for d in range(c+1,5):
            good=rows & np.isfinite(truth[:,c]) & np.isfinite(truth[:,d]) & np.isfinite(prediction[:,c]) & np.isfinite(prediction[:,d])
            n=int(good.sum())
            if n<min_pairs: continue
            arrays=[truth[good,c],truth[good,d],prediction[good,c],prediction[good,d]]
            if any(np.std(x)<1e-10 for x in arrays):continue
            errors.append(abs(float(np.corrcoef(arrays[0],arrays[1])[0,1])-float(np.corrcoef(arrays[2],arrays[3])[0,1])))
            counts.append(n)
    return {'mean_pair_absolute_correlation_error':float(np.mean(errors)) if errors else None,
            'valid_channel_pairs':len(errors),'minimum_time_pairs':min(counts) if counts else 0}


def lag_curve(a,b,eligible,lags=(-96,-48,-24,-4,0,4,24,48,96)):
    curve=[]
    for lag in lags:
        if lag>0: x,y,g=a[:-lag],b[lag:],eligible[:-lag]&eligible[lag:]
        elif lag<0: x,y,g=a[-lag:],b[:lag],eligible[-lag:]&eligible[:lag]
        else: x,y,g=a,b,eligible
        g=g & np.isfinite(x) & np.isfinite(y)
        n=int(g.sum()); value=None
        if n>=96 and np.std(x[g])>1e-10 and np.std(y[g])>1e-10:
            value=float(np.corrcoef(x[g],y[g])[0,1])
        curve.append({'lag_minutes':lag*15,'n':n,'correlation':value})
    valid=[r for r in curve if r['correlation'] is not None]
    return {'curve':curve,'peak_abs_lag_minutes':max(valid,key=lambda r:abs(r['correlation']))['lag_minutes'] if valid else None}


def wis(y,q):
    q=np.asarray(q)
    if q.shape!=(len(y),5) or not np.isfinite(q).all() or (np.diff(q,axis=1)<0).any():
        raise ValueError('Five finite nested quantiles required')
    result=0.5*np.abs(y-q[:,2])
    for alpha,lo,hi in [(0.5,1,3),(0.1,0,4)]:
        score=q[:,hi]-q[:,lo]+2/alpha*np.maximum(q[:,lo]-y,0)+2/alpha*np.maximum(y-q[:,hi],0)
        result+=alpha/2*score
    return result/2.5


def energy_score(y,draws):
    if draws.ndim!=3 or draws.shape[1:]!=y.shape:
        raise ValueError('draw,time,channel required')
    a=draws.reshape(len(draws),-1); y=y.ravel()
    return float(np.mean(np.linalg.norm(a-y,axis=1))-0.5*np.mean(np.linalg.norm(a[:,None]-a[None,:],axis=2)))


def physics_applicability(context):
    required=['temperature','pressure','salinity_or_conductance']
    missing=[k for k in required if k not in context or context[k] is None]
    if missing:return {'status':'not_evaluable','missing':missing,'violations':None}
    if not context.get('units_verified') or not context.get('time_aligned') or not context.get('available_at_verified'):
        return {'status':'not_evaluable','missing':['unit/time/availability proof'],'violations':None}
    return {'status':'inputs_valid_reference_implementation_required','missing':[], 'violations':None}


def read_train_windows(frame):
    windows={}; by_station=defaultdict(list)
    for w in frame:by_station[w['station_id']].append(w)
    for sid,selected in by_station.items():
        p=ROOT/selected[0]['source_csv']
        if sha(p)!=selected[0]['source_sha256']:raise ValueError('TRAIN source changed')
        buffers={w['window_id']:[] for w in selected}
        with p.open(encoding='utf-8-sig',newline='') as f:
            for i,r in enumerate(csv.DictReader(f)):
                for w in selected:
                    if w['start_row']<=i<w['start_row']+w['steps']:
                        if r['split']!='train' or any(r[c+'_target_mask']!='1' for c in CODES):
                            raise ValueError('Unexpected role or eligibility')
                        expected=dt(w['start_utc'])+timedelta(minutes=(i-w['start_row'])*15)
                        assert dt(r['timestamp_utc'])==expected
                        buffers[w['window_id']].append([float(r[c+'_target_value']) for c in CODES])
        for w in selected:
            y=np.asarray(buffers[w['window_id']],dtype=np.float64)
            assert y.shape==(2880,5) and np.isfinite(y).all()
            windows[w['window_id']]={'meta':w,'values':y,'calendar':calendar(w['start_utc'],2880)}
    return windows


def fit_fold(windows,sid):
    p=ROOT/f'data/interim/modeling/development_v1/holdout_{sid}/scaler_candidates.json'
    scaler=read(p)
    assert sid not in scaler['fit_station_ids'] and scaler['heldout_station_id']==sid
    center=np.array([scaler['pooled_fit_statistics'][c]['median'] for c in CODES])
    scale=np.array([scaler['metric_normalizer_iqr_by_channel'][c] for c in CODES])
    fit=[v for v in windows.values() if v['meta']['station_id']!=sid]
    values=np.concatenate([w['values'] for w in fit])
    cal=np.concatenate([w['calendar'] for w in fit])
    visible=np.random.default_rng(seed_for(sid)).random(values.shape)>=0.5
    weights={}
    for method in METHODS[1:]:
        weights[method]=[]
        for c in range(5):
            x=features(values,visible,cal,c,center,scale,method)
            penalty=np.eye(x.shape[1])*10
            penalty[0,0]=0
            beta=np.linalg.solve(x.T@x+penalty,x.T@((values[:,c]-center[c])/scale[c]))
            weights[method].append(beta)
    return {'center':center,'scale':scale,'weights':weights,'thresholds':np.quantile(values,[0.01,0.99],axis=0),
            'identity':{'heldout_station_id':sid,'fit_station_ids':sorted({w['meta']['station_id'] for w in fit}),
                        'fit_window_ids':sorted(w['meta']['window_id'] for w in fit),'fit_rows':len(values),
                        'scaler_source':rel(p),'scaler_sha256':sha(p),
                        'metric_iqr':scale.tolist(),'event_thresholds':np.quantile(values,[0.01,0.99],axis=0).tolist(),
                        'ridge_alpha':10.0,'hyperparameter_search':False}}


def predict(model,values,query,cal,method):
    redacted,visible=redact(values,query)
    if method=='linear':return linear(redacted,visible)
    pred=redacted.copy()
    for c in range(5):
        x=features(redacted,visible,cal,c,model['center'],model['scale'],method)
        pred[:,c]=(x@model['weights'][method][c])*model['scale'][c]+model['center'][c]
    return np.where(visible,redacted,pred)


def save_npz(path,**arrays):
    # Compare semantic arrays on rerun; zip timestamps need not be stable.
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            if set(old.files)!=set(arrays) or any(not np.array_equal(old[k],v,equal_nan=True) for k,v in arrays.items()):
                raise ValueError('Existing forecast differs: '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**arrays)


def run():
    begin=time.perf_counter()
    if (PILOT/'artifact_manifest.json').exists():
        identity=read(PILOT/'identity.json')
        if identity['protocol_sha256']!=sha(PROTOCOL) or identity['pilot_source_sha256']!=sha(Path(__file__)) or identity['frame_sha256']!=sha(OUT/'pilot_frame.json'):
            raise ValueError('Completed pilot identity differs; use a new version')
        for p,h in read(PILOT/'artifact_manifest.json')['files'].items():
            if sha(ROOT/p)!=h:raise ValueError('Completed pilot artifact differs: '+p)
        print('Completed pilot verified; no computation repeated',flush=True)
        return
    frame=read(OUT/'pilot_frame.json')['windows']
    counts=Counter(w['station_id'] for w in frame)
    if len(counts)!=5 or min(counts.values())<1: raise ValueError('Engineering support gate failed')
    put(PILOT/'pilot_gate_decision.json',{'status':'passed_reduced_engineering_scope','desired_windows':10,
        'available_windows':len(frame),'by_station':dict(counts),
        'reason':'Roanoke has one sufficiently separated complete 30d window. Nine windows suffice for machinery checks only; do not relax final support floors.',
        'statistical_acceptance_gate_passed':False})
    put(PILOT/'identity.json',{'protocol_sha256':sha(PROTOCOL),'pilot_source_sha256':sha(Path(__file__)),
        'frame_sha256':sha(OUT/'pilot_frame.json'),'support_sha256':sha(OUT/'long_block_support.csv'),
        'train_only':True,'seed':20261217})
    windows=read_train_windows(frame)
    models={sid:fit_fold(windows,sid) for sid in counts}
    put(PILOT/'fit_manifest.json',{sid:m['identity'] for sid,m in models.items()})
    patterns={'single_00300':[2],'single_63680':[4],'full_five_channel_blackout':list(range(5))}
    records=[]; poison_checks=0
    for key,w in windows.items():
        model=models[w['meta']['station_id']]
        for pattern,channels in patterns.items():
            for days in [12,15,18]:
                for kind,query in masks(2880,days,channels,f'{key}|{pattern}|{days}').items():
                    case=f'{key}_{pattern}_{days}d_{kind}'
                    predictions=np.stack([predict(model,w['values'],query,w['calendar'],m) for m in METHODS])
                    # Perturb every hidden target; all forecasts must stay exactly identical.
                    poisoned=w['values'].copy();poisoned[query]=1e15
                    for i,m in enumerate(METHODS):
                        if not np.array_equal(predictions[i],predict(model,poisoned,query,w['calendar'],m)):
                            raise ValueError('Hidden target leaked')
                        poison_checks+=1
                    p=PILOT/'forecasts'/f'{case}.npz'
                    save_npz(p,predictions=predictions,query_mask=query)
                    records.append({'case_id':case,'window_id':key,'station_id':w['meta']['station_id'],
                        'pattern':pattern,'days':days,'mask_kind':kind,'query_cells':int(query.sum()),
                        'forecast':rel(p),'sha256':sha(p)})
        print('Forecast committed:',key,flush=True)
    put(PILOT/'forecast_completion.json',{'status':'all_target_free_forecasts_committed',
        'cases':len(records),'methods':METHODS,'hidden_target_poison_checks':poison_checks,'records':records})
    # Only now form query target views for scoring. TRAIN source redaction and FIT
    # numerical reads above are declared separately, not falsely called unopened bytes.
    put(PILOT/'target_access_log.json',{'status':'query_target_views_opened_after_completion',
        'completion_sha256':sha(PILOT/'forecast_completion.json'),'role':'TRAIN_only',
        'source_numeric_loading_before_forecast':'TRAIN values read for FIT and input redaction; query targets never supplied to estimator',
        'new_final_targets_opened':False,'query_views':len(records)})
    scores=[]; events=[]; relations=[]; lag_records=[]
    for r in records:
        assert sha(ROOT/r['forecast'])==r['sha256']
        w=windows[r['window_id']]; y=w['values'];model=models[r['station_id']]
        with np.load(ROOT/r['forecast'],allow_pickle=False) as saved:
            q=saved['query_mask'];predictions=saved['predictions']
        for mi,method in enumerate(METHODS):
            p=predictions[mi]
            base={k:r[k] for k in ['case_id','window_id','station_id','pattern','days','mask_kind']}
            base['method']=method
            for c,code in enumerate(CODES):
                if not q[:,c].any():continue
                indices=np.flatnonzero(q[:,c]); target=y[q[:,c],c]; pred=p[q[:,c],c]
                row={**base,'channel':code,**point_scores(target,pred,model['scale'][c])}
                if r['mask_kind']=='block':
                    edge=max(1,len(indices)//5)
                    row['edge_nmae']=float(np.mean(np.r_[abs(pred[:edge]-target[:edge]),abs(pred[-edge:]-target[-edge:])])/model['scale'][c])
                    row['centre_nmae']=float(np.mean(abs(pred[edge:-edge]-target[edge:-edge]))/model['scale'][c])
                else:row.update(edge_nmae=None,centre_nmae=None)
                row['negative_value_flags']=int((pred<0).sum()) if c in [1,2,4] else None
                scores.append(row)
                if r['mask_kind']=='block':
                    for sign,threshold in [(1,model['thresholds'][1,c]),(-1,model['thresholds'][0,c])]:
                        if c==4 and sign==-1:continue
                        events.append({**base,'channel':code,'tail':'upper' if sign==1 else 'lower',
                            'threshold':float(threshold),'label_source':'FIT_window_signal_threshold_only',
                            **event_scores(target,pred,threshold,sign)})
            selected=q.any(axis=1)
            raw=correlation_error(y,p,selected)
            delta=correlation_error(np.diff(y,axis=0),np.diff(p,axis=0),selected[1:]&selected[:-1])
            relations.append({**base,**raw,'first_difference_correlation_error':delta['mean_pair_absolute_correlation_error'],
                              'first_difference_valid_pairs':delta['valid_channel_pairs']})
            if r['mask_kind']=='block' and r['pattern']=='full_five_channel_blackout':
                a=lag_curve(y[:,0],y[:,2],selected);b=lag_curve(p[:,0],p[:,2],selected)
                lag_records.append({**base,'pair':'temperature_to_DO','truth':a,'prediction':b,
                    'peak_abs_lag_error_minutes':abs(a['peak_abs_lag_minutes']-b['peak_abs_lag_minutes']) if a['peak_abs_lag_minutes'] is not None and b['peak_abs_lag_minutes'] is not None else None})
    table(PILOT/'example_channel_scores.csv',scores)
    table(PILOT/'event_scores.csv',events)
    table(PILOT/'relationship_scores.csv',relations)
    put(PILOT/'lag_scores.json',lag_records)
    # Hierarchical equal station/stratum macro; no pseudo-replication by cells.
    strata=defaultdict(list)
    for row in scores:
        strata[(row['station_id'],row['method'],row['mask_kind'],row['pattern'],row['days'],row['channel'])].append(row['nmae'])
    station_scores=defaultdict(list)
    for (sid,method,kind,pattern,days,code),v in strata.items():station_scores[(sid,method,kind)].append(float(np.mean(v)))
    summary=[]
    for (sid,method,kind),v in sorted(station_scores.items()):
        summary.append({'station_id':sid,'method':method,'mask_kind':kind,'nmae':float(np.mean(v)),
                        'group':'supplemental' if sid=='USGS-04027000' else 'core','windows':counts[sid]})
    table(PILOT/'station_macro.csv',summary)
    macro={}
    for group in ['core','supplemental']:
        macro[group]={}
        for method in METHODS:
            macro[group][method]={kind:float(np.mean([r['nmae'] for r in summary if r['group']==group and r['method']==method and r['mask_kind']==kind])) for kind in ['block','scattered']}
    put(PILOT/'summary.json',{'status':'completed_CPU_TRAIN_measurement_pilot','windows':len(frame),'stations':len(counts),
        'mask_cases':len(records),'method_cases':len(records)*len(METHODS),'score_rows':len(scores),
        'hidden_target_poison_checks':poison_checks,'macro_nmae':macro,
        'neural_optimizer_steps':0,'ridge_coefficients_fitted':True,'frozen_V1_inference':False,
        'independent_final_evaluation':False,'probability_metrics_on_real_data':'not_applicable_deterministic_baselines',
        'physics_DO':physics_applicability({}),'verified_environmental_event_scores':'missing',
        'confidence_intervals':False,'conclusion':'measurement pipeline only; no four-goal scientific acceptance',
        'runtime_seconds_observed':round(time.perf_counter()-begin,3)})
    files=[p for p in PILOT.rglob('*') if p.is_file() and p.name!='artifact_manifest.json']
    put(PILOT/'artifact_manifest.json',{'files':{rel(p):sha(p) for p in sorted(files)}})
    print('Pilot complete:',len(records),'masks;',len(scores),'score rows',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',required=True)
    parser.parse_args()
    run()
