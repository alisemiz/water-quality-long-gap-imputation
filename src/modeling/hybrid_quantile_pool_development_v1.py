"""Small fixed candidate grid and empirical inner-development interval adjustment."""
import math
from collections import defaultdict,Counter

COMPONENTS=('interpolation','anchor_tcn','absolute_tcn','anchor_v','absolute_v')
METRICS=('nmae','mae_raw','bias_iqr','bias_raw','wis','coverage50','coverage90','width50_iqr','width90_iqr')

def candidates():
    out=[]
    for i,name in enumerate(COMPONENTS):
        w=[0.]*5;w[i]=1.;out.append({'id':name,'weights':w})
    for i in range(5):
        for j in range(i+1,5):
            for numerator in (1,2,3):
                w=[0.]*5;w[i]=numerator/4;w[j]=1-w[i]
                out.append({'id':f'{COMPONENTS[i]}_{numerator}of4__{COMPONENTS[j]}_{4-numerator}of4','weights':w})
    return out

def effective_weights(weights,available):
    w=list(weights)
    if not available:
        w[0]=0.;total=sum(w)
        if total:w=[x/total for x in w]
        else:w=[0.,1.,0.,0.,0.] # Frozen visible-support fallback: anchor-TCN.
    return w

def case_weights(records):
    strata=defaultdict(set);counts=Counter()
    for r in records:
        key=(r['pattern_id'],r['duration']);strata[r['station_id']].add(key);counts[r['station_id'],key]+=1
    return [1/len(strata)/len(strata[r['station_id']])/counts[r['station_id'],(r['pattern_id'],r['duration'])] for r in records]

def pool_quantiles(np,r,weights):
    # Same nonnegative weights for every marginal quantile; never call this a probability mixture.
    out=np.zeros((len(r['q']),5),dtype=np.float64)
    for i,w in enumerate(effective_weights(weights,r['interpolation_available'])):
        if w:out+=r['q'][:,i,:]*w
    return out

def weighted_quantile(np,values,weights,p):
    values=np.asarray(values,dtype=np.float64);weights=np.asarray(weights,dtype=np.float64)
    if not 0<=p<=1 or values.ndim!=1 or values.shape!=weights.shape or not len(values) or not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights<=0):raise ValueError('Invalid empirical calibration values/weights')
    order=np.argsort(values,kind='stable');cdf=np.cumsum(weights[order]);index=min(int(np.searchsorted(cdf,p*cdf[-1],side='left')),len(values)-1)
    return float(values[order[index]])

def adjust_intervals(np,q,iqr,delta50,delta90):
    out=q.copy();point=q[:,2]
    out[:,1]=np.minimum(point,q[:,1]-delta50*iqr);out[:,3]=np.maximum(point,q[:,3]+delta50*iqr)
    out[:,0]=np.minimum(out[:,1],q[:,0]-delta90*iqr);out[:,4]=np.maximum(out[:,3],q[:,4]+delta90*iqr)
    if not np.isfinite(out).all() or np.any(np.diff(out,axis=1)<0):raise ValueError('Invalid adjusted marginal quantiles')
    return out

def fit_group(np,records,minimum_diffusion_weight):
    grid=[c for c in candidates() if sum(c['weights'][3:])>=minimum_diffusion_weight];cw=case_weights(records);costs=[]
    for c in grid:
        costs.append(math.fsum(weight*float(np.mean(np.abs(pool_quantiles(np,r,c['weights'])[:,2]-r['target'])))/r['iqr'] for r,weight in zip(records,cw)))
    best=min(costs);ties=[i for i,v in enumerate(costs) if v<=best+1e-12]
    index=min(ties,key=lambda i:(sum(w>0 for w in grid[i]['weights']),grid[i]['id']));selected=grid[index]
    scores50=[];scores90=[];weights=[]
    for r,weight in zip(records,cw):
        q=pool_quantiles(np,r,selected['weights']);y=r['target']
        scores50.append(np.maximum(q[:,1]-y,y-q[:,3])/r['iqr']);scores90.append(np.maximum(q[:,0]-y,y-q[:,4])/r['iqr'])
        weights.append(np.full(len(y),weight/len(y),dtype=np.float64))
    weights=np.concatenate(weights)
    return {'candidate_id':selected['id'],'weights':dict(zip(COMPONENTS,selected['weights'])),
        'candidate_count':len(grid),'minimum_diffusion_weight':minimum_diffusion_weight,
        'inner_fit_nmae':costs[index],'delta50_iqr':weighted_quantile(np,np.concatenate(scores50),weights,.5),
        'delta90_iqr':weighted_quantile(np,np.concatenate(scores90),weights,.9),
        'fit_station_ids':sorted({r['station_id'] for r in records}),'selected_case_channel_count':len(records),
        'inner_scores_are_selection_and_calibration_fit_scores':True,'coverage_guarantee_claimed':False}

def score(np,y,q,iqr,*,probabilistic):
    error=q[:,2]-y
    out={'nmae':float(np.mean(np.abs(error)))/iqr,'mae_raw':float(np.mean(np.abs(error))),
        'bias_iqr':float(np.mean(error))/iqr,'bias_raw':float(np.mean(error)),
        'wis':None,'coverage50':None,'coverage90':None,'width50_iqr':None,'width90_iqr':None}
    if probabilistic:
        s50=q[:,3]-q[:,1]+4*np.maximum(q[:,1]-y,0)+4*np.maximum(y-q[:,3],0)
        s90=q[:,4]-q[:,0]+20*np.maximum(q[:,0]-y,0)+20*np.maximum(y-q[:,4],0)
        out.update(wis=float(np.mean((.5*np.abs(error)+.25*s50+.05*s90)/2.5))/iqr,
            coverage50=float(np.mean((q[:,1]<=y)&(y<=q[:,3]))),coverage90=float(np.mean((q[:,0]<=y)&(y<=q[:,4]))),
            width50_iqr=float(np.mean(q[:,3]-q[:,1]))/iqr,width90_iqr=float(np.mean(q[:,4]-q[:,0]))/iqr)
    return out

def fit_and_score(np,records):
    grouped=defaultdict(list)
    for r in records:grouped[r['outer_id'],r['parameter_code'],r['window_family']].append(r)
    parameters={'contract_id':'hybrid_quantile_pool_inner_fit_v1','component_order':list(COMPONENTS),
        'distribution':'Marginal quantile pool Q(u)=sum(w_k Q_k(u)); deterministic points are constant Q. Not a probability mixture or joint trajectory calibration.',
        'calibration':'Empirical signed interval-score quantiles on same inner development data; nested bounds forced around unchanged q50. No conformal or station-population coverage guarantee.',
        'pipelines':{},'outer_targets_used':False,'validation_used':False,'final_test_used':False}
    fitted={}
    for pipeline,minimum in (('point_pool',0.),('generative_pool',.25)):
        rows=[]
        for key,group in sorted(grouped.items()):
            if len({r['station_id'] for r in group})!=4 or any(r['station_id']==r['outer_heldout_station_id'] for r in group):raise ValueError('Outer heldout target or incomplete four-station support entered fitting')
            spec=fit_group(np,group,minimum);fitted[pipeline,key]=spec
            rows.append({'outer_id':key[0],'parameter_code':key[1],'window_family':key[2],**spec})
        parameters['pipelines'][pipeline]=rows
    scores=[]
    for r in records:
        common={k:r[k] for k in ('outer_id','inner_id','station_id','example_id','parameter_code','window_family','pattern_id','duration')}
        common.update(target_cell_count=len(r['target']),interpolation_common_support=r['interpolation_available'])
        for i,method in enumerate(COMPONENTS):
            available=method!='interpolation' or r['interpolation_available']
            scores.append({**common,'method':method,'available':available,
                **(score(np,r['target'],r['q'][:,i,:],r['iqr'],probabilistic=method.endswith('_v')) if available else dict.fromkeys(METRICS))})
        key=(r['outer_id'],r['parameter_code'],r['window_family'])
        for pipeline in ('point_pool','generative_pool'):
            spec=fitted[pipeline,key];q=pool_quantiles(np,r,[spec['weights'][c] for c in COMPONENTS])
            for name,pred in ((pipeline+'_raw',q),(pipeline+'_adjusted',adjust_intervals(np,q,r['iqr'],spec['delta50_iqr'],spec['delta90_iqr']))):
                scores.append({**common,'method':name,'available':True,**score(np,r['target'],pred,r['iqr'],probabilistic=True)})
    return parameters,scores

def aggregate(scores,*,include_common=True):
    keys=('outer_id','station_id','method','window_family','pattern_id','duration','parameter_code');groups=defaultdict(list)
    for row in scores:groups[tuple(row[k] for k in keys)].append(row)
    strata=[]
    def avg(values):
        values=[v for v in values if v is not None];return math.fsum(values)/len(values) if values else None
    for key,rows in sorted(groups.items()):
        valid=[r for r in rows if r['available']]
        strata.append({**dict(zip(keys,key)),'example_count':len(rows),'available_example_count':len(valid),
            'target_cell_count':sum(r['target_cell_count'] for r in rows),**{m:avg(r[m] for r in valid) for m in METRICS}})
    macro=[]
    for outer,method in sorted({(r['outer_id'],r['method']) for r in strata}):
        rows=[r for r in strata if r['outer_id']==outer and r['method']==method]
        stations=sorted({r['station_id'] for r in rows})
        macro.append({'outer_id':outer,'method':method,'station_ids':stations,
            'supported_station_strata':{s:sum(r['available_example_count']>0 for r in rows if r['station_id']==s) for s in stations},
            **{m:avg(avg(r[m] for r in rows if r['station_id']==s) for s in stations) for m in METRICS}})
    summary={'inner_development_station_macro':macro,
        'interpretation':'Selection/calibration fit diagnostics. Not an independent hybrid performance or station-population CI.',
        'outer_hybrid_quality_evaluated':False,'confidence_intervals_computed':False}
    if include_common:
        _,common=aggregate([r for r in scores if r['interpolation_common_support']],include_common=False)
        summary['common_interpolation_support_station_macro']=common['inner_development_station_macro']
    return strata,summary
