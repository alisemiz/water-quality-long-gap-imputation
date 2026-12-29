"""Keep the frozen best point; compare pooled versus station-guarded90 widths."""
from collections import defaultdict
from hybrid_quantile_pool_development_v1 import COMPONENTS,case_weights,pool_quantiles,weighted_quantile,adjust_intervals

METHODS=('centered_raw','centered_pooled_adjusted','centered_station_guard_adjusted')

def center_shape(np,point,shape):
    if point.shape!=shape.shape or point.ndim!=2 or point.shape[1]!=5:raise ValueError('Expected matching five-quantile forecasts')
    out=shape-shape[:,2:3]+point[:,2:3];out[:,2]=point[:,2]
    if not np.isfinite(out).all() or np.any(np.diff(out,axis=1)<0):raise ValueError('Centered marginal quantiles invalid')
    return out

def inner_shape(np,record,parameters):
    key=record['outer_id'],record['parameter_code'],record['window_family'];out=[]
    for pipeline in ('point_pool','generative_pool'):
        spec=next(s for s in parameters['pipelines'][pipeline] if (s['outer_id'],s['parameter_code'],s['window_family'])==key)
        if record['station_id'] not in spec['fit_station_ids'] or record['station_id']==record['outer_heldout_station_id']:raise PermissionError('Wrong inner recalibration station')
        out.append(pool_quantiles(np,record,[spec['weights'][c] for c in COMPONENTS]))
    return center_shape(np,*out)

def fit_intervals(np,records,parameters):
    grouped=defaultdict(list)
    for r in records:grouped[r['outer_id'],r['parameter_code'],r['window_family']].append(r)
    fitted=[]
    for key,group in sorted(grouped.items()):
        if len({r['station_id'] for r in group})!=4 or any(r['station_id']==r['outer_heldout_station_id'] for r in group):raise PermissionError('Recalibration requires four inner stations excluding outer heldout')
        weights=case_weights(group);a50=[];a90=[];w=[];station_scores=defaultdict(list);station_weights=defaultdict(list)
        for r,weight in zip(group,weights):
            q=inner_shape(np,r,parameters);y=r['target'];s50=np.maximum(q[:,1]-y,y-q[:,3])/r['iqr'];s90=np.maximum(q[:,0]-y,y-q[:,4])/r['iqr']
            cell_weight=np.full(len(y),weight/len(y),dtype=np.float64);a50.append(s50);a90.append(s90);w.append(cell_weight)
            station_scores[r['station_id']].append(s90);station_weights[r['station_id']].append(cell_weight)
        w=np.concatenate(w);d50=weighted_quantile(np,np.concatenate(a50),w,.5);d90=weighted_quantile(np,np.concatenate(a90),w,.9)
        by_station={s:weighted_quantile(np,np.concatenate(v),np.concatenate(station_weights[s]),.9) for s,v in sorted(station_scores.items())}
        fitted.append({'outer_id':key[0],'parameter_code':key[1],'window_family':key[2],
            'delta50_iqr':d50,'delta90_pooled_iqr':d90,'delta90_station_guard_iqr':max(d90,*by_station.values()),
            'delta90_by_inner_station':by_station,'fit_station_ids':sorted(station_scores),'case_channel_count':len(group),
            'coverage_guarantee_claimed':False})
    if len(fitted)!=75:raise ValueError('Expected75 fixed outer/channel/family interval groups')
    return {'contract_id':'centered_marginal_uncertainty_fit_v2','groups':fitted,'base_weights_refitted':False,
        'outer_targets_used_for_fit':False,'calibration_is_empirical_not_conformal':True,'validation_used':False,'final_test_used':False}

def apply_intervals(np,point,shape,iqr,spec):
    q=center_shape(np,point,shape)
    pooled=adjust_intervals(np,q,iqr,spec['delta50_iqr'],spec['delta90_pooled_iqr'])
    guarded=adjust_intervals(np,q,iqr,spec['delta50_iqr'],spec['delta90_station_guard_iqr'])
    if np.any(guarded[:,0]>pooled[:,0]) or np.any(guarded[:,4]<pooled[:,4]):raise AssertionError('Station guard narrowed the90 interval')
    for out in (q,pooled,guarded):
        if not np.array_equal(out[:,2],point[:,2]):raise AssertionError('Point forecast changed')
    return dict(zip(METHODS,(q,pooled,guarded)))
