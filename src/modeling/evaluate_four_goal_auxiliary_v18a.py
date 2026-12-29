"""V18a auxiliary evaluation with the V17 six-component design restored."""
from evaluate_four_goal_final_v18 import *

def auxiliary():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==final.bindings()
    hashes=ev.read(OUT/'forecast_hashes.json')['files']
    _,hybrid,_,_=load_weights()
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    context_plan=ev.read(ctx.OUT/'plan.json')
    inventory=ev.read(ctx.OUT/'inventory.json')
    assert inventory['plan']==ev.sha(ctx.OUT/'plan.json')
    cwin={w['id']:w for w in context_plan['windows']}
    cinv={r['window']:r for r in inventory['records']}
    calibrations={r['scope']:r for r in ev.read(REPORTS/'four_goal_physics_v17/frozen_context.json')['calibrations']}
    libdir=REPORTS/'residual_ensemble_v16b'
    lm=ev.read(libdir/'library_manifest.json');assert ev.sha(libdir/'residual_library.npz')==lm['sha256']
    with np.load(libdir/'residual_library.npz',allow_pickle=False) as f:library=f['paths']
    libstations=sorted({k[0] for k in lm['keys']})
    assert not set(libstations)&set(plan['stations'])
    weather.RAW=ctx.RAW/'weather'
    cfg=ev.read(physics.CFG);rows=[];support=[];prob=[];joint=[]
    for w in ev.read(final.COHORT/'cohort_freeze.json')['windows']:
        wid=w['id'];cw=cwin[wid];ci=cinv[wid]
        path=final.COHORT/'windows'/(wid+'.npz');assert ev.sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:physical=f['values']
        z=(physical-centers)/scales
        weather_values=None
        if ci['weather']['status']=='available':
            assert ev.sha(weather.RAW/(wid+'.json'))==ci['weather']['sha256']
            p,air,rain=weather.weather(wid,datetime.fromisoformat(cw['start']))
            sat=weather.saturation(physical[:,0],p,physical[:,1])
            weather_values=(p,air,rain,sat)
        qh=[]
        for code in ('00060','00065'):
            if ci[code]['status']!='available':qh.append(None);continue
            hp=ctx.OUT/'hydrology'/(wid+'_'+code+'.npz')
            assert ev.sha(hp)==ci[code]['sha256']
            with np.load(hp,allow_pickle=False) as f:qh.append(f['values'])
        for frac,label,hidden,ti,channels in final.cases(w,plan):
            if label=='single_2':
                name=f'forecasts/{wid}_{frac:.1f}_{label}.npz'
                r=read_forecast(name,hashes);a=r['anchor'][:,0];y=r['target'][:,0]
                daily=ev.daily(z,2,ti);daily=np.where(np.isfinite(daily),daily,a)
                design=np.column_stack([a,daily,r['var'][:,0],*r['experts'][:,:,0]])
                base=design@np.array(hybrid['2|single']['four_plus_var'])
                outside=~hidden[:,2]
                q=context.standardized(qh[0],outside,True,cfg['feature_clip']) if qh[0] is not None else None
                h=context.standardized(qh[1],outside,False,cfg['feature_clip']) if qh[1] is not None else None
                clip=lambda v:np.clip(v,-cfg['feature_clip'],cfg['feature_clip'])
                for scope in ('weather','hydrology'):
                    raw=None;satgap=None
                    if scope=='weather' and weather_values is not None:
                        p,air,rain,sat=weather_values
                        raw=np.column_stack([np.log1p(np.maximum(rain[ti],0)),clip((p[ti]-1013.25)/20),
                                             clip((air[ti]-physical[ti,0])/10)])
                        satgap=sat[ti]
                    elif scope=='hydrology' and q is not None and h is not None:
                        raw=np.column_stack([q[ti],h[ti]])
                    valid=np.isfinite(y)
                    if raw is None:
                        support.append({'window':wid,'fraction':frac,'scope':scope,'coverage':0.0});continue
                    valid &= np.all(np.isfinite(raw),axis=1)
                    if satgap is not None:valid &= np.isfinite(satgap)
                    coverage=float(valid.mean())
                    support.append({'window':wid,'fraction':frac,'scope':scope,'coverage':coverage})
                    if coverage<cfg['minimum_context_coverage']:continue
                    cal=calibrations[scope]
                    cb=np.column_stack([a,daily,*r['experts'][:,:,0]])@np.array(cal['base_weights'])
                    g={'anchor':a,'daily':daily,'context':raw,'sat':satgap,'scope':scope}
                    predictions={'interpolation':a,'point_fusion':cb}
                    for method,use in [('no_context',False),('with_context',True)]:
                        if satgap is None and use:
                            features=np.column_stack([np.ones(len(cb)),cb-a,daily-a,raw])
                        else:features=physics.features(g,cb,use)
                        predictions[method]=cb+features@np.array(cal['coefficients'][method])
                    for method,pred in predictions.items():
                        rows.append({'station':w['station'],'window':wid,'fraction':frac,'scope':scope,
                            'method':method,'nmae':float(np.abs(np.maximum(pred[valid],floor[2])-y[valid]).mean())})
            if label=='all_hidden' and frac==.5 and plan['pattern_windows'][w['station']]==wid:
                name=f'forecasts/{wid}_{frac:.1f}_{label}.npz';r=read_forecast(name,hashes)
                a=r['anchor'];y=r['target'];x=r['experts'];vp=r['var']
                center=[]
                for ch in range(5):
                    daily=ev.daily(z,ch,ti);daily=np.where(np.isfinite(daily),daily,a[:,ch])
                    design=np.column_stack([a[:,ch],daily,vp[:,ch],*x[:,:,ch]])
                    center.append(design@np.array(hybrid[f'{ch}|all_hidden']['four_plus_var']))
                center=np.column_stack(center)
                seed=int(hashlib.sha256(f'20261226|{wid}'.encode()).hexdigest()[:16],16)
                rng=np.random.default_rng(seed);samples=[]
                for _ in range(32):
                    station=libstations[rng.integers(len(libstations))]
                    options=[i for i,k in enumerate(lm['keys']) if k[0]==station]
                    idx=options[rng.integers(len(options))]
                    shift=int(rng.integers(len(center)//96))*96
                    samples.append(center+np.roll(library[idx],shift,axis=0))
                ensemble=np.stack(samples)
                point=np.repeat(center[None],32,axis=0)
                for method,samples in [('residual_paths',ensemble),('point_mass',point)]:
                    for ch in (1,2,4):samples[:,:,ch]=np.maximum(samples[:,:,ch],floor[ch])
                    local,js=residual.metrics(samples,y)
                    for r in local:prob.append({'station':w['station'],'window':wid,'method':method,**r})
                    joint.append({'station':w['station'],'window':wid,'method':method,**js})
    fields=('crps','coverage_0.5','coverage_0.8','coverage_0.95','width_0.5','width_0.8','width_0.95',
            'peak_crps','dip_crps','variance_crps')
    for r in prob:
        for field in fields:r.setdefault(field,None)
    ev.save(OUT/'auxiliary.json',{'plan':ev.sha(OUT/'plan.json'),'context_inventory':ev.sha(ctx.OUT/'inventory.json'),
        'context_rows':rows,'context_support':support,
        'context_summary':ev.summarize(rows,('scope','method'),('nmae',)),
        'probability_rows':prob,'probability_summary':ev.summarize(prob,('method','channel'),fields),
        'joint_summary':ev.summarize(joint,('method',),('energy','variogram')),
        'scope':'Context is evaluated on common support. Residual ensembles use development paths only, '
                'with whole-day shifts and 32 draws on one preselected block per station.'})
    print('V18 context and ensemble scored',len(rows),len(prob),flush=True)


if __name__=='__main__':
    auxiliary()
