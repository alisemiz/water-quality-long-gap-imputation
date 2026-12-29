"""Independently reconstruct V22 primary and sensor contrasts from saved features."""
from collections import defaultdict
from pathlib import Path

import numpy as np

import expert_sensor_v22 as m


def run():
    ev=m.ev;plan=m.check_final();scores=ev.read(m.OUT/'scores.json')
    assert plan['freeze_script']==ev.sha(m.ROOT/'src/modeling/freeze_expert_sensor_v22.py')
    assert plan['cohort_audit']==ev.sha(m.COHORT/'verification.json')
    assert scores['plan']==ev.sha(m.OUT/'final_plan.json')
    assert scores['features']==ev.sha(m.OUT/'final/feature_hashes.json')
    hashes=ev.read(m.OUT/'final/feature_hashes.json')['files']
    frozen=ev.read(m.OUT/'frozen_weights.json')
    assert frozen['plan']==ev.sha(m.OUT/'dev_plan.json')
    weights=np.array(frozen['weights']['sparse'])
    full=np.array(frozen['weights']['full_four'])
    assert np.isclose(weights.sum(),1) and np.isclose(full.sum(),1)
    assert np.all(full[1:]>=ev.read(m.CFG)['full_expert_floor']-1e-12)
    _,centers,scales=ev.forecast.v7.environment();lower=-centers[2]/scales[2]
    values=defaultdict(list);count=0
    for w in ev.read(m.COHORT/'cohort_freeze.json')['windows']:
        src=m.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(src)==w['sha256']
        with np.load(src,allow_pickle=False) as f:y=(f['values'][:,2]-centers[2])/scales[2]
        for frac in ev.read(m.CFG)['fractions']:
            length=round(len(y)*frac);left=(len(y)-length)//2;ti=np.arange(left,left+length)
            for scenario in m.SCENARIOS:
                name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz"
                path=m.OUT/'final'/name;assert ev.sha(path)==hashes[name]
                with np.load(path,allow_pickle=False) as f:
                    assert np.array_equal(ti,f['time'])
                    x=np.maximum(f['x'],lower)
                ok=np.isfinite(y[ti]);target=y[ti][ok]
                pred=sum(weights[i]*x[ok,col] for i,col in enumerate((0,3,4,5,6)))
                values[(w['station'],scenario,'selected')].append(float(np.mean(np.abs(pred-target))))
                values[(w['station'],scenario,'seasonal_var')].append(float(np.mean(np.abs(x[ok,0]-target))))
                count+=1
    means={k:float(np.mean(v)) for k,v in values.items()}
    stations=sorted({s for s,_,_ in means})
    d=[means[s,'single','seasonal_var']-means[s,'single','selected'] for s in stations]
    actual=scores['contrasts']['selected_vs_seasonal_var']
    assert abs(np.mean(d)-actual['mean_difference'])<1e-10
    assert sum(x>0 for x in d)==actual['positive']
    for scenario in m.SCENARIOS:
        if scenario=='single':continue
        for method in ('selected','seasonal_var'):
            d=[means[s,scenario,method]-means[s,'single',method] for s in stations]
            actual=scores['sensor_contrasts'][method+'_'+scenario]
            assert abs(np.mean(d)-actual['mean_difference'])<1e-10
            assert sum(x>0 for x in d)==actual['positive']
    ev.save(m.OUT/'independent_audit.json',{'status':'passed','cases':count,'stations':len(stations),
        'scores':ev.sha(m.OUT/'scores.json'),'plan':ev.sha(m.OUT/'final_plan.json'),
        'script':ev.sha(Path(__file__)),'primary_and_all_sensor_contrasts_reconstructed':True})
    print('V22 independent audit passed',count,len(stations),flush=True)


if __name__=='__main__':run()
