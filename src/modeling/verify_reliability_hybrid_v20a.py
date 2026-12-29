"""Independent checks of V20a masks, visible-only baselines and primary scores."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import reliability_hybrid_v20a as v

ev=v.ev
OUT=v.OUT


def plan():
    return {'script':ev.sha(Path(__file__)),'model':ev.sha(Path(v.__file__)),
        'scope':'Verify mask alignment, visible-only interpolation and daily medians, '
                'and independently recalculate primary scores.'}


def prepare():
    ev.save(OUT/'verification_plan.json',plan())


def run():
    assert ev.read(OUT/'verification_plan.json')==plan()
    assert ev.read(OUT/'final_plan.json')['bindings']==v.final_bindings()
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    cohort=ev.read(v.COHORT/'cohort_freeze.json')
    windows={w['id']:w for w in cohort['windows']}
    hashes=ev.read(OUT/'final/feature_hashes.json')['files']
    hp=ev.read(OUT/'frozen_gate.json')['parameters'];cfg=ev.read(v.CFG)
    station_loss=defaultdict(list);checked=0
    for wid,w in windows.items():
        source=v.COHORT/'windows'/(wid+'.npz');assert ev.sha(source)==w['sha256']
        with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,channels,ti,mask in v.cases(w):
            path=v.feature_file(OUT/'final',w,frac,scenario)
            assert ev.sha(path)==hashes[str(path.relative_to(OUT/'final')).replace('\\','/')]
            with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
            pm,pt=v.pseudo_mask(mask)
            assert np.array_equal(d['time'],ti) and np.array_equal(d['pseudo_time'],pt)
            assert np.allclose(d['y'],z[np.ix_(ti,channels)],equal_nan=True)
            assert np.allclose(d['pseudo_y'],z[np.ix_(pt,channels)],equal_nan=True)
            checks=[(mask,ti,d['x'])]
            for ix,part in enumerate(np.split(pt,2)):
                hidden=mask.copy();hidden[np.ix_(part,channels)]=True
                length=len(part);checks.append((hidden,part,d['pseudo_x'][ix*length:(ix+1)*length]))
            for hidden,t,x in checks:
                for j,ch in enumerate(channels):
                    visible=np.where(hidden[:,ch],np.nan,z[:,ch]);obs=np.flatnonzero(np.isfinite(visible))
                    interp=np.interp(t,obs,visible[obs])
                    assert np.allclose(interp,x[:,j,1],atol=1e-9)
                    daily=np.empty(len(t))
                    for slot in np.unique(t%96):
                        vals=visible[(np.arange(len(z))%96)==slot];vals=vals[np.isfinite(vals)]
                        daily[t%96==slot]=np.median(vals) if len(vals) else interp[t%96==slot]
                    assert np.allclose(daily,x[:,j,2],atol=1e-9)
            if scenario=='single':
                ch=2;length=cfg['pseudo_days']*96;errs=[]
                for start in (0,length):
                    x=d['pseudo_x'][start:start+length,0,:].copy()
                    y=d['pseudo_y'][start:start+length,0]
                    if ch in (1,2,4):x=np.maximum(x,floor[ch])
                    valid=np.isfinite(y)&np.isfinite(x).all(axis=1)
                    if valid.sum()<cfg['minimum_pseudo_points_per_gap']:break
                    errs.append(np.abs(x[valid]-y[valid,None]).mean(axis=0))
                param=hp['single|2']
                if len(errs)<2 or param['rho']==1:weights=np.array([1.,0,0,0,0,0,0])
                else:
                    e=np.median(np.stack(errs),axis=0);rho=param['rho']
                    ratio=np.clip(np.log((e+cfg['epsilon'])/(e[0]+cfg['epsilon'])),
                                  -cfg['log_ratio_clip'],cfg['log_ratio_clip'])
                    weights=np.r_[rho,np.full(6,(1-rho)/6)]*np.exp(-param['tau']*ratio)
                    weights/=weights.sum()
                x=np.maximum(d['x'][:,0,:],floor[ch]);y=d['y'][:,0];valid=np.isfinite(y)
                station_loss[w['station']].append((float(np.abs((x@weights)[valid]-y[valid]).mean()),
                    float(np.abs(x[valid,0]-y[valid]).mean())))
            checked+=1
    scores=ev.read(OUT/'final_scores.json')
    for i,method in enumerate(('reliable_hybrid','seasonal_var')):
        actual=np.mean([np.mean([r[i] for r in vals]) for vals in station_loss.values()])
        expected=next(r['nmae'] for r in scores['summary'] if r['scenario']=='single' and
                      r['channel']=='00300' and r['method']==method)
        assert abs(actual-expected)<1e-10,(method,actual,expected)
    for r in ev.read(OUT/'frozen_gate.json')['selection']:
        assert r['heldout'] is None or r['heldout'] not in r['training_stations']
    ev.save(OUT/'verification.json',{'plan':ev.sha(OUT/'verification_plan.json'),
        'scores':ev.sha(OUT/'final_scores.json'),'cases_verified':checked,
        'primary_stations':len(station_loss),'status':'passed'})
    print('V20a verification passed',checked)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
