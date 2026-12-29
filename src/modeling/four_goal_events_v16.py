"""Event-sensitive fusion candidate selection using development stations only."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')

import argparse
from pathlib import Path

import numpy as np

import four_goal_fusion_v15 as fusion
from event_detection_v13 import detection

ev=fusion.ev
ROOT=ev.ROOT
CFG=ROOT/'configs/modeling/four_goal_events_v16.json'
OUT=ROOT/'data/interim/modeling/reports/four_goal_events_v16'


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),
            'fusion':ev.sha(fusion.OUT/'frozen_weights.json'),'fusion_script':ev.sha(Path(fusion.__file__)),
            'forecasts':ev.sha(ev.OUT/'forecast_hashes.json')}


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),'scope':'Fixed candidate bank and event loss. '
            'Select on development stations only, with station holdouts for exploratory assessment.'})
    print('V16 plan frozen')


def bank(point):
    cfg=ev.read(CFG); rng=np.random.default_rng(cfg['seed']); floor=cfg['expert_floor']
    raw=rng.dirichlet(np.full(6,.7),size=cfg['candidate_count'])
    lower=np.array([0,0,floor,floor,floor,floor])
    return np.vstack([lower+(1-lower.sum())*raw, np.array(point),
                      lower+(1-lower.sum())/6*np.ones(6)])


def losses(groups, candidates):
    coeff=ev.read(CFG)['weights']; counts={s:sum(g['station']==s for g in groups) for s in {g['station'] for g in groups}}
    total=np.zeros(len(candidates))
    for g in groups:
        valid=g['valid']; x=g['x'][valid]; y=g['y'][valid]; t=np.flatnonzero(valid)
        p=x @ candidates.T; n=len(g['y'])
        terms={'point':np.mean(np.abs(p-y[:,None]),axis=0),
            'peak':np.abs(p.max(axis=0)-y.max()),'dip':np.abs(p.min(axis=0)-y.min()),
            'spread':np.abs(p.std(axis=0)-y.std()),
            'peak_time':np.abs(t[p.argmax(axis=0)]-t[y.argmax()])/n,
            'dip_time':np.abs(t[p.argmin(axis=0)]-t[y.argmin()])/n,
            'high_fraction':np.abs((p>g['hi']).mean(axis=0)-(y>g['hi']).mean()),
            'low_fraction':np.abs((p<g['lo']).mean(axis=0)-(y<g['lo']).mean())}
        total+=sum(coeff[k]*v for k,v in terms.items())/(len(counts)*counts[g['station']])
    return total


def run():
    assert ev.read(OUT/'plan.json')['bindings']==bindings()
    groups=fusion.dev_groups(); stations=sorted({g['station'] for g in groups})
    points=ev.read(fusion.OUT/'frozen_weights.json')['weights']
    folds,rows,frozen=[],[],{}
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    for ch in range(5):
        for scenario in ('single','all_hidden'):
            selected=[g for g in groups if g['channel']==ch and g['scenario']==scenario]
            for held in [*stations,None]:
                train=[g for g in selected if g['station']!=held]
                # The point solution is trained on the same fold as the event candidate.
                if held is None: point=points[f'{ch}|{scenario}']['fit_full']
                else: point=fusion.fit(train,tuple(range(4)))[0]
                candidates=bank(point); loss=losses(train,candidates); best=int(np.argmin(loss)); w=candidates[best]
                folds.append({'heldout':held,'training_stations':sorted({g['station'] for g in train}),
                    'channel':ch,'scenario':scenario,'candidate_index':best,'training_loss':float(loss[best]),
                    'weights':w.tolist()})
                if held is None: frozen[f'{ch}|{scenario}']=w.tolist();continue
                for g in (g for g in selected if g['station']==held):
                    p=ev.project(g['x']@w,ch,floor); met=ev.metric(p,g['y'],g['lo'],g['hi'],scales[ch])
                    row={'station':held,'window':g['window'],'fraction':g['fraction'],'scenario':scenario,
                         'channel':ev.CODES[ch],'method':'event_fusion',**met}
                    for side,threshold in [('high',g['hi']),('low',g['lo'])]:
                        det=detection(p,g['y'],threshold,side=='high')
                        row.update({side+'_'+k:v for k,v in det.items()})
                    rows.append(row)
            print('V16 fit',ch,scenario,flush=True)
    fields=('nmae','peak_error','dip_error','peak_time_hours','dip_time_hours','high_duration_hours',
            'low_duration_hours','variance_error','variance_ratio','high_event_f1','low_event_f1')
    ev.save(OUT/'frozen_weights.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'weights':frozen,
        'training_stations':stations})
    ev.save(OUT/'scores.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'folds':folds,'rows':rows,
        'summary':ev.summarize(rows,('scenario','channel','method'),fields),
        'scope':'Exploratory station holdouts. Event F1 undefined when both event sets are empty.'})
    print('V16 complete',len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
