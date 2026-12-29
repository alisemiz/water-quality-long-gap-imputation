"""Evaluate a seasonal multivariate statistical baseline on the same masks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
from pathlib import Path

import numpy as np

import four_goal_fusion_v15 as fusion
import seasonal_var_baseline_v15 as var

ev = fusion.ev
OUT = ev.ROOT / 'data/interim/modeling/reports/seasonal_var_baseline_v15'


def bindings():
    return {'runner': ev.sha(Path(__file__)), 'baseline': ev.sha(Path(var.__file__)),
            'forecasts': ev.sha(ev.OUT/'forecast_hashes.json'), 'plan': ev.sha(ev.OUT/'plan.json')}


def prepare():
    ev.save(OUT/'plan.json', {'bindings': bindings(), 'ridge': .05, 'covariance_shrinkage': .1,
        'scope': 'Seasonal VAR(1) and Kalman smoothing. Fit visible observations only.'})
    print('VAR plan frozen')


def run():
    assert ev.read(OUT/'plan.json')['bindings'] == bindings()
    cfg = ev.read(ev.forecast.CFG); hashes = ev.read(ev.OUT/'forecast_hashes.json')['files']
    _, centers, scales = ev.forecast.v7.environment(); floor = -centers/scales
    rows, receipts = [], []
    for w in ev.read(ev.OUT/'plan.json')['windows']:
        path = ev.ROOT/cfg['cohort']/'windows'/(w['id']+'.npz'); assert ev.sha(path)==w['sha256']
        with np.load(path, allow_pickle=False) as f: z=(f['values']-centers)/scales
        for frac in cfg['fractions']:
            n=round(len(z)*frac); left=(len(z)-n)//2; ti=np.arange(left,left+n)
            for label in [f'single_{ch}' for ch in range(5)]+['all_hidden']:
                channels = list(range(5)) if label=='all_hidden' else [int(label[-1])]
                hidden=np.zeros_like(z, dtype=bool); hidden[np.ix_(ti, channels)]=True
                pred, info=var.predict(z, hidden)
                name=f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'
                assert ev.sha(ev.OUT/name)==hashes[name]
                with np.load(ev.OUT/name, allow_pickle=False) as f: target=f['target']
                file=OUT/name; file.parent.mkdir(parents=True,exist_ok=True)
                values=pred[np.ix_(ti,channels)]
                if file.exists():
                    with np.load(file,allow_pickle=False) as f: assert np.array_equal(f['prediction'],values)
                else: np.savez_compressed(file,prediction=values)
                receipts.append({'file':name,'sha256':ev.sha(file),**info})
                for j,ch in enumerate(channels):
                    visible=np.ones(len(z),bool);visible[ti]=False
                    lo,hi=np.quantile(z[visible & np.isfinite(z[:,ch]),ch],[.1,.9])
                    met=ev.metric(ev.project(values[:,j],ch,floor),target[:,j],lo,hi,scales[ch])
                    rows.append({'station':w['station'],'window':w['id'],'fraction':frac,
                        'scenario':'all_hidden' if label=='all_hidden' else 'single',
                        'channel':ev.CODES[ch],'method':'seasonal_var',**met})
        print('VAR',w['id'],flush=True)
    fields=('nmae','mae_raw','peak_error','dip_error','peak_time_hours','dip_time_hours',
            'high_duration_hours','low_duration_hours','variance_error','variance_ratio')
    ev.save(OUT/'scores.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'receipts':receipts,'rows':rows,
        'summary':ev.summarize(rows,('scenario','channel','method'),fields)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
