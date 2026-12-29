"""Read-only source and score replay for V13."""
import gzip
import hashlib
import itertools
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/interim/modeling/reports/four_goal_evidence_v13'
RAW=ROOT/'data/raw/research_v13'


def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dt(s): return datetime.fromisoformat(s.replace('Z','+00:00')).astimezone(timezone.utc)
def close(a,b): assert np.isclose(a,b,rtol=1e-9,atol=1e-10),(a,b)


def run():
    plan=read(OUT/'plan.json'); hashes=read(OUT/'forecast_hashes.json'); scores=read(OUT/'scores.json')
    assert hashes['manifest_sha256']==sha(OUT/'forecast_manifest.json')
    assert scores['forecast_hashes_sha256']==sha(OUT/'forecast_hashes.json')
    assert scores['analysis_plan_sha256']==sha(OUT/'analysis_plan.json')
    for name,h in hashes['files'].items(): assert sha(OUT/name)==h
    from four_goal_forecasts_v13 import v7
    bundle=v7.v5.v4.v3.BUNDLE; config=read(bundle/'config/model_bundle.json')
    for name,h in read(bundle/'bundle_manifest.json')['file_sha256'].items(): assert sha(bundle/name)==h
    codes=['00010','00095','00300','00400','63680']; kinds=['anchor_tcn','anchor_v','anchor_bigru','anchor_patch_transformer']
    centers=np.array([config['scaler_parameters'][c]['center'] for c in codes])
    scales=np.array([config['scaler_parameters'][c]['scale'] for c in codes])
    weights={g['parameter_code']:np.array([g['weights'][k] for k in kinds]) for g in config['fusion_rules']['groups']
             if g['window_family']=='long'}
    rows={(r['window'],r['fraction'],r['scenario'],r['channel'],r['method']):r for r in scores['rows']}
    assert len(rows)==len(scores['rows'])
    checked=0
    for w in plan['windows']:
        path=ROOT/read(ROOT/'configs/modeling/four_goal_evidence_v13.json')['cohort']/'windows'/(w['id']+'.npz')
        assert sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac in (.4,.5,.6):
            n=round(len(z)*frac); left=(len(z)-n)//2; ti=np.arange(left,left+n)
            labels=[f'single_{ch}' for ch in range(5)]+['all_hidden']
            if plan['ablation_blocks'][w['station']]==w['id']: labels += [f'do_without_{ch}' for ch in (0,1,3,4)]
            for label in labels:
                name=f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'
                with np.load(OUT/name,allow_pickle=False) as f:
                    assert np.array_equal(f['time'],ti)
                    x=f['experts']; a=f['anchor']; y=f['target']; channels=f['channels']
                for j,ch in enumerate(channels):
                    assert np.allclose(y[:,j],z[ti,ch],equal_nan=True)
                    obs=np.flatnonzero(np.isfinite(z[:,ch])&~np.isin(np.arange(len(z)),ti))
                    anchor=np.interp(ti,obs,z[obs,ch]); assert np.allclose(a[:,j],anchor,atol=1e-6)
                    candidates={'interpolation':anchor,'equal_four':np.mean(x[:,:,j],axis=0),
                                'v1_long_weights':sum(weights[codes[ch]][k]*x[k,:,j] for k in range(4))}
                    for method,p in candidates.items():
                        if ch in (1,2,4):p=np.maximum(p,-centers[ch]/scales[ch])
                        valid=np.isfinite(y[:,j]); err=np.mean(np.abs(p[valid]-y[valid,j]))
                        row=rows[(w['id'],frac,label,codes[ch],method)]
                        close(err,row['nmae']);close(err*scales[ch],row['mae_raw']);checked+=1
    inventory=read(OUT/'context_inventory.json'); raw_checks=0
    windows={w['id']:w for w in plan['windows']}
    for r in inventory['records']:
        if r['status']!='available':continue
        w=windows[r['window']]; start=dt(w['start_utc']); x=np.full(2880,np.nan); seen=set(); dup=set()
        for page,h in enumerate(r['receipts']):
            p=RAW/'observations'/r['window']/r['code']/f'page_{page:02d}.json.gz'
            assert sha(p)==h;raw_checks+=1
            for f in json.loads(gzip.decompress(p.read_bytes()))['features']:
                v=f['properties']; offset=(dt(v['time'])-start).total_seconds()
                if not 0<=offset<2880*900 or offset%900:continue
                i=int(offset//900)
                if i in seen:dup.add(i)
                seen.add(i)
                if v.get('approval_status')!='Approved' or v.get('qualifier') not in (None,'',[]):continue
                try: value=float(v['value'])
                except (ValueError,TypeError):continue
                if np.isfinite(value):x[i]=value
        if dup:x[list(dup)]=np.nan
        p=OUT/'context'/f'{r["window"]}_{r["code"]}.npz';assert sha(p)==r['sha256']
        with np.load(p,allow_pickle=False) as f:assert np.array_equal(x,f['values'],equal_nan=True)
    context=read(OUT/'context_physics_scores.json')
    for fold in context['folds']:assert fold['heldout'] not in fold['training_stations']
    result={'status':'passed','forecast_files':len(hashes['files']),'point_score_replays':checked,
            'context_raw_pages_replayed':raw_checks,'context_folds':len(context['folds']),
            'bundle_verified':True,'scores_sha256':sha(OUT/'scores.json'),
            'context_scores_sha256':sha(OUT/'context_physics_scores.json')}
    p=OUT/'independent_audit.json';b=(json.dumps(result,indent=2)+'\n').encode()
    if p.exists():assert p.read_bytes()==b
    else:p.write_bytes(b)
    print(json.dumps(result,indent=2))


if __name__=='__main__':run()
