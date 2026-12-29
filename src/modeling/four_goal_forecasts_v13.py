"""Matched multi-channel forecasts for the V13 exploratory evidence study."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import partial_context_distribution_v7 as v7

ROOT = v7.ROOT
CFG = ROOT/'configs/modeling/four_goal_evidence_v13.json'
OUT = ROOT/'data/interim/modeling/reports/four_goal_evidence_v13'
SRC = ROOT/'data/interim/modeling/reports/independent_oxygen_validation_v10d'
read, save, sha = v7.read, v7.save, v7.digest


def bindings():
    cfg=read(CFG); cohort=ROOT/cfg['cohort']
    return {'config':sha(CFG),'script':sha(Path(__file__)),'plan':sha(OUT/'plan.json'),
            'cohort':sha(cohort/'cohort_freeze.json'),'source_forecasts':sha(SRC/'forecast_hashes.json'),
            'bundle':sha(v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def cases(cfg, plan):
    for w in plan['windows']:
        for frac in cfg['fractions']:
            for ch in range(5):
                yield w, frac, f'single_{ch}', [ch], [ch]
            yield w, frac, 'all_hidden', list(range(5)), list(range(5))
            if plan['ablation_blocks'][w['station']]==w['id']:
                for ch in (0,1,3,4):
                    yield w, frac, f'do_without_{ch}', [2,ch], [2]


def prepare():
    cfg=read(CFG); cohort=ROOT/cfg['cohort']; plan=read(OUT/'plan.json')
    for w in plan['windows']: assert sha(cohort/'windows'/(w['id']+'.npz'))==w['sha256']
    bundle=v7.v5.v4.v3.BUNDLE
    for name,h in read(bundle/'bundle_manifest.json')['file_sha256'].items(): assert sha(bundle/name)==h
    save(OUT/'forecast_manifest.json',{'bindings':bindings(),'case_count':sum(1 for _ in cases(cfg,plan)),
         'scope':'Retrospective matched masks; four frozen experts, four diffusion draws.'})
    print('Forecast plan frozen',sum(1 for _ in cases(cfg,plan)),flush=True)


def infer():
    cfg=read(CFG); plan=read(OUT/'plan.json'); fm=read(OUT/'forecast_manifest.json')
    assert fm['bindings']==bindings()
    config,centers,scales=v7.environment(); bundle=v7.v5.v4.v3.BUNDLE
    for name,h in read(bundle/'bundle_manifest.json')['file_sha256'].items(): assert sha(bundle/name)==h
    torch.set_num_threads(2); seed=read(v7.v5.CFG)['seed']; torch.manual_seed(seed)
    models=v7.v5.v4.v3.runtime.load_models(torch,bundle,config,'cpu')
    source_hashes=read(SRC/'forecast_hashes.json')['files']; hashes={}
    cohort=ROOT/cfg['cohort']; last=None
    for w,frac,label,hidden,targets in cases(cfg,plan):
        name=f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'; path=OUT/name
        receipt=path.with_suffix('.receipt.json')
        if path.exists() and receipt.exists():
            r=read(receipt); assert r['sha256']==sha(path) and r['manifest_sha256']==sha(OUT/'forecast_manifest.json')
            hashes[name]=r['sha256']; continue
        if path.exists() or receipt.exists(): raise FileExistsError(path)
        if last!=w['id']:
            src=cohort/'windows'/(w['id']+'.npz'); assert sha(src)==w['sha256']
            with np.load(src,allow_pickle=False) as f: z=(f['values']-centers)/scales
            last=w['id']
        n=round(len(z)*frac); left=(len(z)-n)//2; ti=np.arange(left,left+n)
        if label=='single_2':
            source=f'forecasts/{w["id"]}_{frac:.1f}_target_only.npz'
            assert sha(SRC/source)==source_hashes[source]
            with np.load(SRC/source,allow_pickle=False) as f:
                experts=f['experts'][:,:,None]; anchor=f['anchor'][:,None]; target=f['target'][:,None]
                assert np.array_equal(f['time'],ti)
        else:
            mask=np.zeros_like(z,dtype=bool); mask[left:left+n,hidden]=True
            natural=~np.isfinite(z)&~mask; visible=~(mask|natural)
            planes=np.concatenate([np.where(visible,z,0),visible,mask,natural,np.zeros_like(mask)],axis=1)
            cond=torch.from_numpy(planes.T[None].astype('float32')); predictions=[]
            with torch.inference_mode():
                for kind in v7.v5.KINDS:
                    if kind=='anchor_v':
                        draws=models[kind].sample(cond,num_samples=4,sample_chunk_size=1,
                            generator=torch.Generator().manual_seed(seed))[0].numpy().transpose(0,2,1)
                        arr=np.median(draws,axis=0)
                    else: arr=models[kind](cond)[0].numpy().T
                    predictions.append(arr[np.ix_(ti,targets)])
            experts=np.stack(predictions); anchor=[]
            for ch in targets:
                obs=np.flatnonzero(visible[:,ch])
                if not np.any(obs<left) or not np.any(obs>=left+n): raise ValueError('Missing anchor boundary')
                anchor.append(np.interp(ti,obs,z[obs,ch]))
            anchor=np.stack(anchor,axis=1); target=z[np.ix_(ti,targets)]
        assert np.isfinite(experts).all() and np.isfinite(anchor).all()
        v7.v5.v4.v3.save_npz(path,experts=experts,anchor=anchor,target=target,time=ti,channels=np.array(targets))
        save(receipt,{'sha256':sha(path),'manifest_sha256':sha(OUT/'forecast_manifest.json')})
        hashes[name]=sha(path)
        print('Forecast',w['id'],frac,label,flush=True)
    save(OUT/'forecast_hashes.json',{'manifest_sha256':sha(OUT/'forecast_manifest.json'),'files':hashes})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','infer'])
    {'prepare':prepare,'infer':infer}[p.parse_args().stage]()
