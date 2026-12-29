"""Score matched V22 masks, verify provenance and report station-level comparisons."""
import csv
import io
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import expert_sensor_v22 as m
from evaluate_four_goal_final_v18 import event_f1

ev=m.ev
OUT=m.OUT
DOC=m.ROOT/'docs/modeling/CEVRE_PRO_V22_UZMAN_SENSOR_DOGRULAMA.md'
SENSORS=('hide_temperature','hide_conductivity','hide_ph','hide_turbidity')
FIELDS=('nmae','mae_raw','bias_raw','peak_error','dip_error','peak_time_hours','dip_time_hours',
        'high_duration_hours','low_duration_hours','variance_error','variance_ratio','high_event_f1','low_event_f1')


def sign_p(values):
    positive=sum(v>0 for v in values);negative=sum(v<0 for v in values);n=positive+negative
    if not n:return 1.
    return min(1.,2*sum(math.comb(n,k) for k in range(min(positive,negative)+1))/2**n)


def holm(ps):
    order=sorted(range(len(ps)),key=lambda i:ps[i]);out=[0.]*len(ps);last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,(len(ps)-rank)*ps[i]));out[i]=last
    return out


def paired(rows,left,right,cfg):
    lookup={(r['station'],r['window'],r['fraction'],r['scenario'],r['method']):r['nmae'] for r in rows}
    by=defaultdict(list)
    for (station,w,f,scenario,method),a in lookup.items():
        if (scenario,method)!=left:continue
        b=lookup.get((station,w,f,*right))
        if b is not None:by[station].append(a-b)
    assert by
    delta=np.array([np.mean(by[s]) for s in sorted(by)])
    rng=np.random.default_rng(cfg['seed'])
    ix=rng.integers(0,len(delta),size=(cfg['bootstrap_replicates'],len(delta)))
    return {'left':list(left),'right':list(right),'stations':len(delta),'blocks':sum(map(len,by.values())),
            'mean_difference':float(delta.mean()),'difference_95':np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist(),
            'positive':int((delta>0).sum()),'negative':int((delta<0).sum()),'sign_p':sign_p(delta),
            'station_differences':dict(zip(sorted(by),delta.tolist()))}


def evaluate():
    plan=m.check_final();cfg=ev.read(m.CFG)
    hashes=ev.read(OUT/'final/feature_hashes.json')
    assert hashes['plan']==ev.sha(OUT/'final_plan.json')
    weights={k:np.array(v) for k,v in ev.read(OUT/'frozen_weights.json')['weights'].items()}
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    rows=[]
    for w in ev.read(m.COHORT/'cohort_freeze.json')['windows']:
        source=m.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
        with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in m.cases(w):
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=OUT/'final'/name
            assert ev.sha(path)==hashes['files'][name]
            with np.load(path,allow_pickle=False) as f:x=f['x'];time=f['time']
            assert np.array_equal(time,ti) and x.shape==(len(ti),7) and np.isfinite(x).all()
            x=m.v.projected(x,2,floor);y=z[ti,2]
            visible=np.isfinite(z[:,2])&~mask[:,2]
            lo,hi=np.quantile(z[visible,2],[.1,.9])
            xx=x[:,m.COLS]
            preds={'selected':xx@weights['sparse'],'full_four':xx@weights['full_four'],
                   'seasonal_var':x[:,0],'interpolation':x[:,1],'daily_median':x[:,2],
                   'equal_four':x[:,3:].mean(axis=1)}
            preds.update({name:x[:,i] for i,name in enumerate(m.COMPONENTS[1:],3)})
            for kind in ('sparse','full_four'):
                for i,name in enumerate(m.COMPONENTS[1:],1):
                    weight=weights[kind].copy()
                    if weight[i]<=0:continue
                    weight[i]=0
                    if weight.sum()<=1e-12:continue
                    preds[f'without_{kind}_{name}']=xx@(weight/weight.sum())
            for method,pred in preds.items():
                met=ev.metric(pred,y,lo,hi,scales[2]);assert met is not None
                met['high_event_f1']=event_f1(pred,y,hi,True)
                met['low_event_f1']=event_f1(pred,y,lo,False)
                rows.append({'station':w['station'],'window':w['id'],'fraction':frac,'scenario':scenario,
                             'method':method,**met})
    contrasts={}
    for method in ('selected','full_four'):
        for base in ('seasonal_var','interpolation','equal_four',*m.COMPONENTS[1:]):
            contrasts[f'{method}_vs_{base}']=paired(rows,('single',base),('single',method),cfg)
    sensors={}
    for method in ('selected','full_four','seasonal_var'):
        for scenario in (*SENSORS,'all_hidden'):
            sensors[f'{method}_{scenario}']=paired(rows,(scenario,method),('single',method),cfg)
    adjusted=holm([sensors[f'selected_{s}']['sign_p'] for s in SENSORS])
    for s,p in zip(SENSORS,adjusted):sensors[f'selected_{s}']['holm_sign_p']=p
    ablations={}
    available={r['method'] for r in rows}
    for kind,base in [('sparse','selected'),('full_four','full_four')]:
        for expert in m.COMPONENTS[1:]:
            removed=f'without_{kind}_{expert}'
            if removed not in available:continue
            for scenario in m.SCENARIOS:
                ablations[f'{kind}_{expert}_{scenario}']=paired(rows,(scenario,removed),(scenario,base),cfg)
    primary=contrasts['selected_vs_seasonal_var']
    baseline=next(r['nmae'] for r in ev.summarize(rows,('scenario','method'),('nmae',))
                  if (r['scenario'],r['method'])==('single','seasonal_var'))
    gain=primary['mean_difference']/baseline
    success=(plan['adequate'] and gain>=cfg['success_gain'] and
             primary['positive']/primary['stations']>=cfg['success_station_fraction'] and primary['difference_95'][0]>0)
    ev.save(OUT/'scores.json',{'plan':ev.sha(OUT/'final_plan.json'),'features':ev.sha(OUT/'final/feature_hashes.json'),
        'primary_success':bool(success),'relative_gain':float(gain),'rows':rows,
        'summary':ev.summarize(rows,('scenario','method'),FIELDS),
        'by_fraction':ev.summarize(rows,('scenario','fraction','method'),FIELDS),
        'contrasts':contrasts,'sensor_contrasts':sensors,'expert_ablations':ablations,
        'scope':'Station-balanced paired differences. Sensor hidden minus visible, expert removed minus full. '
                'Bootstrap intervals are descriptive. Holm adjustment covers four selected-blend sensor sign tests.'})
    print('V22 scored',len(rows),'primary success',success,'relative gain',gain,flush=True)


def write_text(path,text):
    data=text.encode('utf-8');path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise FileExistsError(path)
    else:path.write_bytes(data)


def run():
    plan=m.check_final();s=ev.read(OUT/'scores.json');cfg=ev.read(m.CFG)
    assert s['plan']==ev.sha(OUT/'final_plan.json') and s['features']==ev.sha(OUT/'final/feature_hashes.json')
    weights=ev.read(OUT/'frozen_weights.json')['weights']
    # Independently reconstruct the selected and VAR station means from saved predictions.
    direct=defaultdict(list);base=defaultdict(list)
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    hashes=ev.read(OUT/'final/feature_hashes.json')['files'];count=0
    for w in ev.read(m.COHORT/'cohort_freeze.json')['windows']:
        source=m.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
        with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in m.cases(w):
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=OUT/'final'/name
            assert ev.sha(path)==hashes[name];count+=1
            with np.load(path,allow_pickle=False) as f:
                assert np.array_equal(f['time'],ti)
                if scenario!='single':continue
                x=np.maximum(f['x'],floor[2])
            y=z[ti,2];ok=np.isfinite(y)
            pred=sum(x[ok,col]*weight for col,weight in zip(m.COLS,weights['sparse']))
            direct[w['station']].append(float(np.abs(pred-y[ok]).mean()))
            base[w['station']].append(float(np.abs(x[ok,0]-y[ok]).mean()))
    summary={(r['scenario'],r['method']):r for r in s['summary']}
    for method,by in [('selected',direct),('seasonal_var',base)]:
        value=np.mean([np.mean(v) for v in by.values()])
        assert abs(value-summary[('single',method)]['nmae'])<1e-10
    assert len(direct)==len(plan['stations'])
    verification={'status':'passed','cases':count,'stations':len(direct),'scores':ev.sha(OUT/'scores.json'),
                  'plan':ev.sha(OUT/'final_plan.json'),'v21_scores_unchanged':ev.sha(m.prior.OUT/'final_scores.json')==
                    plan['bindings']['dev_scores']}
    assert verification['v21_scores_unchanged']
    ev.save(OUT/'verification.json',verification)
    def f(x):return 'tanımsız' if x is None else f'{x:.4f}'
    primary=s['contrasts']['selected_vs_seasonal_var']
    lines=['# V22 uzman seçimi ve sensör katkısı','',
           f"Yeni istasyon sayısı {len(plan['stations'])}. Asgari destek {'sağlandı' if plan['adequate'] else 'sağlanmadı'}.",
           f"Birincil başarı {'sağlandı' if s['primary_success'] else 'sağlanmadı'}. VAR’a göre bağıl kazanç "
           f"{s['relative_gain']:.2%}, istasyon kazanımı {primary['positive']}/{primary['stations']}.",
           f"VAR eksi seçili hibrit nMAE farkı için %95 istasyon bootstrap aralığı "
           f"[{f(primary['difference_95'][0])}, {f(primary['difference_95'][1])}].",'',
           '## Dondurulmuş ağırlıklar','',
           '| Bileşen | Seçili | Dört uzmanlı |','|---|---:|---:|']
    for i,name in enumerate(m.COMPONENTS):
        lines.append(f"| {name} | {f(weights['sparse'][i])} | {f(weights['full_four'][i])} |")
    lines+=['','## Tek oksijen kesintisi','','| Yöntem | nMAE | Tepe hatası | Dip hatası | Tepe zamanı (saat) | Varyans hatası |',
            '|---|---:|---:|---:|---:|---:|']
    for method in ('selected','full_four','seasonal_var','interpolation','equal_four',*m.COMPONENTS[1:]):
        r=summary[('single',method)]
        lines.append('| '+method+' | '+' | '.join(f(r[k]) for k in
                     ('nmae','peak_error','dip_error','peak_time_hours','variance_error'))+' |')
    lines+=['','## Yardımcı sensör görünürlüğü','',
            'Pozitif fark, ilgili sensör görünürken hatanın azaldığını gösterir. Oksijen maskesi ve ağırlıklar aynıdır.',
            '', '| Gizlenen sensör | Seçili fark | %95 aralık | Pozitif istasyon | Holm p | VAR farkı |',
            '|---|---:|---|---:|---:|---:|']
    for scenario in (*SENSORS,'all_hidden'):
        r=s['sensor_contrasts']['selected_'+scenario];var=s['sensor_contrasts']['seasonal_var_'+scenario]
        lines.append(f"| {scenario} | {f(r['mean_difference'])} | [{f(r['difference_95'][0])}, {f(r['difference_95'][1])}] | "
                     f"{r['positive']}/{r['stations']} | {f(r.get('holm_sign_p'))} | {f(var['mean_difference'])} |")
    lines+=['','## Uzman çıkarma','',
            'Pozitif fark, uzman çıkarılınca hatanın arttığını gösterir. Sıfır ağırlıklı uzmanlar seçili modelde çıkarılamaz.',
            '', '| Uzman | Seçili fark | Dört uzmanlı fark |','|---|---:|---:|']
    for name in m.COMPONENTS[1:]:
        a=s['expert_ablations'].get('sparse_'+name+'_single')
        b=s['expert_ablations'].get('full_four_'+name+'_single')
        lines.append(f"| {name} | {f(a['mean_difference'] if a else None)} | {f(b['mean_difference'] if b else None)} |")
    lines+=['','## Sınırlar','',
            'V21 istasyonları yalnız geliştirmede kullanıldı. V22 istasyonları kalite ve sınırlı nehir ağı taramasıyla seçildi. '
            'Hidrolojik bağımsızlık kesin olarak doğrulanmadı. Her istasyonda iki ayrık 30 günlük blok vardır.',
            'Sensör çıkarma, tahmin için ek bilginin etkisini ölçer. Saha süreçleri için nedensellik kanıtı sağlamaz. '
            'Kesinti maskeleri yapaydır. Doğal arızalardaki bilinmeyen hedefler skorlanamaz.',
            'Olay F1 tanımlılığı yöntemlere göre değişebilir. Ayrıntılı süre, zaman ve olay skorları scores.json içindedir. '
            'Önyükleme aralıkları betimseldir. Dört tekil sensör için işaret testlerine Holm düzeltmesi uygulandı.',
            'V1 ve önceki sürümlerin kaynakları değiştirilmedi. Seçim, yeni istasyon tahminlerinden önce donduruldu. '
            'Bağımsız skor yeniden hesaplama denetimi geçti.','']
    write_text(DOC,'\n'.join(lines))
    ev.save(OUT/'report_manifest.json',{'report':ev.sha(DOC),'scores':ev.sha(OUT/'scores.json'),
            'verification':ev.sha(OUT/'verification.json')})
    print('V22 report complete',flush=True)
