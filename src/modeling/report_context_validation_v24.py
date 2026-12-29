"""Evaluate frozen V23 weights on V24 and audit all matched station comparisons."""
from collections import defaultdict
from pathlib import Path

import numpy as np

import context_validation_v24 as m
from report_expert_sensor_v22 import paired, holm, write_text, SENSORS
from evaluate_four_goal_final_v18 import event_f1

ev=m.ev
OUT=m.OUT
DOC=m.ROOT/'docs/modeling/CEVRE_PRO_V24_BAGLAM_DOGRULAMA.md'
FIELDS=('nmae','mae_raw','bias_raw','peak_error','dip_error','peak_time_hours','dip_time_hours',
        'high_duration_hours','low_duration_hours','variance_error','variance_ratio','high_event_f1','low_event_f1')


def evaluate():
    plan=m.check();cfg=ev.read(m.CFG);hashes=ev.read(OUT/'final/feature_hashes.json')
    assert hashes['plan']==ev.sha(OUT/'final_plan.json')
    gate=ev.read(m.v23.OUT/'frozen_gate.json')['gate'];gcfg=ev.read(m.v23.CFG)
    fixed=ev.read(m.v22.OUT/'frozen_weights.json')['weights']
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    rows=[];gates=[];physical=[]
    for w in ev.read(m.COHORT/'cohort_freeze.json')['windows']:
        source=m.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
        with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in m.v22.cases(w):
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=OUT/'final'/name
            assert ev.sha(path)==hashes['files'][name]
            with np.load(path,allow_pickle=False) as f:raw=f['x'];feat=f['context'];time=f['time']
            assert np.array_equal(time,ti) and raw.shape==(len(ti),7)
            x=m.v.projected(raw,2,floor);xx=x[:,m.v22.COLS]
            assert np.allclose(feat,m.v23.context(z,mask,ti,xx),atol=1e-6)
            weight=m.v23.weights(feat,gate,gcfg)
            assert np.isclose(weight.sum(),1) and np.all(weight[1:]>=gcfg['neural_floor']-1e-10)
            pred={'context':xx@weight,'seasonal_var':x[:,0],'fixed_four':xx@fixed['full_four'],
                  'v22_sparse':xx@fixed['sparse'],'interpolation':x[:,1],
                  'equal_four':x[:,3:].mean(axis=1)}
            pred.update({name:x[:,i] for i,name in enumerate(m.v23.NAMES[1:],3)})
            for i,name in enumerate(m.v23.NAMES[1:],1):
                pred['without_'+name]=m.remove_expert(xx,feat,gate,gcfg,i)
            visible=np.isfinite(z[:,2])&~mask[:,2]
            lo,hi=np.quantile(z[visible,2],[.1,.9]);y=z[ti,2]
            common={'station':w['station'],'window':w['id'],'fraction':frac,'scenario':scenario}
            for method,p in pred.items():
                met=ev.metric(p,y,lo,hi,scales[2]);assert met is not None
                met['high_event_f1']=event_f1(p,y,hi,True);met['low_event_f1']=event_f1(p,y,lo,False)
                rows.append({**common,'method':method,**met})
            gates.append({**common,'weights':weight.tolist()})
            physical.append({**common,'negative_oxygen':int(np.sum(pred['context']<floor[2]-1e-8))})
    contrasts={}
    for base in ('seasonal_var','fixed_four','v22_sparse','interpolation','equal_four',*m.v23.NAMES[1:]):
        contrasts['context_vs_'+base]=paired(rows,('single',base),('single','context'),cfg)
    sensors={}
    for method in ('context','fixed_four','seasonal_var'):
        for scenario in (*SENSORS,'all_hidden'):
            sensors[method+'_'+scenario]=paired(rows,(scenario,method),('single',method),cfg)
    adjusted=holm([sensors['context_'+s]['sign_p'] for s in SENSORS])
    for s,p in zip(SENSORS,adjusted):sensors['context_'+s]['holm_sign_p']=p
    ablations={}
    for name in m.v23.NAMES[1:]:
        for scenario in m.v22.SCENARIOS:
            ablations[name+'_'+scenario]=paired(rows,(scenario,'without_'+name),(scenario,'context'),cfg)
    primary=contrasts['context_vs_seasonal_var']
    base=next(r['nmae'] for r in ev.summarize(rows,('scenario','method'),('nmae',))
              if (r['scenario'],r['method'])==('single','seasonal_var'))
    gain=primary['mean_difference']/base
    success=(plan['adequate'] and gain>=cfg['success_gain'] and
             primary['positive']/primary['stations']>=cfg['success_station_fraction'] and primary['difference_95'][0]>0)
    ev.save(OUT/'scores.json',{'plan':ev.sha(OUT/'final_plan.json'),'features':ev.sha(OUT/'final/feature_hashes.json'),
        'primary_success':bool(success),'relative_gain':float(gain),'rows':rows,'gates':gates,'physical':physical,
        'summary':ev.summarize(rows,('scenario','method'),FIELDS),
        'by_fraction':ev.summarize(rows,('scenario','fraction','method'),FIELDS),
        'contrasts':contrasts,'sensor_contrasts':sensors,'expert_ablations':ablations,
        'scope':'Station-balanced paired bootstrap. Sensor differences include gate response. Expert removal '
                'zeros its blend weight and imputes its disagreement feature to the training mean without refitting.'})
    print('V24 evaluated',len(rows),'primary success',success,'gain',gain,flush=True)


def run():
    plan=m.check();s=ev.read(OUT/'scores.json');cfg=ev.read(m.v23.CFG)
    assert s['plan']==ev.sha(OUT/'final_plan.json') and s['features']==ev.sha(OUT/'final/feature_hashes.json')
    gate=ev.read(m.v23.OUT/'frozen_gate.json')['gate'];hashes=ev.read(OUT/'final/feature_hashes.json')['files']
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    direct=defaultdict(list);count=0
    for w in ev.read(m.COHORT/'cohort_freeze.json')['windows']:
        path=m.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in m.v22.cases(w):
            path=OUT/'final/features'/f"{w['id']}_{frac:.1f}_{scenario}.npz"
            assert ev.sha(path)==hashes['features/'+path.name];count+=1
            with np.load(path,allow_pickle=False) as f:x=f['x'];feat=f['context'];time=f['time']
            assert np.array_equal(time,ti)
            x=np.maximum(x,floor[2])[:,m.v22.COLS]
            # Reconstruct softmax independently of the gate prediction function.
            d=len(gate['mean']);f=np.clip((feat[:d]-np.array(gate['mean']))/np.array(gate['std']),-5,5)
            low=np.array([0]+[cfg['neural_floor']]*4)
            prior=(np.array(cfg['prior'])-low)/(1-low.sum())
            logit=np.log(prior)+f@np.array(gate['coef'])+np.array(gate['bias'])
            p=np.exp(logit-logit.max());weights=low+(1-low.sum())*p/p.sum()
            y=z[ti,2];ok=np.isfinite(y)
            for method,pred in [('context',sum(weights[j]*x[:,j] for j in range(5))),('seasonal_var',x[:,0])]:
                direct[(w['station'],scenario,method)].append(float(np.abs(pred[ok]-y[ok]).mean()))
    means={k:float(np.mean(v)) for k,v in direct.items()}
    ids=sorted({k[0] for k in means})
    diff=np.array([means[i,'single','seasonal_var']-means[i,'single','context'] for i in ids])
    assert abs(diff.mean()-s['contrasts']['context_vs_seasonal_var']['mean_difference'])<1e-9
    for scenario in (*SENSORS,'all_hidden'):
        delta=np.mean([means[i,scenario,'context']-means[i,'single','context'] for i in ids])
        assert abs(delta-s['sensor_contrasts']['context_'+scenario]['mean_difference'])<1e-9
    summary={(r['scenario'],r['method']):r for r in s['summary']}
    for method in ('context','seasonal_var'):
        assert abs(np.mean([means[i,'single',method] for i in ids])-summary['single',method]['nmae'])<1e-9
    audit={'status':'passed','cases':count,'stations':len(ids),'scores':ev.sha(OUT/'scores.json'),
           'plan':ev.sha(OUT/'final_plan.json'),'primary_and_sensor_contrasts_reconstructed':True,
           'v22_scores_unchanged':plan['bindings']['v22_scores']==ev.sha(m.v22.OUT/'scores.json')}
    assert audit['v22_scores_unchanged']
    ev.save(OUT/'verification.json',audit)
    primary=s['contrasts']['context_vs_seasonal_var']
    def f(x):return 'tanımsız' if x is None else f'{x:.4f}'
    lines=['# V24 bağlamlı hibrit doğrulaması','',
        f"{len(ids)} yeni istasyon ve {count} eşlenik koşul değerlendirildi. Asgari destek "
        f"{'sağlandı' if plan['adequate'] else 'sağlanmadı'}.",
        f"Birincil başarı {'sağlandı' if s['primary_success'] else 'sağlanmadı'}. VAR’a göre kazanç "
        f"{s['relative_gain']:.2%}, kazanım {primary['positive']}/{primary['stations']} istasyon.",
        f"VAR eksi bağlamlı nMAE %95 aralığı [{f(primary['difference_95'][0])}, {f(primary['difference_95'][1])}].",
        '', '## Tek oksijen kesintisi','','| Yöntem | nMAE | Tepe | Dip | Tepe zamanı (saat) | Varyans hatası |',
        '|---|---:|---:|---:|---:|---:|']
    for method in ('context','fixed_four','v22_sparse','seasonal_var','interpolation','equal_four'):
        r=summary['single',method]
        lines.append('| '+method+' | '+' | '.join(f(r[k]) for k in
                     ('nmae','peak_error','dip_error','peak_time_hours','variance_error'))+' |')
    lines+=['','## Sensör görünürlüğü','','Pozitif fark, sensör görünürken daha düşük hata demektir.',
            '', '| Gizlenen sensör | Fark | %95 aralık | Pozitif istasyon | Holm p |',
            '|---|---:|---|---:|---:|']
    for sensor in (*SENSORS,'all_hidden'):
        r=s['sensor_contrasts']['context_'+sensor]
        lines.append(f"| {sensor} | {f(r['mean_difference'])} | [{f(r['difference_95'][0])}, {f(r['difference_95'][1])}] | "
                     f"{r['positive']}/{r['stations']} | {f(r.get('holm_sign_p'))} |")
    lines+=['','## Uzman çıkarma','','Pozitif fark çıkarılan uzmanın hata azaltımını destekler.',
            '', '| Uzman | Fark | %95 aralık |','|---|---:|---|']
    for name in m.v23.NAMES[1:]:
        r=s['expert_ablations'][name+'_single']
        lines.append(f"| {name} | {f(r['mean_difference'])} | [{f(r['difference_95'][0])}, {f(r['difference_95'][1])}] |")
    lines+=['','## Sınırlar','',
        'V21 ve V22 geliştirmede kullanıldı. V24 istasyonları model seçiminden önce ayrıldı. '
        'HUC8 ve sınırlı nehir ağı taraması hidrolojik bağımsızlığı kesinleştirmez.',
        'Sensör çıkarma farkı modelin ağırlık tepkisini de içerir. Uzman çıkarırken kalan ağırlıklar ölçeklendi ve '
        'çıkarılan uzmanın ayrışma özelliği eğitim ortalamasına çekildi. Yeniden eğitim yapılmadı.',
        'Yapay maskeler kullanıldı. Olay F1 değerleri tanımlı bloklara bağlıdır. Ayrıntılar scores.json içindedir. '
        'Bootstrap aralıkları betimseldir. Fiziksel kontrol oksijen alt sınırıyla sınırlıdır.',
        '', 'Bağımsız hesap denetimi geçti.','']
    write_text(DOC,'\n'.join(lines))
    ev.save(OUT/'report_manifest.json',{'report':ev.sha(DOC),'scores':ev.sha(OUT/'scores.json'),
            'verification':ev.sha(OUT/'verification.json')})
    print('V24 report and independent audit complete',flush=True)
