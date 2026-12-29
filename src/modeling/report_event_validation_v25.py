"""Score V25 on matched masks and audit event, point and expert evidence."""
from collections import defaultdict

import numpy as np

import event_validation_v25 as m
from report_expert_sensor_v22 import paired, sign_p, write_text
from evaluate_four_goal_final_v18 import event_f1

ev=m.ev
OUT=m.OUT
DOC=m.ROOT/'docs/modeling/CEVRE_PRO_V25_EKSTREM_DOGRULAMA.md'
FIELDS=('nmae','mae_raw','bias_raw','peak_error','dip_error','peak_time_hours','dip_time_hours',
        'high_duration_hours','low_duration_hours','variance_error','variance_ratio','high_event_f1','low_event_f1')


def ablate(g,opt,cfg,index):
    # Remove the expert from the base gate and event tilt, without refitting.
    feat=g['features'].copy();j=5+index-1
    if j<len(m.a.GATE['mean']):feat[j]=m.a.GATE['mean'][j]
    w=m.v23.weights(feat,m.a.GATE,m.a.GCFG);w[index]=0;w/=w.sum()
    x=g['x'].astype(float);base=x@w;p=base.copy();lo,hi=g['lo'],g['hi']
    if opt['tilt']:
        tau=cfg['tail_temperature']
        sigmoid=lambda z:1/(1+np.exp(-np.clip(z,-40,40)))
        event=sigmoid((base-hi)/tau)-sigmoid((lo-base)/tau)
        logits=np.log(np.maximum(w,1e-12))[None,:]+opt['tilt']*event[:,None]*np.clip(x-base[:,None],-2,2)
        prob=np.exp(logits-logits.max(axis=1,keepdims=True));prob/=prob.sum(axis=1,keepdims=True)
        floor=np.array([0]+[m.a.GCFG['neural_floor']]*4)
        prob=floor+(1-floor.sum())*prob;prob[:,index]=0;prob/=prob.sum(axis=1,keepdims=True)
        p=(x*prob).sum(axis=1)
    mid=float(np.median(p));gain=opt['scale']
    if opt['adaptive']:
        q10,q90=np.quantile(p,[.1,.9])
        ratio=np.clip((hi-lo)/max(q90-q10,1e-6),*cfg['scale_limits'])
        gain*=1+opt['adaptive']*(ratio-1)
    p=mid+gain*(p-mid)
    return np.maximum(np.clip(p,base-cfg['correction_limit'],base+cfg['correction_limit']),g['floor'])


def event_pair(rows,method,baseline,metric,cfg):
    lookup={(r['station'],r['window'],r['fraction'],r['method']):r for r in rows if r['scenario']=='single'}
    by=defaultdict(list);total=0
    for (station,w,f,name),r in lookup.items():
        if name!=method:continue
        total+=1;a=r[metric];b=lookup[station,w,f,baseline][metric]
        if a is not None and b is not None:by[station].append((a,b))
    if not by:return {'common_blocks':0,'total_blocks':total,'stations':0,'difference':None,'ci95':None}
    ids=sorted(by);v=np.array([np.mean(by[s],axis=0) for s in ids]);delta=v[:,0]-v[:,1]
    rng=np.random.default_rng(cfg['seed']);ix=rng.integers(0,len(ids),(cfg['bootstrap_replicates'],len(ids)))
    return {'common_blocks':sum(map(len,by.values())),'total_blocks':total,'stations':len(ids),
            'model_f1':float(v[:,0].mean()),'baseline_f1':float(v[:,1].mean()),
            'difference':float(delta.mean()),'ci95':np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist()}


def evaluate():
    plan=m.check();cfg=ev.read(m.CFG);bcfg=ev.read(m.model.CFG)
    opt=ev.read(m.model.OUT/'frozen_correction.json')['correction']
    fixed=ev.read(m.v24.v22.OUT/'frozen_weights.json')['weights']
    hashes=ev.read(OUT/'final/feature_hashes.json');assert hashes['plan']==ev.sha(OUT/'final_plan.json')
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    rows=[];physical=[]
    for w in ev.read(m.COHORT/'cohort_freeze.json')['windows']:
        src=m.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(src)==w['sha256']
        with np.load(src,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in m.cases(w):
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=OUT/'final'/name
            assert ev.sha(path)==hashes['files'][name]
            with np.load(path,allow_pickle=False) as f:raw=f['x'];feat=f['context'];bounds=f['bounds'];time=f['time']
            assert np.array_equal(time,ti)
            x=m.v24.v.projected(raw,2,floor)[:,m.v24.v22.COLS].astype(np.float32)
            assert np.allclose(feat,m.v23.context(z,mask,ti,x),atol=1e-6)
            visible=np.isfinite(z[:,2])&~mask[:,2]
            assert np.allclose(bounds,np.quantile(z[visible,2],[.1,.9]))
            g=m.a.enrich({'x':x,'features':feat,'fraction':frac,'lo':float(bounds[0]),
                'hi':float(bounds[1]),'floor':float(floor[2])})
            pred={'event':m.model.predict(g,opt,bcfg),'v23':g['base'].astype(float),
                  'seasonal_var':x[:,0],'fixed_four':x@np.array(fixed['full_four']),
                  'v22_sparse':x@np.array(fixed['sparse']),
                  'interpolation':m.v24.v.projected(raw,2,floor)[:,1]}
            for i,name2 in enumerate(m.a.v23.NAMES[1:],1):
                pred['without_'+name2]=ablate(g,opt,bcfg,i)
            y=z[ti,2];common={'station':w['station'],'window':w['id'],'fraction':frac,'scenario':scenario}
            for method,p in pred.items():
                met=ev.metric(p,y,g['lo'],g['hi'],scales[2]);assert met is not None
                met['high_event_f1']=event_f1(p,y,g['hi'],True)
                met['low_event_f1']=event_f1(p,y,g['lo'],False)
                rows.append({**common,'method':method,**met})
            physical.append({**common,'negative_oxygen':int(np.sum(pred['event']<floor[2]-1e-8))})
    contrasts={base:paired(rows,('single',base),('single','event'),cfg)
               for base in ('seasonal_var','v23','fixed_four','v22_sparse','interpolation')}
    events={base:{metric:event_pair(rows,'event',base,metric,cfg) for metric in ('high_event_f1','low_event_f1')}
            for base in ('seasonal_var','v23','v22_sparse')}
    ablations={name:paired(rows,('single','without_'+name),('single','event'),cfg)
               for name in m.a.v23.NAMES[1:]}
    sensor=paired(rows,('all_hidden','event'),('single','event'),cfg)
    p=contrasts['seasonal_var']
    base=next(r['nmae'] for r in ev.summarize(rows,('scenario','method'),('nmae',))
              if (r['scenario'],r['method'])==('single','seasonal_var'))
    gain=p['mean_difference']/base
    point=bool(plan['adequate'] and gain>=cfg['success_gain'] and
               p['positive']/p['stations']>=cfg['success_station_fraction'] and p['difference_95'][0]>0)
    event=all(v['difference'] is not None and v['difference']>0 for v in events['seasonal_var'].values())
    ev.save(OUT/'scores.json',{'plan':ev.sha(OUT/'final_plan.json'),'features':ev.sha(OUT/'final/feature_hashes.json'),
        'point_success':point,'event_success':event,'primary_success':point and event,'relative_gain':float(gain),
        'rows':rows,'summary':ev.summarize(rows,('scenario','method'),FIELDS),
        'by_fraction':ev.summarize(rows,('scenario','fraction','method'),FIELDS),
        'contrasts':contrasts,'events':events,'expert_ablations':ablations,'joint_sensor_contrast':sensor,'physical':physical,
        'scope':'Common-defined interval F1. Paired station bootstrap is descriptive. Ablation removes the expert '
                'and imputes its gate disagreement to the training mean without refitting.'})
    print('V25 evaluated',len(rows),'point',point,'event',event,'gain',gain,flush=True)


def run():
    plan=m.check();s=ev.read(OUT/'scores.json');cfg=ev.read(m.CFG)
    assert s['plan']==ev.sha(OUT/'final_plan.json') and s['features']==ev.sha(OUT/'final/feature_hashes.json')
    opt=ev.read(m.model.OUT/'frozen_correction.json')['correction'];bcfg=ev.read(m.model.CFG)
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    hashes=ev.read(OUT/'final/feature_hashes.json')['files'];direct=defaultdict(list);count=0
    for w in ev.read(m.COHORT/'cohort_freeze.json')['windows']:
        src=m.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(src)==w['sha256']
        with np.load(src,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in m.cases(w):
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=OUT/'final'/name
            assert ev.sha(path)==hashes[name];count+=1
            if scenario!='single':continue
            with np.load(path,allow_pickle=False) as f:raw=f['x'];feat=f['context'];bounds=f['bounds']
            x=m.v24.v.projected(raw,2,floor)[:,m.v24.v22.COLS].astype(np.float32)
            g=m.a.enrich({'x':x,'features':feat,'fraction':frac,'lo':float(bounds[0]),'hi':float(bounds[1]),
                          'floor':float(floor[2])})
            p=m.model.predict(g,opt,bcfg);y=z[ti,2];ok=np.isfinite(y)
            direct[w['station']].append((float(np.abs(p[ok]-y[ok]).mean()),
                                         float(np.abs(x[ok,0]-y[ok]).mean())))
    summary={(r['scenario'],r['method']):r for r in s['summary']}
    for i,method in enumerate(('event','seasonal_var')):
        value=np.mean([np.mean(a,axis=0)[i] for a in direct.values()])
        assert abs(value-summary['single',method]['nmae'])<1e-8
    audit={'status':'passed','cases':count,'stations':len(direct),'scores':ev.sha(OUT/'scores.json'),
           'plan':ev.sha(OUT/'final_plan.json'),'primary_reconstructed':True,
           'v24_scores_unchanged':plan['bindings']['v24']==ev.sha(m.v24.OUT/'scores.json')}
    assert audit['v24_scores_unchanged'];ev.save(OUT/'verification.json',audit)
    def f(x):return 'tanımsız' if x is None else f'{x:.4f}'
    p=s['contrasts']['seasonal_var']
    lines=['# V25 ekstrem olay doğrulaması','',
        f"{len(direct)} yeni istasyon, {count} eşlenik koşul değerlendirildi.",
        f"VAR’a göre nMAE kazancı {s['relative_gain']:.2%}, istasyon kazanımı {p['positive']}/{p['stations']}.",
        f"VAR eksi olay hibriti farkının %95 aralığı [{f(p['difference_95'][0])}, {f(p['difference_95'][1])}].",
        f"Nokta başarı ölçütü {'sağlandı' if s['point_success'] else 'sağlanmadı'}. "
        f"İki olay F1 ölçütü {'sağlandı' if s['event_success'] else 'sağlanmadı'}. "
        f"Birleşik başarı {'sağlandı' if s['primary_success'] else 'sağlanmadı'}.",
        '', '## Tek oksijen kesintisi','','| Yöntem | nMAE | Tepe | Dip | Tepe zamanı (saat) | Dip zamanı (saat) | Varyans hatası |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method in ('event','v23','fixed_four','v22_sparse','seasonal_var','interpolation'):
        r=summary['single',method]
        lines.append('| '+method+' | '+' | '.join(f(r[k]) for k in
            ('nmae','peak_error','dip_error','peak_time_hours','dip_time_hours','variance_error'))+' |')
    lines+=['','## Ortak tanımlı olay F1','','| Referans | Olay | Ortak blok | İstasyon | Hibrit | Referans F1 | Fark %95 aralığı |',
            '|---|---|---:|---:|---:|---:|---|']
    for base,metrics in s['events'].items():
        for metric,r in metrics.items():
            ci=r['ci95'];interval=f"[{f(ci[0])}, {f(ci[1])}]" if ci else 'tanımsız'
            lines.append(f"| {base} | {metric} | {r['common_blocks']}/{r['total_blocks']} | {r['stations']} | "
                         f"{f(r.get('model_f1'))} | {f(r.get('baseline_f1'))} | {interval} |")
    lines+=['','## Uzman çıkarma','','Pozitif fark uzman çıkarıldığında nMAE’nin arttığını gösterir.',
            '', '| Uzman | Fark | %95 aralık |','|---|---:|---|']
    for name,r in s['expert_ablations'].items():
        lines.append(f"| {name} | {f(r['mean_difference'])} | [{f(r['difference_95'][0])}, {f(r['difference_95'][1])}] |")
    lines+=['','## Yöntem ve sınırlar','',
        'V25a öğrenilen olay başlığı geliştirme korumasını geçemedi. V25b sınırlı bir olay ağırlığı ve yayılım '
        'düzeltmesini V24 üzerinde seçti. V25 istasyonları seçimde kullanılmadı.',
        'F1, görünür oksijenin yüzde 10 ve 90 eşikleriyle tanımlanan aralıklar için hesaplandı. '
        'Her iki yöntemde F1 tanımlı bloklar eşlendi. İstasyon bootstrap aralıkları betimseldir.',
        'Kesintiler yapaydır. Hidrolojik bağımsızlık kesin olarak doğrulanmadı. '
        'Fizik kontrolü oksijen alt sınırıyla sınırlıdır. Dış çevresel bağlam doğrulanmadı.',
        'V25 tekil sensörleri ayrı ayrı sınamadı. Ortak sensör görünürlüğü ve uzman çıkarma sonuçları scores.json içindedir. '
        'Uzman çıkarma yeniden eğitim içermiyor.',
        'Bağımsız nokta hesap denetimi geçti.','']
    write_text(DOC,'\n'.join(lines))
    ev.save(OUT/'report_manifest.json',{'report':ev.sha(DOC),'scores':ev.sha(OUT/'scores.json'),
            'verification':ev.sha(OUT/'verification.json')})
    print('V25 report and audit complete',flush=True)
