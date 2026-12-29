"""Verify V21 primary calculations and generate the frozen evidence report."""
import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

import numpy as np
import reliability_event_hybrid_v21 as m
import paper_evidence_v19 as paper

ev=m.ev
OUT=m.OUT
DOC=m.ROOT/'docs/modeling/CEVRE_PRO_V21_OLAY_GUVENILIRLIK.md'


def plan():
    return {'script':ev.sha(Path(__file__)),'model':ev.sha(Path(m.__file__)),
        'supersedes':ev.sha(OUT/'report_plan.json'),
        'scope':'Independently verify primary scores and visible-only masks. Generate all tables without model selection.'}


def prepare():
    ev.save(OUT/'report_plan_v21a.json',plan())


def verify():
    assert ev.read(OUT/'report_plan_v21a.json')==plan()
    fp=ev.read(OUT/'final_plan.json');assert fp['bindings']==m.final_bindings()
    scores=ev.read(OUT/'final_scores.json');assert scores['plan']==ev.sha(OUT/'final_plan.json')
    cfg=ev.read(m.CFG);cfg20=ev.read(m.v.CFG)
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    params=ev.read(OUT/'frozen_parameters.json')['parameters']
    hashes=ev.read(OUT/'final/feature_hashes.json')['files']
    losses=defaultdict(list);count=0
    for w in ev.read(m.COHORT/'cohort_freeze.json')['windows']:
        source=m.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
        with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,channels,ti,mask in m.v.cases(w):
            name=f'features/{w["id"]}_{frac:.1f}_{scenario}.npz';path=OUT/'final'/name
            assert ev.sha(path)==hashes[name]
            with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
            pm,pt=m.v.pseudo_mask(mask)
            assert np.array_equal(d['time'],ti) and np.array_equal(d['pseudo_time'],pt)
            assert np.allclose(d['y'],z[np.ix_(ti,channels)],equal_nan=True)
            assert np.allclose(d['pseudo_y'],z[np.ix_(pt,channels)],equal_nan=True)
            for ix,part in enumerate(np.split(pt,2)):
                hidden=mask.copy();hidden[np.ix_(part,channels)]=True
                for j,ch in enumerate(channels):
                    visible=np.where(hidden[:,ch],np.nan,z[:,ch]);obs=np.flatnonzero(np.isfinite(visible))
                    interp=np.interp(part,obs,visible[obs])
                    assert np.allclose(interp,d['pseudo_x'][ix*len(part):(ix+1)*len(part),j,1],atol=1e-9)
            if scenario=='single':
                ch=2;length=cfg20['pseudo_days']*96;px=d['pseudo_x'][:,0,:].copy()
                x=d['x'][:,0,:].copy();px=np.maximum(px,floor[ch]);x=np.maximum(x,floor[ch])
                py=d['pseudo_y'][:,0];y=d['y'][:,0];err=[]
                for start in (0,length):
                    a=px[start:start+length];b=py[start:start+length];ok=np.isfinite(b)&np.isfinite(a).all(axis=1)
                    if ok.sum()<cfg20['minimum_pseudo_points_per_gap']:break
                    err.append(np.abs(a[ok]-b[ok,None]).mean(axis=0))
                rho,tau,strength=params['single|2']
                if len(err)<2 or rho==1:weights=np.array([1.,0,0,0,0,0,0])
                else:
                    e=np.median(np.stack(err),axis=0)
                    ratio=np.clip(np.log((e+cfg20['epsilon'])/(e[0]+cfg20['epsilon'])),
                                  -cfg20['log_ratio_clip'],cfg20['log_ratio_clip'])
                    weights=np.r_[rho,np.full(6,(1-rho)/6)]*np.exp(-tau*ratio);weights/=weights.sum()
                p=x@weights
                if strength and len(err)==2:
                    q=px@weights;ok=np.isfinite(q)&np.isfinite(py)
                    if ok.sum()>=cfg['minimum_event_points']:
                        lo,hi=np.quantile(py[ok],[.1,.9]);a,b=np.quantile(q[ok],[.1,.9])
                        ratio=np.clip((hi-lo)/max(b-a,1e-6),*cfg['amplitude_ratio_limits'])
                        mid=np.median(p);p=mid+(1+strength*(ratio-1))*(p-mid)
                p=np.maximum(p,floor[ch]);ok=np.isfinite(y)
                losses[w['station']].append((float(np.abs(p[ok]-y[ok]).mean()),
                                             float(np.abs(x[ok,0]-y[ok]).mean())))
            count+=1
    for i,method in enumerate(('reliable_event','seasonal_var')):
        actual=np.mean([np.mean([r[i] for r in rs]) for rs in losses.values()])
        expected=next(r['nmae'] for r in scores['summary'] if r['scenario']=='single'
                      and r['channel']=='00300' and r['method']==method)
        assert abs(actual-expected)<1e-10,(method,actual,expected)
    for fold in ev.read(OUT/'frozen_parameters.json')['folds']:
        assert fold['heldout'] is None or fold['heldout'] not in fold['training_stations']
    prior=ev.read(m.v.OUT/'final_plan.json')['stations']
    assert not set(prior)&set(fp['stations'])
    old=ev.read(m.ROOT/'data/interim/modeling/reports/paper_evidence_v19/audit.json')
    assert old['scores_sha256']==ev.sha(m.ROOT/'data/interim/modeling/reports/four_goal_final_v18/scores.json')
    release=ev.read(m.ROOT/'dist/project_delivery_v1_release.json')
    assert ev.sha(m.ROOT/release['package'])==release['package_sha256']
    bundle=m.ROOT/release['folder'];assert ev.sha(bundle/'bundle_manifest.json')==release['bundle_manifest_sha256']
    for name,h in ev.read(bundle/'bundle_manifest.json')['file_sha256'].items():assert ev.sha(bundle/name)==h
    ev.save(OUT/'verification.json',{'status':'passed','cases':count,'stations':len(losses),
        'scores':ev.sha(OUT/'final_scores.json'),'plan':ev.sha(OUT/'report_plan_v21a.json'),
        'v1_preserved':True,'v18_preserved':True,'v20_preserved':True})
    return scores


def csv_file(path,rows):
    if not rows:return
    buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows);paper.write_text(path,buf.getvalue())


def run():
    scores=verify()
    for name in ('summary','by_fraction','ablation','correlations'):
        csv_file(OUT/(name+'.csv'),scores[name])
    fp=ev.read(OUT/'final_plan.json')
    primary=next(r for r in scores['contrasts'] if r['scenario']=='single' and r['channel']=='00300'
                 and r['baseline']=='seasonal_var')
    main={r['method']:r for r in scores['summary'] if r['scenario']=='single' and r['channel']=='00300'}
    corr={r['method']:r['error'] for r in scores['correlations']}
    def f(x):return 'tanımsız' if x is None else f'{x:.4f}'
    lines=['# V21 olay ve istasyon güvenilirliği','',
        f"{len(fp['stations'])} yeni istasyon değerlendirildi. İstasyon hedefi {'sağlandı' if fp['station_goal_met'] else 'sağlanmadı'}.",
        f"Birincil başarı ölçütü {'karşılandı' if scores['primary_success'] else 'karşılanmadı'}. VAR’a göre bağıl kazanç {f(primary['relative_gain'])}, kazanılan istasyon {primary['wins']}/{primary['stations']}.",
        f"VAR eksi hibrit nMAE farkının %95 istasyon bootstrap aralığı [{f(primary['difference_95'][0])}, {f(primary['difference_95'][1])}].",
        '', '## Tek kanallı oksijen','', '| Yöntem | nMAE | Tepe | Dip | Tepe zamanı (saat) | Yüksek F1 | Düşük F1 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method in ('reliable_event','seasonal_var','v20a','fixed_v15b','interpolation','equal_four'):
        r=main[method];lines.append('| '+method+' | '+' | '.join(f(r[k]) for k in
            ('nmae','peak_error','dip_error','peak_time_hours','high_event_f1','low_event_f1'))+' |')
    lines += ['', '## Kesinti oranı','', '| Oran | Hibrit nMAE | VAR nMAE |','|---|---:|---:|']
    for frac in ev.read(m.v.CFG)['fractions']:
        sub={r['method']:r for r in scores['by_fraction'] if r['scenario']=='single' and r['channel']=='00300'
             and r['fraction']==frac}
        lines.append(f"| %{round(frac*100)} | {f(sub['reliable_event']['nmae'])} | {f(sub['seasonal_var']['nmae'])} |")
    lines += ['', '## Çapraz ilişkiler','',
        'Tüm kanalların gizlendiği senaryoda ortak destekli korelasyon mutlak hataları aşağıdadır.',
        '', '| Yöntem | Hata |','|---|---:|']
    lines += [f'| {k} | {f(val)} |' for k,val in sorted(corr.items())]
    lines += ['', '## Uzman katkısı','',
        'Uzman çıkarıldığında kalan ağırlıklar yeniden ölçeklendi ve olay düzeltmesi yeniden hesaplandı.',
        '', '| Uzman | nMAE artışı |','|---|---:|']
    lines += [f"| {r['removed']} | {f(r['delta'])} |" for r in scores['ablation']
              if r['scenario']=='single' and r['channel']=='00300']
    lines += ['', '## Yöntem ve sınırlar','',
        'V13 ve V20a istasyonları geliştirme için kullanıldı. V18 istasyonları da yeni doğrulamadan çıkarıldı. V21 parametreleri yeni istasyonlar değerlendirilmeden önce donduruldu.',
        'Adaylar görünür iki günlük yapay boşlukların hatalarına göre ağırlıklandırılır. Olay düzeltmesi görünür boşlukların yüzde 10–90 aralığından sınırlı bir genlik çarpanı hesaplar.',
        'Seçim amacı nokta hatası, tepe ve dip, zaman, yayılım, olay F1 ve en kötü istasyonların hatasını içerir. Ağırlıklar ve sınırlar geliştirme aşamasında sabitlenmiştir.',
        'Olay F1 ortalamalarında tanımlı bloklar yöntemler arasında değişebilir. Kısa yapay boşlukların uzun kesintileri temsil etmesi sınırlıdır. İstasyon bağımlılığı sürebilir ve bootstrap aralıkları betimseldir.',
        'Fiziksel sınır sonrası bayraklar, tüm fiziksel süreçlerin doğrulandığını göstermez. Çoklu karşılaştırma düzeltmesi uygulanmadı.',
        '', '## Denetim','',
        'Bağımsız hesap denetimi geçti. V1 paketi ve V18/V20a sonuçları korundu. Tablolar ve verification.json aynı V21 rapor dizinindedir.','']
    paper.write_text(DOC,'\n'.join(lines))
    ev.save(OUT/'report_manifest.json',{'report':ev.sha(DOC),'scores':ev.sha(OUT/'final_scores.json'),
        'verification':ev.sha(OUT/'verification.json'),'plan':ev.sha(OUT/'report_plan_v21a.json')})
    print('V21a report complete',scores['primary_success'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
