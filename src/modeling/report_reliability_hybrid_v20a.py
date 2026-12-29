"""Predeclared audit and paper tables for the V20a frozen validation."""
import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

import numpy as np
import reliability_hybrid_v20a as v
import paper_evidence_v19 as paper

ev=v.ev
OUT=v.OUT
DOC=v.ROOT/'docs/modeling/CEVRE_PRO_V20A_GUVENILIRLIK_DOGRULAMA.md'


def plan():
    return {'script':ev.sha(Path(__file__)),'model_script':ev.sha(Path(v.__file__)),
        'scope':'Report frozen final metrics, component removal without refitting, physical flags, '
                'weights and integrity checks. No model selection.'}


def prepare():
    ev.save(OUT/'report_plan.json',plan())


def csv_file(path,rows):
    if not rows:return
    buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows);paper.write_text(path,buf.getvalue())


def run():
    assert ev.read(OUT/'report_plan.json')==plan()
    final=ev.read(OUT/'final_plan.json');assert final['bindings']==v.final_bindings()
    scores=ev.read(OUT/'final_scores.json')
    assert scores['plan']==ev.sha(OUT/'final_plan.json')
    assert scores['features']==ev.sha(OUT/'final/feature_hashes.json')
    cohort=ev.read(v.COHORT/'cohort_freeze.json');stations={w['station'] for w in cohort['windows']}
    assert not stations&set(ev.read(v.ROOT/'data/interim/modeling/reports/four_goal_stations_v14f/cohort_freeze.json')['accepted'][i]['station']
                            for i in range(len(ev.read(v.ROOT/'data/interim/modeling/reports/four_goal_stations_v14f/cohort_freeze.json')['accepted'])))
    for w in cohort['windows']:assert ev.sha(v.COHORT/'windows'/(w['id']+'.npz'))==w['sha256']
    hashes=ev.read(OUT/'final/feature_hashes.json')
    for name,h in hashes['files'].items():assert ev.sha(OUT/'final'/name)==h
    old=ev.read(v.ROOT/'data/interim/modeling/reports/paper_evidence_v19/audit.json')
    assert old['scores_sha256']==ev.sha(v.ROOT/'data/interim/modeling/reports/four_goal_final_v18/scores.json')
    release=ev.read(v.ROOT/'dist/project_delivery_v1_release.json')
    assert ev.sha(v.ROOT/release['package'])==release['package_sha256']
    bundle=v.ROOT/release['folder'];assert ev.sha(bundle/'bundle_manifest.json')==release['bundle_manifest_sha256']
    for name,h in ev.read(bundle/'bundle_manifest.json')['file_sha256'].items():assert ev.sha(bundle/name)==h
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    groups=v.prepared(v.read_cases('final'),floor)
    hp=ev.read(OUT/'frozen_gate.json')['parameters'];ab=[];weight_rows=[];physical=[]
    for (scenario,ch),gs in sorted(groups.items()):
        for g in gs:
            params=hp[f'{scenario}|{ch}'];w=v.gate(g['errors'],params['rho'],params['tau'])
            p=g['x']@w;y=g['y'];ok=np.isfinite(y)
            if not ok.any():continue
            loss=float(np.abs(p[ok]-y[ok]).mean())
            common={'station':g['station'],'window':g['window'],'fraction':g['fraction'],
                    'scenario':scenario,'channel':ev.CODES[ch]}
            weight_rows.append({**common,'var_weight':float(w[0]),'neural_weight':float(w[3:].sum()),
                'fallback':int(g['errors'] is None),'var_only':int(w[0]==1)})
            for j in range(3,7):
                reduced=w.copy();reduced[j]=0
                if reduced.sum()==0:continue
                reduced/=reduced.sum();q=g['x']@reduced
                ab.append({**common,'removed':v.COMPONENTS[j],
                    'full_nmae':loss,'removed_nmae':float(np.abs(q[ok]-y[ok]).mean()),
                    'delta':float(np.abs(q[ok]-y[ok]).mean()-loss)})
            if ch in (1,2,3,4):
                def flags(z):
                    u=z*scales[ch]+centers[ch];tol=1e-6*max(1,abs(centers[ch]),abs(scales[ch]))
                    return int(np.sum(ok&((u < -tol)|((u>14+tol) if ch==3 else False))))
                physical.append({**common,'truth':flags(y),'raw':flags(g['raw']@w),'projected':flags(p)})
    ab_summary=ev.summarize(ab,('scenario','channel','removed'),('full_nmae','removed_nmae','delta'))
    weight_summary=ev.summarize(weight_rows,('scenario','channel'),('var_weight','neural_weight','fallback','var_only'))
    phy=defaultdict(lambda:[0,0,0])
    for r in physical:
        for i,k in enumerate(('truth','raw','projected')):phy[r['channel']][i]+=r[k]
    ev.save(OUT/'diagnostics.json',{'report_plan':ev.sha(OUT/'report_plan.json'),
        'ablation':ab_summary,'weights':weight_summary,'physical_flags':dict(phy),
        'audit':{'stations':len(stations),'windows':len(cohort['windows']),
            'features_verified':len(hashes['files']),'v1_preserved':True,'v18_preserved':True},
        'scope':'Expert removal renormalizes fixed weights without refitting. Physical flag counts repeat across masks.'})
    csv_file(OUT/'summary.csv',scores['summary']);csv_file(OUT/'fraction_summary.csv',scores['by_fraction'])
    csv_file(OUT/'expert_ablation.csv',ab_summary);csv_file(OUT/'weights.csv',weight_summary)
    main={r['method']:r for r in scores['summary'] if r['scenario']=='single' and r['channel']=='00300'}
    primary=next(r for r in scores['contrasts'] if r['scenario']=='single' and r['channel']=='00300' and r['baseline']=='seasonal_var')
    def f(x):return 'tanımsız' if x is None else f'{x:.4f}'
    lines=['# V20a güvenilirlik doğrulaması','',
        f"{len(stations)} yeni istasyon ve {len(cohort['windows'])} adet 30 günlük blok değerlendirildi. Havza bağlantıları sınırlı bir mesafede tarandı. Hidrolojik bağımsızlık kesin olarak doğrulanamaz.",
        f"Önceden belirlenen birincil başarı ölçütü {'karşılandı' if scores['primary_success'] else 'karşılanmadı'}. İstasyon hedefi {'sağlandı' if final['station_goal_met'] else 'sağlanmadı'}.",
        f"VAR’a göre bağıl kazanç {f(primary['relative_gain'])}, kazanılan istasyon {primary['wins']}/{primary['stations']}. VAR eksi hibrit nMAE farkının %95 istasyon bootstrap aralığı [{f(primary['difference_95'][0])}, {f(primary['difference_95'][1])}].",
        '', '## Tek kanallı oksijen','', '| Yöntem | nMAE | Tepe hatası | Dip hatası | Yüksek olay F1 | Düşük olay F1 |',
        '|---|---:|---:|---:|---:|---:|']
    for m in ('reliable_hybrid','seasonal_var','interpolation','fixed_v15b','equal_four'):
        r=main[m];lines.append('| '+m+' | '+' | '.join(f(r[k]) for k in ('nmae','peak_error','dip_error','high_event_f1','low_event_f1'))+' |')
    lines += ['', '## Kesinti oranı','', '| Oran | Hibrit nMAE | VAR nMAE |','|---|---:|---:|']
    for frac in ev.read(v.CFG)['fractions']:
        subset={r['method']:r for r in scores['by_fraction'] if r['scenario']=='single' and r['channel']=='00300' and r['fraction']==frac}
        lines.append(f"| %{round(frac*100)} | {f(subset['reliable_hybrid']['nmae'])} | {f(subset['seasonal_var']['nmae'])} |")
    lines += ['', '## Uzman katkısı','',
        'Aşağıdaki fark, uzman çıkarılıp kalan ağırlıklar yeniden ölçeklendiğinde nMAE artışıdır. Pozitif değer uzmanın katkısıyla uyumludur.',
        '', '| Çıkarılan uzman | nMAE farkı |','|---|---:|']
    lines += [f"| {r['removed']} | {f(r['delta'])} |" for r in ab_summary if r['scenario']=='single' and r['channel']=='00300']
    wr=next(r for r in weight_summary if r['scenario']=='single' and r['channel']=='00300')
    lines += ['',f"Ortalama VAR ağırlığı {f(wr['var_weight'])}, sinir ağı toplam ağırlığı {f(wr['neural_weight'])}, yalnızca VAR kullanılan oran {f(wr['var_only'])}.",
        '', '## Fiziksel tarama','', '| Kanal | Gerçek | Ham | Sınır sonrası |','|---|---:|---:|---:|']
    lines += [f"| {ch} | {a} | {b} | {c} |" for ch,(a,b,c) in sorted(phy.items())]
    lines += ['', 'Bayraklar örtüşen maskeler boyunca tekrar içerir. pH aralığı tarama amaçlıdır. Fiziksel tutarlılığın tüm süreçlerini doğrulamaz.',
        '', '## Yöntem ve sınırlar','',
        'V13 istasyonlarında parametre seçimi dış istasyon katlarıyla değerlendirildi. V18 tanı verisi olarak bırakıldı. Yeni istasyonlarda parametreler sabit kaldı.',
        'Ana boşluk görünmezken iki adet iki günlük yapay boşluk ayrı ayrı değerlendirildi. Bu kısa boşlukların hata sıralaması uzun kopmalara tam taşınmayabilir. Yetersiz destek durumunda VAR kullanıldı.',
        'Yöntem geriye dönük boşluk doldurur. Çok değişkenli korelasyon, olay zamanı, süre ve varyans sonuçları sonuç dosyasındadır. F1 tanımlı bloklar yöntemler arasında değişebilir.',
        'Güven aralıkları istasyon düzeyinde betimseldir. Çoklu karşılaştırma düzeltmesi yapılmadı. V1 paketi ve V18 skor dosyası hash ile doğrulandı.',
        'Tablolar ve tanı kayıtları reliability_hybrid_v20a dizinindedir.','']
    paper.write_text(DOC,'\n'.join(lines))
    ev.save(OUT/'report_manifest.json',{'report':ev.sha(DOC),'diagnostics':ev.sha(OUT/'diagnostics.json'),
        'scores':ev.sha(OUT/'final_scores.json'),'plan':ev.sha(OUT/'report_plan.json')})
    print('V20a report complete',scores['primary_success'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
