"""Audit frozen V18 evidence and generate paper-ready tables and figures."""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

import four_goal_final_v18 as final
import evaluate_four_goal_final_v18 as evaluation

ev=final.ev
ROOT=final.ROOT
OUT=ROOT/'data/interim/modeling/reports/paper_evidence_v19'
DOC=ROOT/'docs/modeling/CEVRE_PRO_V19_MAKALE_KANIT_DOSYASI.md'
FIG=ROOT/'docs/modeling/figures/v19'


def write_text(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    data=text.encode('utf-8')
    if path.exists() and path.read_bytes()!=data:raise FileExistsError(path)
    if not path.exists():path.write_bytes(data)


def audit():
    plan=ev.read(final.OUT/'plan.json');assert plan['bindings']==final.bindings()
    hashes=ev.read(final.OUT/'forecast_hashes.json');assert hashes['plan']==ev.sha(final.OUT/'plan.json')
    for name,h in hashes['files'].items():assert ev.sha(final.OUT/name)==h
    cohort=ev.read(final.COHORT/'cohort_freeze.json')
    stations={w['station'] for w in cohort['windows']}
    assert len(stations)==len(cohort['accepted'])
    source=ROOT/'data/interim/modeling/reports'
    prior=ev.read(source/'four_goal_stations_v14/plan.json')
    assert not stations&set(prior['excluded_stations'])
    assert not {s['huc12'][:4] for s in cohort['accepted']}&set(prior['excluded_huc4'])
    screens={r['station_id']:r for v in ('v14','v14c','v14e')
        for r in ev.read(source/('four_goal_stations_'+v)/'network_screen.json')['candidates']}
    assert all(screens[s]['status']=='candidate' and not screens[s]['prior_links']
               and not set(screens[s]['links'])&stations for s in stations)
    for a,b in itertools.combinations(cohort['windows'],2):
        if a['station']==b['station']:
            from datetime import datetime
            assert abs((datetime.fromisoformat(a['start_utc'])-datetime.fromisoformat(b['start_utc'])).total_seconds()) >= (a['days']+7)*86400
    for w in cohort['windows']:assert ev.sha(final.COHORT/'windows'/(w['id']+'.npz'))==w['sha256']
    weights,hybrid,abl,event=evaluation.load_weights()
    for bank in (weights,hybrid,abl):
        for group in bank.values():
            for w in group.values():
                a=np.array(w);assert np.all(a>=-1e-9) and abs(a.sum()-1)<1e-6
    for w in event.values():
        a=np.array(w);assert np.all(a>=-1e-9) and abs(a.sum()-1)<1e-6
    training=set(ev.read(final.fusion.OUT/'frozen_weights.json')['training_stations'])
    assert not stations&training
    release=ev.read(ROOT/'dist/project_delivery_v1_release.json');bundle=ROOT/release['folder']
    manifest=ev.read(bundle/'bundle_manifest.json');historic=ROOT/'data/interim/modeling/reports/four_arch_final_evaluation_v1'
    assert ev.sha(ROOT/release['package'])==release['package_sha256']
    assert ev.sha(bundle/'bundle_manifest.json')==release['bundle_manifest_sha256']
    assert ev.sha(historic/'report.json')==manifest['final_evaluation_report_sha256']
    assert ev.sha(historic/'final_freeze.json')==manifest['final_freeze_sha256']
    for name,h in manifest['file_sha256'].items():assert ev.sha(bundle/name)==h
    assert ev.read(ROOT/'data/interim/modeling/reports/project_delivery_export_v1/report.json')['final_evaluation_report_sha256']==manifest['final_evaluation_report_sha256']
    scores=ev.read(final.OUT/'scores.json');assert scores['plan']==ev.sha(final.OUT/'plan.json')
    amendment=ev.read(final.OUT/'auxiliary_amendment_v18a.json')
    assert amendment['source_sha256']==ev.sha(ROOT/'src/modeling/evaluate_four_goal_final_v18.py')
    assert amendment['adapter_sha256']==ev.sha(ROOT/'src/modeling/evaluate_four_goal_auxiliary_v18a.py')
    lookup={(r['window'],r['fraction'],r['scenario'],r['channel'],r['method']):r['nmae'] for r in scores['rows']}
    _,centers,scales=ev.forecast.v7.environment();checked=0
    for w in cohort['windows']:
        with np.load(final.COHORT/'windows'/(w['id']+'.npz'),allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,label,hidden,ti,channels in final.cases(w,plan):
            if label!='single_2':continue
            name=f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'
            with np.load(final.OUT/name,allow_pickle=False) as f:
                a=f['anchor'][:,0];y=f['target'][:,0];x=f['experts'][:,:,0];vp=f['var'][:,0]
            daily=ev.daily(z,2,ti);daily=np.where(np.isfinite(daily),daily,a)
            p=np.maximum(np.column_stack([a,daily,vp,*x])@np.array(hybrid['2|single']['four_plus_var']),-centers[2]/scales[2])
            m=np.isfinite(y)&np.isfinite(p)
            for method,pred in [('four_plus_var',p),('interpolation',a)]:
                expected=lookup[(w['id'],frac,'single','00300',method)]
                assert abs(float(np.abs(pred[m]-y[m]).mean())-expected)<1e-9
                checked+=1
    return {'status':'passed','stations':len(stations),'windows':len(cohort['windows']),
        'huc8':len({w['huc8'] for w in cohort['windows']}),'huc2':len({w['huc2'] for w in cohort['windows']}),
        'forecasts_verified':len(hashes['files']),'primary_metrics_recomputed':checked,
        'development_station_overlap':len(stations&training),'v1_preserved':True,
        'prior_exposure_station_overlap':0,'prior_exposure_huc4_overlap':0,
        'bounded_network_selected_links':0,'network_screen_km':2000,
        'auxiliary_amendment_sha256':ev.sha(final.OUT/'auxiliary_amendment_v18a.json'),
        'v1_bundle_files_verified':len(manifest['file_sha256']),
        'independence_certified':False,'final_plan_sha256':ev.sha(final.OUT/'plan.json'),
        'scores_sha256':ev.sha(final.OUT/'scores.json'),'auxiliary_sha256':ev.sha(final.OUT/'auxiliary.json')}


def export_csv(path,rows):
    import io
    if not rows:return
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows);write_text(path,stream.getvalue())


def bar_figure(path,title,items):
    width=780;height=88+len(items)*43;maxv=max(v for _,v in items) or 1
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="24" y="32" font-family="Arial" font-size="19" fill="#183044">{escape(title)}</text>']
    for i,(label,v) in enumerate(items):
        y=58+i*43;length=410*v/maxv
        out.extend([f'<text x="24" y="{y+17}" font-family="Arial" font-size="14" fill="#183044">{escape(label)}</text>',
            f'<rect x="260" y="{y}" width="{length:.2f}" height="24" rx="3" fill="#287e91"/>',
            f'<text x="{270+length:.2f}" y="{y+17}" font-family="Arial" font-size="14" fill="#183044">{v:.4f}</text>'])
    out.append('</svg>');write_text(path,'\n'.join(out)+'\n')


def run():
    proof=audit();scores=ev.read(final.OUT/'scores.json');aux=ev.read(final.OUT/'auxiliary.json')
    diag=ev.read(final.OUT/'diagnostics.json');plan=ev.read(final.OUT/'plan.json')
    summary=scores['summary'];o2=[r for r in summary if r['scenario']=='single' and r['channel']=='00300']
    by={r['method']:r for r in o2}
    contrast=next(r for r in scores['contrasts'] if r['scenario']=='single' and r['channel']=='00300' and r['baseline']=='interpolation')
    gain=contrast['relative_gain'];ci=contrast['paired_station_bootstrap_95']
    gate=gain is not None and gain>=plan['descriptive_success']['relative_gain'] and contrast['station_wins']/contrast['stations']>=.8 and ci[0]>0
    rel=defaultdict(list)
    for r in diag['relations']:rel[r['method']].append(r['correlation_error'])
    rel={k:float(np.mean(v)) for k,v in rel.items()}
    phys=defaultdict(lambda:[0,0,0])
    for r in diag['physical']:
        if r['method']=='four_plus_var':
            for i,k in enumerate(('truth_flags','raw_flags','projected_flags')):phys[r['channel']][i]+=r[k]
    ev.save(OUT/'audit.json',proof)
    export_csv(OUT/'summary.csv',summary)
    export_csv(OUT/'fraction_summary.csv',scores['by_fraction'])
    export_csv(OUT/'context_summary.csv',aux['context_summary'])
    export_csv(OUT/'probability_summary.csv',aux['probability_summary'])
    export_csv(OUT/'sensor_ablation.csv',diag['sensor_ablation']['summary'])
    export_csv(OUT/'contrasts.csv',[{k:v for k,v in r.items() if k!='station_deltas'} for r in scores['contrasts']])
    methods=['interpolation','daily_median','seasonal_var','equal_four','point_fusion','four_plus_var','event_fusion']
    bar_figure(FIG/'oxygen_nmae.svg','Oksijen · tek kanal · %40–60 kopma · nMAE',
        [(m,by[m]['nmae']) for m in methods])
    eventmethods=['interpolation','seasonal_var','four_plus_var','event_fusion']
    bar_figure(FIG/'oxygen_events.svg','Oksijen · tepe hatası · standart ölçek',
        [(m,by[m]['peak_error']) for m in eventmethods])
    def fmt(v):return 'tanımsız' if v is None else f'{v:.4f}'
    lines=['# CEVRE PRO V19 makale kanıt dosyası','',
        '## Kapsam ve karar','',
        f"{proof['stations']} istasyon, {proof['windows']} adet 30 günlük blok, {proof['huc8']} HUC8 ve {proof['huc2']} HUC2 bölgesi değerlendirildi.",
        f"Önceden belirlenen oksijen ölçütü {'karşılandı' if gate else 'karşılanmadı'}. İnterpolasyona göre bağıl kazanç {fmt(gain)}; istasyon kazanımı {contrast['station_wins']}/{contrast['stations']}; eşleştirilmiş %95 bootstrap aralığı [{fmt(ci[0])}, {fmt(ci[1])}].",
        'İstasyon ve havza taraması hidrolojik bağımsızlığı kesin olarak kanıtlamaz. Aynı istasyonun blokları ve iç içe maskeler bağımsız tekrar sayılmadı.',
        f"İstasyon hedefi {'sağlandı' if plan['station_goal_met'] else 'sağlanmadı'}. V1 teslimi, final raporu ve paket SHA-256 ile doğrulandı. Eğitim ve dışa aktarma yeniden çalıştırılmadı.",
        '', '## 1. Uzun kesintiler','',
        'Tek kanallı oksijen sonuçları, istasyon eşit ağırlıklı ve %40, %50, %60 maskelerin ortalamasıdır. nMAE, V1 ölçeğine bölünmüş mutlak hatadır.',
        '', '| Yöntem | nMAE |','|---|---:|']
    lines += [f"| {m} | {fmt(by[m]['nmae'])} |" for m in methods]
    lines += ['', '| Kesinti | Dört artı VAR | İnterpolasyon |','|---:|---:|---:|']
    for fraction in plan['fractions']:
        sub={r['method']:r for r in scores['by_fraction'] if r['scenario']=='single'
             and r['channel']=='00300' and r['fraction']==fraction}
        lines.append(f"| %{round(fraction*100)} | {fmt(sub['four_plus_var']['nmae'])} | {fmt(sub['interpolation']['nmae'])} |")
    lines += ['', '| Tekil referans | Bağıl kazanç | Kazanan istasyon | %95 aralık |',
        '|---|---:|---:|---|']
    for r in scores['contrasts']:
        if r['scenario']=='single' and r['channel']=='00300':
            lo,hi=r['paired_station_bootstrap_95']
            lines.append(f"| {r['baseline']} | {fmt(r['relative_gain'])} | {r['station_wins']}/{r['stations']} | [{fmt(lo)}, {fmt(hi)}] |")
    lines += ['', '## 2. Çok değişkenli katkı','',
        'Tüm kanallar gizli senaryosunda yöntemlerin kanal çiftleri ve gecikmeler üzerindeki ortak destekli korelasyon hatası aşağıdadır. Tekli, ikili ve kademeli kopma sonuçları ve çıkarma deneyleri CSV tablolarında yer alır.',
        '', '| Yöntem | Ortalama korelasyon hatası |','|---|---:|']
    lines += [f'| {m} | {fmt(v)} |' for m,v in sorted(rel.items())]
    lines += ['', 'Oksijen hedefinde ek bir sensörün kaldırılmasıyla nMAE değişimi aşağıdadır. Pozitif değer, ek kanal kaldırılınca hatanın arttığını gösterir.',
        '', '| Kaldırılan kod | Dört artı VAR hata değişimi | İstasyon |','|---|---:|---:|']
    lines += [f"| {r['removed_channel']} | {fmt(r['removal_delta'])} | {r['stations']} |"
        for r in diag['sensor_ablation']['summary'] if r['channel']=='00300' and r['method']=='four_plus_var']
    lines += ['', '## 3. Ekstrem olaylar','',
        'Tepe ve dip hatası standart ölçektedir. Zaman ve süre saat cinsindendir. Olay eşleştirmesi görünür verinin p10/p90 eşiklerini ve en az 0,1 kesişim/birleşim oranını kullanır.',
        '', '| Yöntem | Tepe | Dip | Tepe zamanı | Yüksek süre | Varyans hatası |','|---|---:|---:|---:|---:|---:|']
    lines += [f"| {m} | {fmt(by[m]['peak_error'])} | {fmt(by[m]['dip_error'])} | {fmt(by[m]['peak_time_hours'])} | {fmt(by[m]['high_duration_hours'])} | {fmt(by[m]['variance_error'])} |" for m in eventmethods]
    lines += ['', '| Oksijen dağılımı | CRPS | %80 kapsama | %80 genişlik |',
        '|---|---:|---:|---:|']
    lines += [f"| {r['method']} | {fmt(r['crps'])} | {fmt(r['coverage_0.8'])} | {fmt(r['width_0.8'])} |"
        for r in aux['probability_summary'] if r['channel']=='00300']
    lines += ['', 'Ortak artık yollarının CRPS ve kapsama sonuçları olasılıksal tabloda yer alır. 32 örnek ve dairesel kaydırma sınırlıdır. V16 difüzyon pilotu keşifseldir.',
        '', '## 4. Fiziksel ve çevresel tutarlılık','',
        'Aşağıdaki sayılar dört artı VAR için gerçek, ham tahmin ve sınır uygulanan tahmin bayraklarıdır. pH 0–14 dışı tarama bayrağıdır. Negatif iletkenlik, oksijen ve bulanıklık sınırla düzeltilir.',
        '', '| USGS kodu | Gerçek | Ham | Sınır sonrası |','|---|---:|---:|---:|']
    lines += [f'| {ch} | {v[0]} | {v[1]} | {v[2]} |' for ch,v in sorted(phys.items())]
    lines += ['', '| Bağlam | Yöntem | Oksijen nMAE | İstasyon |','|---|---|---:|---:|']
    lines += [f"| {r['scope']} | {r['method']} | {fmt(r['nmae'])} | {r['stations']} |" for r in aux['context_summary']]
    lines += ['', 'Bağlam karşılaştırması yalnızca ortak veri desteğinde yapılır. ERA5 yeniden analizdir. Doygunluk hesabı yaklaşık olup fiziksel sınırlar nedensellik kanıtlamaz.',
        '', '## Yöntem ve sınırlamalar','',
        'V15 ağırlıkları, V16 olay seçimi ve V17 bağlam düzeltmeleri yalnızca geliştirme verisinden elde edildi. V18 planı ve kodu çıkarımdan önce donduruldu. Yeni istasyonlarda yeniden ağırlık öğrenilmedi. Dört sinir ağı uzmanı, interpolasyon, günlük medyan ve mevsimsel VAR birlikte değerlendirildi. İkili ve kademeli kopmalarda tek kanal ağırlıkları aktarılır.',
        'Deney geriye dönük boşluk doldurmadır. Boşluk öncesi ve sonrası gözlemler kullanılabilir. Sonuçlar gerçek zamanlı tahmin başarısı olarak yorumlanmamalıdır. Günlük medyan ve VAR her pencerede yalnızca görünür gözlemlerden hesaplanır.',
        'nMAE farklarının bootstrap aralıkları istasyon düzeyindedir ve betimseldir. Çoklu karşılaştırmalar için düzeltme yapılmadı. İstasyon seçimi beş kanalın ortak bulunabilirliğine bağlıdır. Bölgesel ve zamansal genelleme ayrıca sınanmalıdır.',
        '', '## Kanıt ve yeniden üretim','',
        'V18 planı, tahmin hash listesi, scores.json, diagnostics.json ve auxiliary.json aynı rapor dizinindedir. V19 CSV tabloları ve audit.json ayrı sürüm dizinindedir. V1 arşivi korunmuştur.',
        'Şekiller figures/v19 dizinindedir. Ana değerlendirme evaluate_four_goal_final_v18.py run ile, ek değerlendirme evaluate_four_goal_auxiliary_v18a.py ile üretilir. V18a, V17 ağırlıklarının matris boyutunu düzeltir. Tamamlanmış eğitim veya dışa aktarma hücreleri çalıştırılmaz.','']
    lines += ['## Veri ve yöntem kaynakları','',
        '[USGS Water Data API](https://api.waterdata.usgs.gov/docs/ogcapi) ve [USGS OWQ 2011.03](https://water.usgs.gov/water-resources/memos/documents/WQ.2011.03.pdf).',
        '[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).','']
    write_text(DOC,'\n'.join(lines))
    print('V19 completed',proof['stations'],'stations; primary gate',gate)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['run']);p.parse_args();run()
