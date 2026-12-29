"""Build an honest offline result explorer, final report and frozen runtime configuration."""
import argparse
import csv
import html
import io
import json
import math
import shutil
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from audit_four_arch_final_archive_v1 import REPORT_REL

DELIVERY_REL='dist/CEVRE_PRO_DELIVERY_v1'
CODES=('00010','00095','00300','00400','63680')
MODELS=('anchor_tcn','anchor_v','anchor_bigru','anchor_patch_transformer')
LABELS={'interpolation':'İnterpolasyon','anchor_tcn':'TCN','anchor_v':'Koşullu diffusion','anchor_bigru':'BiGRU','anchor_patch_transformer':'Transformer','four_weighted_adjusted':'Dört üyeli hibrit'}
CHANNELS={'00010':('Su sıcaklığı','°C'),'00095':('Özgül iletkenlik','µS/cm'),'00300':('Çözünmüş oksijen','mg/L'),'00400':('pH','pH'),'63680':('Bulanıklık','FNU')}
FAMILIES={'short':'Kısa','medium':'Orta','long':'Uzun'}


def config_for(root):
    root=Path(root);p=read_json(root/'configs/modeling/four_arch_final_evaluation_protocol_v1.json')
    trained=read_json(root/'data/interim/modeling/reports/four_arch_full_training_v1/report.json')
    scaler=read_json(root/p['scaler_report']);mask=read_json(root/'data/processed/masks_multistation_v1/manifest.json');plan=read_json(root/mask['mask_config'])
    return {'contract_id':'frozen_four_arch_application_bundle_v1','primary':'four_weighted_adjusted','component_order':list(MODELS),
        'backbone':p['backbone'],'diffusion':p['diffusion'],'new_architecture_settings':p['new_architecture_settings'],
        'scaler_candidate':p['scaler_candidate'],'scaler_parameters':scaler['candidates'][p['scaler_candidate']]['parameters'],
        'scaler_report_sha256':sha256(root/p['scaler_report']),'fusion_rules':read_json(root/p['fusion_transfer']),
        'fusion_transfer_sha256':sha256(root/p['fusion_transfer']),'metric_normalizer_iqr_by_channel':p['metric_normalizer_iqr_by_channel'],
        'window_families':plan['window_families'],'mask_patterns':plan['mask_patterns'],'channel_order':list(CODES),
        'checkpoints':{r['model']:{'path':'models/'+r['model']+'.pt','sha256':r['checkpoint_sha256'],'model_state_sha256':r['model_state_sha256']} for r in trained['records']},
        'train_station_ids':trained['train_station_ids'],'final_evaluation_report_sha256':sha256(root/REPORT_REL/'report.json'),
        'benchmark_final_freeze_sha256':read_json(root/REPORT_REL/'report.json')['final_freeze_sha256'],
        'sampling':p['sampling'],'post_test_model_or_weight_refitting':False,'application_adapter_added_after_frozen_benchmark':True,
        'natural_gap_accuracy_and_coverage_known':False}


def runtime_modules(root):
    # Import-time closure only. Unused training helpers in frozen modules do not
    # run. These are the same source bytes that backed the final evaluation.
    import ast
    base=Path(root)/'src/modeling';pending=['four_arch_experts_v1','interpolation_anchored_models_v1','multistation_scaling','multistation_dataset','multistation_torch_data'];seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);tree=ast.parse((base/(name+'.py')).read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node,ast.ImportFrom) and node.module and (base/(node.module+'.py')).exists():pending.append(node.module)
    return sorted(seen)


def example_files(folder,config):
    from datetime import datetime,timedelta,timezone
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);start=datetime(2027,1,1,tzinfo=timezone.utc);offset=142;duration=4
    fields=['timestamp_utc','split',*(c+'_'+s for c in CODES for s in ('value_raw','observed','approval_status','qualifier','target_value','target_mask'))]
    with (folder/'natural_demo.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for t in range(288):
            row={'timestamp_utc':(start+timedelta(minutes=15*t)).isoformat().replace('+00:00','Z'),'split':'inference_demo'}
            for i,c in enumerate(CODES):
                p=config['scaler_parameters'][c];value=p['center']+.02*p['scale']*math.sin(t/18+i)
                missing=c=='00300' and offset<=t<offset+duration
                row.update({c+'_value_raw':'' if missing else value,c+'_observed':0 if missing else 1,c+'_approval_status':'' if missing else 'Approved',
                    c+'_qualifier':'',c+'_target_value':'' if missing else value,c+'_target_mask':0 if missing else 1})
            w.writerow(row)
    atomic_json(folder/'query.json',{'station_id':'SYNTHETIC_DEMO','window_family':'short','window_start_utc':'2027-01-01T00:00:00Z',
        'mask_start_utc':(start+timedelta(minutes=15*offset)).isoformat().replace('+00:00','Z'),'masked_steps_per_channel':duration,'parameter_codes':['00300']})


def report_text(root,summary):
    macro={r['method']:r for r in summary['macro_by_method']};hyb=macro['four_weighted_adjusted'];base=macro['interpolation'];diff=macro['anchor_v']
    def number(v):return '—' if v is None else f'{v:.5f}'.replace('.',',')
    lines=['# CEVRE_PRO — Dört derin öğrenme algoritmasıyla su kalitesi boşluk doldurma','',
        '## Sonuç','',
        f'Dört üyeli üretken hibrit uygulanmış, beş TRAIN istasyonunda eğitilmiş ve eğitimde görülmeyen California istasyonunun önceden belirlenen alt kümesinde değerlendirilmiştir. Hibrit q50 NMAE {number(hyb["nmae"])}, interpolasyon {number(base["nmae"])}: hibritin hatası %{100*(hyb["nmae"]/base["nmae"]-1):.2f} yüksektir. Nokta doğruluğunda interpolasyonu geçme hedefi bu final alt kümesinde sağlanmamıştır.',
        f'Nominal %50/%90 hibrit aralıklarının gerçekleşen makro kapsamı %{100*hyb["coverage50"]:.2f}/%{100*hyb["coverage90"]:.2f}. Nominal düzeylere tam kalibrasyon göstermez. Makro fazla kapsama, bazı alt gruplardaki eksik kapsamayı ortadan kaldırmaz; kısa bulanıklıkta nominal %90 aralık kapsamı yaklaşık %77,99’dur.',
        '', '## Amaç ve ölçülebilir görev','',
        'USGS su kalitesi sensörlerinde kısa, orta ve uzun veri kopmalarını üretken modellerle doldurmak; özellikle görülmemiş istasyonda nokta doğruluğunu ve belirsizliği ölçmek. Doğal boşlukların bilinmeyen değerleri ground truth değildir. Benchmark, yalnız sayısal, Approved ve qualifier’ı boş gözlemlerden oluşturulan sentetik blackout maskeleridir.',
        '', '## Donmuş veri sözleşmesi','',
        'UTC 15 dakika grid; sabit kanal sırası: 00010 sıcaklık (°C), 00095 iletkenlik (µS/cm), 00300 çözünmüş oksijen (mg/L), 00400 pH, 63680 bulanıklık (FNU). Ham kaynaklar doldurulmadı, yumuşatılmadı veya clipping uygulanmadı. Doğal eksik, kalite dışı gözlem ve sentetik gizli uygun hedef ayrı sınıflardır.',
        'TRAIN: Smith Creek (01632900), James River (02035000), Roanoke (02054750), Illinois (05543010) ve kısmi kanallı Bad River (04027000). Florida (02292900) validation geliştirmede kullanıldı. California (11447650) final istasyonudur. İstasyonlar roller arasında bölünmez. Maskeler: 49.652 train, 20.268 validation, 46.608 final. Readiness, 0 hata ve 2 açıklanmış uyarı ile tamamlandı.',
        'Kısa: 15 dakika, 1/6/24 saat; orta: 2/3/7 gün; uzun: 14/17 gün. Beş tek kanal, iletkenlik+bulanıklık ve tüm beş kanal deseni var. 30 gün stres görevi V1 dışıdır.',
        '', '## Dört gerçek derin algoritma ve hibrit','',
        '1. Anchored TCN: mask-conditioned dilated residual temporal convolution; görünür iki sınırdan üretilen anchor üzerine residual nokta tahmini.',
        '2. Koşullu residual-v diffusion: TCN denoiser, 50 DDPM adımı, 100 üretim, chunk 8; temiz residual yerine native-v hedefiyle eğitim; fiziksel marjinal quantile çıktıları.',
        '3. Anchored patch-BiGRU: 16 adımlık patch’ler, 64 genişlik, 32 hidden çift yönlü GRU; 49.680 parametre.',
        '4. Anchored patch Transformer: 16 adımlık patch, 64 genişlik, 2 katman/4 head/128 FF; 97.808 parametre.',
        'Model girdisi 25 düzlem: 5 ölçekli görünür değer ve 4×5 maske. Blackout gerçek değeri model koşuluna verilmez. Scaler yalnız TRAIN uygun hücrelerinden pooled robust IQR ile fit edildi. Dört model de absolute_scaled çıktı verir; anchor bir kez eklenir, fiziksel birime ters dönüşüm bir kez uygulanır. Doğrusal interpolasyon retrospektiftir; sağ sınır gerçek zamanlı gelecekte bilinmeyebilir.',
        'Hibrit, deterministik üyelerin sabit quantile fonksiyonları ve diffusion quantile’larının aynı pozitif ağırlıklarla havuzudur. Her üye en az %10 katkı verir. 15 kanal/aile kuralı TRAIN iç fit fold kurallarının aritmetik ortalamasıdır. q50 korunarak signed interval deltalara göre iç içe aralıklar elde edilir. Bu bir probability mixture veya joint trajectory kalibrasyonu değildir.',
        '', '## Geliştirme, kalibrasyon ve tam bütçeli eğitim','',
        'İlk mutlak epsilon diffusion ve eşleştirilmiş kontrol 20.000’er adımla eğitildi. İlk diffusion Florida’da NMAE 0,57799, kontrol 0,20117, interpolasyon 0,08567 verdi; bu diffusion nihai seçilmedi. Train-only ters zincir tanıları ve residual-anchor geliştirmesi izledi.',
        'Dört mimari için TRAIN istasyonları dışarıda bırakılan FIT3/FIT4 geliştirmeleri tamamlandı. 628 iç maskenin 313’ü ağırlık seçimi, 315’i interval fit için ayrıldı; doğrudan etiketler ve tam pencereler roller arasında ayrıdır. Üst akış OOF veri soyundan dolayı tüm meta zinciri bağımsız veya conformal garantili değildir. 630 dış TRAIN maskesi tekrar kullanılmış keşifsel geliştirmedir; bağımsız final test değildir.',
        'Geliştirmede dört core istasyon makro hibrit NMAE 0,19169, interpolasyon 0,18178; bu sonuçlar final California skorlarıyla doğrudan eğitimden önce/sonra farkı değildir. İstasyon ve normalizer kapsamı değişir. Florida yeni temiz test olarak sunulmaz.',
        'Nihai adayın dört ağı beş TRAIN istasyonunda sıfırdan 20.000’er optimizer adımı, toplam 80.000 adımla eğitildi. Batch 2; ortak deterministik aile/istasyon/desen/süre çizelgesi, AdamW lr 0,001/weight-decay 0,0001, float32, terminal-only seçim; early stopping yok. Her 250 adımda optimizer/RNG checkpoint’i kaydedildi. Kayıtlı süre 88,81 dakika; 160.000 örnek maruziyeti. Yerine koyarak örnekleme tüm 49.652 maskenin tek tek işlendiği anlamına gelmez.',
        'Kalibrasyon, 2.000 adımlık FIT3 modellerinden 20.000 adımlık beş-istasyon modellere aktarıldı. Bu aktarım deneysel; kapsam garantisi yok. Test sonuçlarından sonra ağırlık, delta, scaler, checkpoint veya gating değiştirilmedi.',
        '', '## Dondurulmuş final değerlendirmesi','',
        'Gerçek dört terminal checkpoint baytı/state/başlangıç soyu Colab’da doğrulandı. Model/scaler/hibrit/metric/postprocessing/örnek frame’i hash’lerle frozen_for_final_test manifestine girdi. Ancak sonra California açıldı. 63 görevden metadata SHA sırasıyla ikişer farklı mevcut overlap cluster seçildi: 126 maske, 216 örnek/kanal, 108 stratum, 102.072 hücre. Bu 46.608 maskelik tam benchmark değildir. 126 hedefsiz forecast ve 100 physical draw/maske kaydedilip bütün kontroller geçtikten sonra yalnız seçili hedef görünümleri puanlandı.',
        'NMAE: örnek/kanal fiziksel MAE/TRAIN-IQR; sonra görev/kanal stratumunda eşit örnek ortalaması ve 108 stratum eşit makro. WIS, nominal %50/%90 interval skorlarının standart ağırlıklı toplamı/TRAIN-IQR’dır; düşük daha iyidir. WIS ve NMAE doğrudan karşılaştırılmaz. CI hesaplanmadı; tek final istasyonu ve iki maske/görev, yeni istasyon popülasyonuna geniş güven aralığı sağlamaz.',
        '', '| Yöntem | q50 NMAE | WIS | %50 kapsam | %90 kapsam | %90 genişlik/IQR |','|---|---:|---:|---:|---:|---:|']
    for name in ('interpolation','anchor_tcn','anchor_v','anchor_bigru','anchor_patch_transformer','four_weighted_adjusted'):
        r=macro[name];lines.append('| '+LABELS[name]+' | '+' | '.join((f'%{100*r[k]:.2f}' if k.startswith('coverage') and r[k] is not None else number(r[k])) for k in ('nmae','wis','coverage50','coverage90','width90_iqr'))+' |')
    lines.extend(['',f'Tek derin üyeler içinde TCN en düşük nokta hatasını verdi. Hibrit WIS, yalnız diffusion’a göre %{100*(1-hyb["wis"]/diff["wis"]):.2f} düşük; %90 genişliği ise %{100*(hyb["width90_iqr"]/diff["width90_iqr"]-1):.2f} yüksek. Kapsama ve genişlik maliyeti birlikte değerlendirilir. Tüm 216 örnek/kanalda interpolasyonun iki sınırı mevcut; ortak destek karşılaştırması aynı sayıları verir.',
        '', '## Kanal ve boşluk ailesi','', '| Aile / kanal | İnterpolasyon NMAE | Hibrit NMAE | Hibrit MAE (kanal birimi) | Hibrit signed bias | Hibrit %90 kapsam |','|---|---:|---:|---:|---:|---:|'])
    grouped={(r['window_family'],r['parameter_code'],r['method']):r for r in summary['by_family_channel']}
    for family in FAMILIES:
        for code in CODES:
            r=grouped[family,code,'four_weighted_adjusted'];b=grouped[family,code,'interpolation'];label=f'{FAMILIES[family]} / {CHANNELS[code][0]} ({CHANNELS[code][1]})'
            lines.append(f'| {label} | {number(b["nmae"])} | {number(r["nmae"])} | {number(r["mae_raw"])} | {number(r["bias_raw"])} | %{100*r["coverage90"]:.2f} |')
    lines.extend(['','Uzun bulanıklıkta hibrit NMAE 0,66140, interpolasyon 0,69407; yaklaşık %4,71 düşük. Diğer 14 kanal/aile grubunda hibrit nokta hatası daha yüksek. Bu gözlem test sonrası kural seçmek veya kazanan alt grubu tek başına genel başarı gibi sunmak için kullanılmadı.',
        '', '## Bağımsız denetim','',
        'Kullanıcının results(11).zip arşivi 17 dosya/16 çıktı hash’i ile doğrulandı. Fiziksel scored_cells.npz üzerinden 102.072 hedef hücresi için altı yöntemin 1.296 case, 648 stratum ve bütün sayısal özetleri bağımsız formüllerle yeniden hesaplandı. 126 forecast’in tahmin ve availability NPY bayt hash’leri yeniden üretildi: 252 eşleşme. Hibrit tüm hücrelerde donmuş kurallarla birebir eşleşti; maksimum fark 0. Toplam 14 freeze artifact ve 4 checkpoint referansı eğitimle bağlı.',
        'Ham 100-draw dosyaları ve checkpoint tensor baytları küçük sonuç ZIP’inde yok; bunların yerelde yeniden okunduğu söylenmez. Colab bu baytları final erişiminden önce doğruladı. Yerel denetim yeni final loader, inference, optimizer veya test sonrası fit çalıştırmadı.',
        '', '## Kullanım ve teslim sınırları','',
        'demo.html tüm 216 örnek/kanalın kayıtlı sonuçlarını inceler; yeni veri impute etmez. Grafik yalnız gösterimde örneklenir; metrikler bütün hücrelerden hesaplanır. Dosya çevrimdışı açılır; modeller arasında görünüm değiştirmek donmuş birincil kararı değiştirmez.',
        'runtime/impute_window_v1.py dört donmuş ağı kullanarak 32 sütunlu işlenmiş CSV’de açıkça seçilmiş doğal boşluğu doldurur. Bu uygulama adaptörü benchmarktan sonra eklendi; eski California rakamları doğal boşluk uygulamasının doğruluk/kalibrasyon kanıtı değildir. Girdi CSV’si değişmez, model tahminleri yeni predictions.csv ve filled_view.csv dosyalarına yazılır. İmpute hücresi kaynak gözlem/Approved ground truth statüsüne geçirilmez. Query doğal eksik olmalı; kalite dışı veya mevcut gözlemleri doldurmak reddedilir. V1 aile/süre/desen/context sınırları korunur; final-test CSV’si uygulama aracıyla yeniden kullanılmaz.',
        'Dört gerçek ağırlık dosyası Drive’dadır. Son dışa aktarma komutu hash’leri doğrular ve yalnız TRAIN görünür örneklerde hedef erişimi kapalı sayısal eşdeğerlik kontrolünden sonra taşınabilir model arşivini oluşturur. Henüz bu dosyalar teslim klasöründe yoksa yerel önizlemeyi tam ağırlıklı model paketi diye sunma.',
        '', '## Değerlendirme','',
        'Veri mühendisliği, dört algoritmalı hibrit geliştirme, büyük bütçeli eğitim ve önceden ilan edilen sınırlı final değerlendirmesi tamamlandı. Nokta doğruluğunda interpolasyonu aşma ve tüm kanallarda nominal belirsizlik güvenilirliği hedefi gösterilemedi. Sonuçlar güçlü baseline’ın gerekliliğini ve kalibrasyon transferi sorununu ortaya koymaktadır. Tam 46.608 maskelik benchmark, birden çok yeni final istasyon, bağımsız kalibrasyon ve gerçek doğal boşlukların dış doğrulaması ileriki çalışmadır; dört günlük prototip tesliminin gerçekleşmiş kanıtı gibi sunulmaz.',
        '', '## Yetkili kayıtlar','',
        'Veri sözleşmesi:docs/DATA_ENGINEERING_HANDOFF.md ve donmuş split/mask manifestleri. Geliştirme:four_arch_development_v1. Tam eğitim:four_arch_full_training_v1. Final:four_arch_final_evaluation_v1. Teslimde reports/ klasöründeki manifest,score,freeze ve ham hücre arşivleri bu raporun hesaplanabilir dayanaklarıdır.',
        '', 'Final rapor SHA-256:12ba2656445643921291009ec486deee538178e8ecc1d386f3523544a1a3f982. Final-freeze:9defbcbd25059f773826c3611f700284071ae71e11e41dc68ee71c3e49f8759d. Nihai benchmark kod/protokol/checkpoint/ağırlık/delta kararları değiştirilemez.'])
    return '\n'.join(lines)+'\n'


def report_html(markdown):
    blocks=[];table=[];in_list=False
    def flush_table():
        nonlocal table
        if not table:return
        rows=[r for r in table if not all(set(c.strip())<=set('-: ') for c in r)]
        blocks.append('<div class="table-wrap"><table>'+''.join('<tr>'+''.join(('<th>' if i==0 else '<td>')+html.escape(c.strip())+('</th>' if i==0 else '</td>') for c in r)+'</tr>' for i,r in enumerate(rows))+'</table></div>');table=[]
    for line in markdown.splitlines():
        if line.startswith('|'):table.append(line.strip('|').split('|'));continue
        flush_table()
        if not line:continue
        if line.startswith('# '):blocks.append('<h1>'+html.escape(line[2:])+'</h1>')
        elif line.startswith('## '):blocks.append('<h2>'+html.escape(line[3:])+'</h2>')
        else:blocks.append('<p>'+html.escape(line)+'</p>')
    flush_table()
    return '<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CEVRE_PRO Sonuç Raporu</title><style>body{font:16px/1.65 system-ui,sans-serif;color:#182331;max-width:1100px;margin:32px auto;padding:0 22px}h1{font-size:29px;line-height:1.25}h2{font-size:22px;margin-top:32px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}th,td{padding:9px;border-bottom:1px solid #dce3e8;text-align:right}th:first-child,td:first-child{text-align:left}.table-wrap{overflow:auto}p{margin:14px 0}@media print{body{font-size:10pt;margin:0;padding:0}h1{font-size:19pt}h2{font-size:13pt;break-after:avoid}table{font-size:8pt}tr{break-inside:avoid}.table-wrap{overflow:visible}a{color:inherit}}</style><body>'+''.join(blocks)+'</body></html>'


def build(root):
    import numpy as np
    root=Path(root).resolve();source=root/REPORT_REL;r=read_json(source/'report.json');audit=read_json(source/'archive_validation.json')
    if audit['status']!='passed_four_arch_bounded_final_archive_v1' or sha256(source/'report.json')!=audit['report_sha256'] or any(sha256(source/a['path'])!=a['sha256'] for a in r['output_artifacts']):raise ValueError('Verified final artifacts changed')
    folder=root/DELIVERY_REL;folder.mkdir(parents=True,exist_ok=True);config=config_for(root);atomic_json(folder/'config/model_bundle.json',config)
    for name in runtime_modules(root):
        target=folder/'runtime'/(name+'.py');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/'src/modeling'/(name+'.py'),target)
    shutil.copyfile(root/'src/modeling/impute_window_v1.py',folder/'runtime/impute_window_v1.py')
    example_files(folder/'examples',config)
    reports=folder/'reports';reports.mkdir(exist_ok=True)
    for name in ('report.json',*(a['path'] for a in r['output_artifacts']),'archive_validation.json'):shutil.copyfile(source/name,reports/name)
    summary=read_json(source/'summary.json');text=report_text(root,summary)
    (folder/'PROJE_SONUC_RAPORU.md').write_text(text,encoding='utf-8');(folder/'PROJE_SONUC_RAPORU.html').write_text(report_html(text),encoding='utf-8')
    with np.load(source/'scored_cells.npz',allow_pickle=False) as raw:q=raw['quantiles'];y=raw['targets']
    frame=read_json(source/'metadata_frame.json');scores={(a['example_id'],a['parameter_code'],a['method']):a for a in csv.DictReader((source/'example_channel_scores.csv').open(encoding='utf-8'))}
    cases=[];offset=0
    for m in frame['examples']:
        codes=sorted(m['parameter_codes']);length=m['masked_steps_per_channel'];count=length*len(codes)
        qs=q[offset:offset+count].reshape(length,len(codes),6,5);ys=y[offset:offset+count].reshape(length,len(codes));positions=np.unique(np.linspace(0,length-1,min(length,420),dtype=int))
        for ci,c in enumerate(codes):
            metrics={method:{k:(float(v) if v else None) for k,v in scores[m['example_id'],c,method].items() if k in ('nmae','mae_raw','bias_raw','wis','coverage50','coverage90','width90_iqr')} for entry in summary['macro_by_method'] for method in [entry['method']]}
            def values(v):return np.round(v[positions],7).tolist()
            cases.append({'id':m['example_id']+'|'+c,'example_id':m['example_id'],'channel':c,'family':m['window_family'],'pattern':m['pattern_id'],'duration':length,
                'start':m['mask_start_utc'],'indices':positions.tolist(),'target':values(ys[:,ci]),'points':[values(qs[:,ci,j,2]) for j in range(6)],
                'hybrid_bands':[values(qs[:,ci,5,k]) for k in (0,1,3,4)],'diffusion_bands':[values(qs[:,ci,2,k]) for k in (0,1,3,4)],'metrics':metrics})
        offset+=count
    data={'summary':summary,'cases':cases,'methods':['interpolation',*MODELS,'four_weighted_adjusted'],'labels':LABELS,'channels':CHANNELS,'families':FAMILIES}
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template=(root/'src/modeling/templates/result_explorer_v1.html').read_text(encoding='utf-8')
    (folder/'demo.html').write_text(template.replace('/*__RESULT_DATA__*/',payload),encoding='utf-8')
    readme='''# CEVRE_PRO — Teslim ve kullanım

1. `demo.html` dosyasına çift tıkla: tüm216örnek/kanalın kayıtlı final sonuçlarını incele. Yeni model çıkarımı yapmaz. İnternet gerekmez.
2. `PROJE_SONUC_RAPORU.html` veya `.md` raporunu aç. HTML raporu tarayıcıdan yazdırıp PDF olarak kaydedebilirsin.
3. `reports/` altındaki CSV/JSON/NPZ dosyaları denetlenen gerçek126maskelik final sonucudur.46.608tambenchmark değildir.

## Yeni doğal boşluk doldurma

Tam model paketi `models/` altında dört `.pt` dosyası ve `bundle_manifest.json` içerir. Bunlar yoksa klasör yalnız yerel teslim önizlemesidir; Drive dışa aktarımı henüz tamamlanmamıştır. Son export gerçek ağırlıkları ve hedef erişimi kapalı TRAIN-parite kontrolünü ekler.

Python3.13.x/NumPy2.1.3/Torch2.11.0 ortamını kullan; mevcut Colab Torch/CUDA paketlerini değiştirme. Kod bağımlılıkları runtime/ içinde, scaler/kurallar config/ içindedir. Beş orijinal veri istasyonunu yeniden indirmen gerekmez.

```text
python runtime/impute_window_v1.py --bundle . --input examples/natural_demo.csv --query examples/query.json --output-dir demo_prediction --device auto
```

`natural_demo.csv` yapay sinyal üzerinde bir saatlik DO boşluğu olan kullanım örneğidir; gerçek USGS veya başarı ölçümü değildir. Kendi32sütunlu işlenmiş CSV dosyanı ve query.json dosyanı aynı biçimde verebilirsin. Query alanları: station_id,window_family,window_start_utc,mask_start_utc,masked_steps_per_channel,parameter_codes. UTC15dk; pencere ve boşluk süreleri aşağıdaki V1 sınırlarında olmalıdır. CSV’deki Approved/boşqualifier/target_mask sözleşmesi korunur. Query yalnız observed=0 doğal eksikleri kapsayabilir; kalite dışı gözlem veya bilinen hedef sorgusu reddedilir.

Kısa pencere3gün, boşluk15dk/1/6/24saat; orta pencere14gün, boşluk2/3/7gün; uzun pencere30gün, boşluk14/17gün. Beş tek kanal, iletkenlik+bulanıklık veya tümbeşkanal deseni desteklenir. Mincontextiki yanda kısa6saat/orta1gün/uzun6gün. Tüm girdinin penceresi eksiksiz15dk grid içermeli; doğal ve kalite dışı değerler ayrı kalır.

Yeni ve boş output-dir seç. Çıktı predictions.csv fiziksel q05/q25/q50/q75/q95 ve dört bileşeni, filled_view.csv kaynak ile model değerlerini ayrı sütunlarda, diffusion_draws.npy100fizikselüretimi, run_manifest.json kaynak/modelhash ve provenance içerir. Orijinal CSV değişmez; impute değer target_mask=1 veya Approved ground truth yapılmaz. Hiçbir eğitim,scalerfit,hibritrefit veya GTskoru çalışmaz. Araç donmuş California final CSV’sini yeniden kullanmaz.

Gerçek doğal boşlukta doğruluk bilinmez. Belirsizlik garantisi yok. Bu kullanım adaptörü final benchmarktan sonra eklendi; benchmark sonuçları doğal boşluk adaptörünün saha başarısı değildir. Birincil hibrit ve ağırlıkları sonuçtan sonra değiştirilmedi. Nihai benchmarkta interpolasyon daha düşük nokta hatası verdi; hibrit NMAE0,11328/interpolasyon0,10306. Nominal%50/%90 hibrit kapsamı%68,20/%95,37; tüm alt gruplarda güvenilir kalibrasyon iddiası yok.
'''
    (folder/'README_KULLANIM.md').write_text(readme,encoding='utf-8')
    result={'status':'prepared_delivery_preview_weights_export_pending','folder':DELIVERY_REL,'final_report_sha256':audit['report_sha256'],
        'demo_case_channel_count':len(cases),'demo_source_cells':102072,'source_scores_changed':False,'models_present':False,'new_model_or_scaler_fit':False,
        'new_final_test_inference':False,'application_adapter_added_after_frozen_benchmark':True}
    atomic_json(root/'data/interim/modeling/reports/project_delivery_v1/preparation.json',result);print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args()
    import sys
    sys.path.insert(0,str(a.root/'data/interim/modeling/local_numeric_runtime_v1'));build(a.root)
