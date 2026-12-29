"""Post-evaluation diagnostics for V19, with no refitting or cohort changes."""
from statistics import mean

import paper_evidence_v19 as paper

ev=paper.ev
ROOT=paper.ROOT
OUT=paper.OUT
DOC=ROOT/'docs/modeling/CEVRE_PRO_V19A_TANI_EKI.md'


def run():
    scores=ev.read(paper.final.OUT/'scores.json')
    aux=ev.read(paper.final.OUT/'auxiliary.json')
    weights=ev.read(paper.ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b/frozen_weights.json')
    rows=[r for r in scores['rows'] if r['scenario']=='single' and r['channel']=='00300']
    def avg(method,station=None,field='nmae'):
        return mean(r[field] for r in rows if r['method']==method and
                    (station is None or r['station']==station) and r[field] is not None)
    contrast=next(r for r in scores['contrasts'] if r['scenario']=='single' and
                  r['channel']=='00300' and r['baseline']=='interpolation')
    stations=sorted(contrast['station_deltas'],key=contrast['station_deltas'].get)
    methods=('interpolation','seasonal_var','statistical_only','four_plus_var',
             'without_anchor_tcn','without_anchor_v','without_anchor_bigru','without_anchor_patch_transformer')
    lines=['# V19a tanı eki','',
        'Bu inceleme V18 sonuçları görüldükten sonra hazırlanmıştır. İstasyonlar çıkarılmadı, ağırlıklar değiştirilmedi ve modeller yeniden eğitilmedi.',
        '', '## Birincil sonucun yorumu','',
        f"Dört artı VAR nMAE {avg('four_plus_var'):.4f}, interpolasyon {avg('interpolation'):.4f}, mevsimsel VAR {avg('seasonal_var'):.4f}.",
        f"İnterpolasyona karşı {contrast['station_wins']}/{contrast['stations']} istasyonda kazanım vardır. %95 aralık, istasyon bazında interpolasyon eksi hibrit nMAE farkı için [{contrast['paired_station_bootstrap_95'][0]:.4f}, {contrast['paired_station_bootstrap_95'][1]:.4f}] değeridir.",
        'Aralık sıfırı içerdiği için önceden belirlenen başarı ölçütü karşılanmadı. Tekil VAR karşılaştırması da dört artı VAR aleyhinedir.',
        '', '## Uzman çıkarma karşılaştırması','',
        'Çıkarılan uzman dışındaki ağırlıklar V15c geliştirme aşamasında yeniden öğrenildi. Aşağıdaki sonuçlar V18’de yeniden ayarlanmadı.',
        '', '| Yöntem | Oksijen nMAE |','|---|---:|']
    lines += [f'| {m} | {avg(m):.4f} |' for m in methods]
    lines += ['', '## En düşük istasyon farkları','',
        'Aşağıdaki üç istasyon, interpolasyon eksi hibrit farkı en düşük olduğu için sonradan seçildi. Tüm istasyonlar ana sonuca dahildir.',
        '', '| İstasyon | İnterpolasyon | Hibrit | Yama dönüştürücü | Bu uzman olmadan |',
        '|---|---:|---:|---:|---:|']
    for s in stations[:3]:
        lines.append(f"| {s} | {avg('interpolation',s):.4f} | {avg('four_plus_var',s):.4f} | {avg('anchor_patch_transformer',s):.4f} | {avg('without_anchor_patch_transformer',s):.4f} |")
    w=weights['weights']['2|single']['four_plus_var']
    lines += ['',f"Birincil oksijen ağırlığında yama dönüştürücünün payı %{100*w[-1]:.2f} idi. Bu uzman iki istasyonda yüksek hata üretti. İstasyon seçimi veya ağırlık ayarı için V18 sonuçlarını kullanmak yeni bir bağımsız doğrulama gerektirir.",
        '', '## Olay ve bağlam sınırları','',
        f"Tek kanallı oksijende yüksek olay F1 hibritte {avg('four_plus_var',field='high_event_f1'):.4f}, VAR’da {avg('seasonal_var',field='high_event_f1'):.4f}. Düşük olay F1 sırasıyla {avg('four_plus_var',field='low_event_f1'):.4f} ve {avg('seasonal_var',field='low_event_f1'):.4f}.",
        'F1 yalnızca olay bulunan veya üretilen bloklarda tanımlıdır. Yöntemlerin tanımlı blok kümeleri farklı olabilir.',
        'Bağlam sonuçları ortak destek üzerinde karşılaştırıldı. Ek bağlam, bağlamsız düzeltmeye göre ortalama nMAE’yi düşürmedi. Fiziksel sınır sonrası sıfır ihlal, fiziksel süreçlerin bütünüyle doğrulandığını göstermez.',
        'Fiziksel bayrak sayıları iç içe maskeler ve senaryolar boyunca tekrarları içerir.',
        '', '## Sonraki araştırma','',
        'V20 için uzman güvenilirliğini yalnızca geliştirme istasyonlarında değerlendiren bir ağırlıklandırma ve güçlü VAR tabanlı karşılaştırma önerilir. Yeni yöntem, V18’den ayrı ve önceden dondurulmuş yeni istasyonlarla sınanmalıdır. Bu ekte yeni model eğitilmedi.','']
    paper.write_text(DOC,'\n'.join(lines))
    ev.save(OUT/'diagnostics_v19a_manifest.json',{'source':ev.sha(paper.final.OUT/'scores.json'),
        'auxiliary':ev.sha(paper.final.OUT/'auxiliary.json'),'report':ev.sha(DOC),
        'script':ev.sha(__import__('pathlib').Path(__file__)),'posthoc':True,'models_refit':False})
    print('V19a diagnostics complete')


if __name__=='__main__':run()
