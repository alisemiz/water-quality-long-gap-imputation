# Veri kaynağı ve deney kapsamı

USGS Water Data for the Nation arşivlerinden alınan kayıtlar UTC zamanına göre 15 dakikalık bir ızgaraya yerleştirildi. Hedef olarak seçilen gözlemlerde sayısal değer, `Approved` durumu ve boş niteleyici arandı. Eksik ölçüm, kalite nedeniyle dışlanan ölçüm ve deney için gizlenen gözlem ayrı maskelerde tutuldu.

| USGS kodu | Kanal | Birim |
| --- | --- | --- |
| 00010 | Su sıcaklığı | °C |
| 00095 | Özgül iletkenlik | µS/cm |
| 00300 | Çözünmüş oksijen | mg/L |
| 00400 | pH | pH |
| 63680 | Bulanıklık | FNU |

## İstasyonlar ve yapay kesintiler

[İstasyon kaydı](processed/multistation_v1/manifest.json) istasyon kimliklerini, kanal başına uygun hücre sayılarını ve tablo özetlerini verir. [Maske kaydı](processed/masks_multistation_v1/manifest.json) kısa, orta ve uzun pencere süreleriyle sınır koşullarını içerir.

| Rol | USGS istasyon kimlikleri | Aday maske |
| --- | --- | ---: |
| Eğitim | 01632900, 02035000, 02054750, 05543010, 04027000 | 49.652 |
| Geliştirme | 02292900 | 20.268 |
| Son değerlendirme | 11447650 | 46.608 |

Toplam 116.528 maske üretildi. Kaliforniya finali önceden seçilen 126 maskeyi kapsar. [Hazırlık denetimi](processed/multistation_v1/readiness.json) veri ve maske kapsamını, [eğitim raporu](interim/modeling/reports/four_arch_full_training_v1/report.json) dört ağın eğitim kayıtlarını, [final kararları](../results/california/final_freeze.json) ise değerlendirme öncesinde sabitlenen kaynakları gösterir.

## Sonraki deneylerde kullanılan kararlar

- [Uzman seçimi](interim/modeling/reports/expert_sensor_v22/frozen_weights.json) sensör deneyinde karşılaştırılan ağırlıkları içerir.
- [Bağlama bağlı ağırlıklar](interim/modeling/reports/context_expert_v23/frozen_gate.json) görünür sensör bilgisine göre model katkılarını belirler. Testler bu dosyayı okur.
- [Olay düzeltmesi](interim/modeling/reports/event_context_v25b/frozen_correction.json) yeni olay istasyonları değerlendirilmeden önce seçilen parametreleri içerir.

## Yeniden üretim sınırı

Depodaki [örnek CSV](../prototype/examples/natural_demo.csv) sentetiktir. [Kaliforniya hücreleri](../results/california/scored_cells.npz) ve [örnek dizini](../results/california/metadata_frame.json) kayıtlı değerlendirmenin sayısal çıktılarıdır. [Bağlam](../results/context_validation_v24_scores_rows.csv) ve [olay](../results/event_validation_v25_scores_rows.csv) tablolarında istasyon, pencere, maske oranı, senaryo ve yöntem başına puanlar bulunur.

Tüm çalışmayı baştan yürütmek için özgün USGS yanıtları, istasyon CSV’leri, JSONL maske dizileri, ara tahminler ve her protokolün kullandığı önceki çalışma kayıtları gerekir. Bu büyük girdiler depoya dahil edilmedi. Manifestlerdeki dosya yolları, indirme tarihleri ve SHA-256 değerleri özgün ortamı tarif eder. Güncel bir USGS indirmesi zaman içinde düzeltilen ölçümler nedeniyle aynı baytları üretmeyebilir.
