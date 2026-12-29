# Projeyi inceleme rehberi

Hızlı bir inceleme için [sonuçları açın](../results/california/final_summary.md), [dört modelin nasıl birleştirildiğine bakın](../src/modeling/four_arch_fusion_math_v1.py) ve [değerlendirme kodundaki](../src/modeling/evaluate_four_arch_final_v1.py) `predict_case` fonksiyonunu izleyin. Bu fonksiyon aynı örnekte referans yöntem, dört ağ ve hibrit için tahmin üretir.

## Kodun izlediği yol

| Aşama | Kaynak dosyaları | İnceleme sorusu |
| --- | --- | --- |
| Ölçümler | [Tablo](../src/data_engineering/build_processed_dataset.py) · [İstasyon ayrımı](../src/data_engineering/build_station_split_datasets.py) · [Kesintiler](../src/data_engineering/generate_multistation_masks.py) | Hangi ölçümler gizlenebilir, hangi istasyonlar model geliştirmeye katılır? |
| Model girdisi | [Veri yükleyici](../src/modeling/multistation_dataset.py) · [Ölçekleme](../src/modeling/multistation_scaling.py) · [Tensör ve kayıp](../src/modeling/multistation_torch_data.py) | Maskelenen değerler model girdisinden nasıl ayrılır? |
| Dört mimari | [TCN ve difüzyon](../src/modeling/interpolation_anchored_models_v1.py) · [BiGRU ve Transformer](../src/modeling/four_arch_experts_v1.py) | Görünür değerlerden elde edilen başlangıç tahmini nasıl düzeltilir? |
| Eğitim | [Tam eğitim](../src/modeling/train_four_arch_full_v1.py) · [Tahmin üretimi](../src/modeling/generate_four_arch_predictions_v1.py) | Dört model hangi örneklerle eğitilir ve nasıl tahmin verir? |
| Karşılaştırma | [İnterpolasyon](../src/modeling/run_linear_interpolation_baseline.py) · [Ağırlıklar](../src/modeling/four_arch_fusion_math_v1.py) · [Final](../src/modeling/evaluate_four_arch_final_v1.py) · [Puanlar](../src/modeling/four_arch_final_scoring_v1.py) | Yöntemler aynı hücreler üzerinde nasıl karşılaştırılır? |
| Fizik ve güvenilirlik | [Fiziksel sınırlar](../src/modeling/physical_event_hybrid_v5.py) · [Güvenilirlik](../src/modeling/reliability_hybrid_v20a.py) | Görünür bağlam ve fiziksel kısıtlar tahmini nasıl etkiler? |
| Bağlam | [Bağlam uzmanı](../src/modeling/context_expert_v23.py) · [Doğrulama](../src/modeling/context_validation_v24.py) | Yardımcı kanalların katkısı yeni istasyonlara taşınır mı? |
| Olaylar | [İlk yaklaşım](../src/modeling/event_context_v25.py) · [Seçilen düzeltme](../src/modeling/event_context_v25b.py) · [Doğrulama](../src/modeling/event_validation_v25.py) | Tepe, dip, süre, zamanlama ve varyans ne kadar korunur? |

## Dosya düzeni

- [src/data_engineering](../src/data_engineering/) ve [src/modeling](../src/modeling/) uygulamaları, [configs](../configs/) ilgili deney ayarlarını içerir. Dosya adlarındaki sürümler deneyler arasındaki farkları izlemek içindir.
- [data](../data/) istasyon ve maske kayıtlarıyla seçilmiş model kararlarını içerir. [results](../results/) karşılaştırma tablolarını ve Kaliforniya final kayıtlarını içerir.
- [prototype](../prototype/) dört model ağırlığını, giriş örneklerini, çevrimdışı sonuç gezginini ve özgün teslim manifestini içerir. [Doğrulama betiği](../scripts/verify_project.py) ortak Python modüllerini kaynak klasöründen, final protokolünü ayarlar klasöründen ve raporları sonuç klasöründen okur.
- [tests](../tests/) yerel birim testlerini içerir. [Ana sayfada](../README.md) test ve örnek tahmin komutları yer alır.
- [Modelleme raporları](modeling/) sensör katkısı, çevresel bağlam ve ekstrem olay deneylerinin bulgularını ve sınırlamalarını açıklar.
