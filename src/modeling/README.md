# Modelleme kodu

## Dört ağlı hibrit

[Veri yükleyici](multistation_dataset.py) görünür girdilerle gizli hedefleri ayırır. [Ölçekleme](multistation_scaling.py) eğitim istasyonlarından elde edilen parametreleri okur. [Tensör hazırlama](multistation_torch_data.py) değerleri ve maskeleri ayrı düzlemlere yerleştirir.

1. [TCN ve difüzyon](interpolation_anchored_models_v1.py) ile [BiGRU ve Transformer](four_arch_experts_v1.py) görünür sınırların verdiği interpolasyon tahminini temel alır.
2. [Geliştirme](run_four_arch_development_v1.py) sırasında [birleştirme kuralları](four_arch_fusion_math_v1.py) ağırlık seçimi ve aralık düzeltmesi için ayrı örnekler kullanır.
3. [Eğitim](train_four_arch_full_v1.py) ve [tahmin](generate_four_arch_predictions_v1.py) aşamalarını [final değerlendirmesi](evaluate_four_arch_final_v1.py) ile [puanlama](four_arch_final_scoring_v1.py) izler.
4. [Doğal boşluk uygulaması](impute_window_v1.py) sonradan eklenen tahmin aracıdır. Çalıştırma örneği [proje ana sayfasında](../../README.md) yer alır.

## Sonraki araştırmalar

[Mevsimsel VAR](seasonal_var_baseline_v15.py) uzun kopmalar için kullanılan referanslardan biridir. [Sensör deneyi](expert_sensor_v22.py), [bağlam ağırlıkları](context_expert_v23.py) ve [sınırlı olay düzeltmesi](event_context_v25b.py) farklı deneylerin kararlarını uygular. [Bağlam](context_validation_v24.py) ve [olay](event_validation_v25.py) değerlendirmeleri ayrı istasyon grupları kullanır.

`build_*_bundle_*` betikleri, dondurulmuş eğitim veya değerlendirme protokollerinin dosya listelerinde yer alır. Bunların ürettiği geçmiş çalıştırma paketleri ve ara koşu dizinleri yerel araştırma arşivindedir.
