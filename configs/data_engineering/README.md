# Veri hazırlama ayarları

İlk kaynak kaydı [data_sources.yaml](data_sources.yaml) dosyasındadır. Çok istasyonlu deneyin geçerli seçimleri [istasyon rolleri](station_split_multistation_v1.json) ve [kesinti senaryoları](mask_scenarios_multistation_v1.json) ile belirlenir. [İstasyon ayarları](stations/) seri kimliklerini ve aday tarih aralıklarını verir.

`four_goal_discovery_*` dosyaları sonraki deneylerin istasyon arama ölçütlerini, `four_goal_quality_*` dosyaları ise kalite kurallarını tanımlar. Bir adayın değerlendirmeye girip girmediğini [deney gruplarında](../../results/cohort_summary.csv) ve [veri kayıtlarında](../../data/README.md) inceleyebilirsiniz.
