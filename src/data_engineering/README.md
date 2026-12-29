# Veri mühendisliği kodu

| Adım | Giriş noktaları |
| --- | --- |
| USGS istasyonları ve zaman serileri | [Envanter](station_inventory.py) · [Arşiv indirme](download_archive_batch.py) · [Bütünlük denetimi](audit_archives.py) |
| Veri kalitesi | [Kalite işaretleri](combined_quality_eda.py) · [Doğal boşluklar](natural_gap_eda.py) · [Birlikte kaybolan kanallar](joint_gap_eda.py) |
| 15 dakikalık tablo | [Tablo hazırlama](build_processed_dataset.py) · [Kontrol](validate_processed_dataset.py) |
| İstasyon rolleri | [Ayırma](build_station_split_datasets.py) · [Çakışma ve kimlik denetimi](validate_station_split.py) |
| Yapay kesintiler | [Maskeleri oluşturma](generate_multistation_masks.py) · [Maskeleri denetleme](validate_multistation_masks.py) · [Hazırlık denetimi](validate_multistation_readiness.py) |
| Ek istasyonlar | [Bağlam grubu](verify_four_goal_cohort_v24.py) · [Olay grubu](verify_four_goal_cohort_v25.py) |

[Veri rehberi](../../data/README.md) istasyon rollerini, kanalları ve dağıtıma dahil edilen dosyaları açıklar. Arşiv indirme betiği USGS anahtarını `USGS_API_KEY` ortam değişkeninden okur. Kayıtlı bulguların kontrolü için anahtar gerekmez.
