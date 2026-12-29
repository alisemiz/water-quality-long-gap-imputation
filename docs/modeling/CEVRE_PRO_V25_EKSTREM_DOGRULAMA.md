# V25 ekstrem olay doğrulaması

7 yeni istasyon, 84 eşlenik koşul değerlendirildi.
VAR’a göre nMAE kazancı 2.16%, istasyon kazanımı 4/7.
VAR eksi olay hibriti farkının %95 aralığı [-0.0041, 0.0080].
Nokta başarı ölçütü sağlanmadı. İki olay F1 ölçütü sağlanmadı. Birleşik başarı sağlanmadı.

## Tek oksijen kesintisi

| Yöntem | nMAE | Tepe | Dip | Tepe zamanı (saat) | Dip zamanı (saat) | Varyans hatası |
|---|---:|---:|---:|---:|---:|---:|
| event | 0.0718 | 0.0840 | 0.1075 | 74.1131 | 26.5536 | 0.0072 |
| v23 | 0.0681 | 0.0826 | 0.0855 | 74.0714 | 32.8452 | 0.0052 |
| fixed_four | 0.0690 | 0.0825 | 0.0873 | 76.3214 | 33.0595 | 0.0052 |
| v22_sparse | 0.0707 | 0.0774 | 0.0798 | 71.1667 | 28.8571 | 0.0046 |
| seasonal_var | 0.0734 | 0.0833 | 0.0976 | 72.8750 | 37.6429 | 0.0057 |
| interpolation | 0.1054 | 0.1760 | 0.1644 | 129.3452 | 92.1607 | 0.0104 |

## Ortak tanımlı olay F1

| Referans | Olay | Ortak blok | İstasyon | Hibrit | Referans F1 | Fark %95 aralığı |
|---|---|---:|---:|---:|---:|---|
| seasonal_var | high_event_f1 | 39/42 | 7 | 0.4206 | 0.3928 | [0.0087, 0.0481] |
| seasonal_var | low_event_f1 | 27/42 | 7 | 0.1814 | 0.2210 | [-0.0927, -0.0045] |
| v23 | high_event_f1 | 39/42 | 7 | 0.4206 | 0.4088 | [-0.0418, 0.0545] |
| v23 | low_event_f1 | 26/42 | 7 | 0.1908 | 0.1990 | [-0.0702, 0.0818] |
| v22_sparse | high_event_f1 | 36/42 | 7 | 0.4534 | 0.4637 | [-0.0793, 0.0561] |
| v22_sparse | low_event_f1 | 24/42 | 7 | 0.2074 | 0.2357 | [-0.0725, 0.0156] |

## Uzman çıkarma

Pozitif fark uzman çıkarıldığında nMAE’nin arttığını gösterir.

| Uzman | Fark | %95 aralık |
|---|---:|---|
| anchor_tcn | 0.0007 | [-0.0007, 0.0023] |
| anchor_v | 0.0029 | [0.0013, 0.0043] |
| anchor_bigru | 0.0017 | [0.0005, 0.0030] |
| anchor_patch_transformer | 0.0005 | [-0.0008, 0.0022] |

## Yöntem ve sınırlar

V25a öğrenilen olay başlığı geliştirme korumasını geçemedi. V25b sınırlı bir olay ağırlığı ve yayılım düzeltmesini V24 üzerinde seçti. V25 istasyonları seçimde kullanılmadı.
F1, görünür oksijenin yüzde 10 ve 90 eşikleriyle tanımlanan aralıklar için hesaplandı. Her iki yöntemde F1 tanımlı bloklar eşlendi. İstasyon bootstrap aralıkları betimseldir.
Kesintiler yapaydır. Hidrolojik bağımsızlık kesin olarak doğrulanmadı. Fizik kontrolü oksijen alt sınırıyla sınırlıdır. Dış çevresel bağlam doğrulanmadı.
V25 tekil sensörleri ayrı ayrı sınamadı. Ortak sensör görünürlüğü ve uzman çıkarma sonuçları scores.json içindedir. Uzman çıkarma yeniden eğitim içermiyor.
Bağımsız nokta hesap denetimi geçti.
