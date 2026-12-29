# V24 bağlamlı hibrit doğrulaması

13 yeni istasyon ve 468 eşlenik koşul değerlendirildi. Asgari destek sağlandı.
Birincil başarı sağlanmadı. VAR’a göre kazanç 2.83%, kazanım 9/13 istasyon.
VAR eksi bağlamlı nMAE %95 aralığı [-0.0010, 0.0106].

## Tek oksijen kesintisi

| Yöntem | nMAE | Tepe | Dip | Tepe zamanı (saat) | Varyans hatası |
|---|---:|---:|---:|---:|---:|
| context | 0.1397 | 0.4008 | 0.1904 | 47.3782 | 0.0937 |
| fixed_four | 0.1399 | 0.4070 | 0.1903 | 47.3814 | 0.0955 |
| v22_sparse | 0.1358 | 0.3695 | 0.1876 | 49.2949 | 0.0734 |
| seasonal_var | 0.1438 | 0.4403 | 0.1981 | 47.8942 | 0.1159 |
| interpolation | 0.2112 | 0.3463 | 0.3474 | 123.3269 | 0.0442 |
| equal_four | 0.2095 | 0.2657 | 0.3026 | 79.4679 | 0.0414 |

## Sensör görünürlüğü

Pozitif fark, sensör görünürken daha düşük hata demektir.

| Gizlenen sensör | Fark | %95 aralık | Pozitif istasyon | Holm p |
|---|---:|---|---:|---:|
| hide_temperature | 0.0181 | [-0.0046, 0.0420] | 10/13 | 0.2769 |
| hide_conductivity | 0.0042 | [-0.0030, 0.0125] | 7/13 | 1.0000 |
| hide_ph | 0.0265 | [0.0126, 0.0421] | 11/13 | 0.0898 |
| hide_turbidity | -0.0163 | [-0.0492, 0.0016] | 6/13 | 1.0000 |
| all_hidden | 0.0432 | [-0.0050, 0.0846] | 10/13 | tanımsız |

## Uzman çıkarma

Pozitif fark çıkarılan uzmanın hata azaltımını destekler.

| Uzman | Fark | %95 aralık |
|---|---:|---|
| anchor_tcn | 0.0013 | [0.0003, 0.0027] |
| anchor_v | 0.0008 | [-0.0007, 0.0025] |
| anchor_bigru | 0.0009 | [-0.0001, 0.0021] |
| anchor_patch_transformer | -0.0002 | [-0.0035, 0.0020] |

## Sınırlar

V21 ve V22 geliştirmede kullanıldı. V24 istasyonları model seçiminden önce ayrıldı. HUC8 ve sınırlı nehir ağı taraması hidrolojik bağımsızlığı kesinleştirmez.
Sensör çıkarma farkı modelin ağırlık tepkisini de içerir. Uzman çıkarırken kalan ağırlıklar ölçeklendi ve çıkarılan uzmanın ayrışma özelliği eğitim ortalamasına çekildi. Yeniden eğitim yapılmadı.
Yapay maskeler kullanıldı. Olay F1 değerleri tanımlı bloklara bağlıdır. Ayrıntılar scores.json içindedir. Bootstrap aralıkları betimseldir. Fiziksel kontrol oksijen alt sınırıyla sınırlıdır.

Bağımsız hesap denetimi geçti.
