# V22 uzman seçimi ve sensör katkısı

Yeni istasyon sayısı 13. Asgari destek sağlandı.
Birincil başarı sağlanmadı. VAR’a göre bağıl kazanç -1.76%, istasyon kazanımı 6/13.
VAR eksi seçili hibrit nMAE farkı için %95 istasyon bootstrap aralığı [-0.0106, 0.0048].

## Dondurulmuş ağırlıklar

| Bileşen | Seçili | Dört uzmanlı |
|---|---:|---:|
| seasonal_var | 0.7500 | 0.9000 |
| anchor_tcn | 0.2500 | 0.0250 |
| anchor_v | 0.0000 | 0.0250 |
| anchor_bigru | 0.0000 | 0.0250 |
| anchor_patch_transformer | 0.0000 | 0.0250 |

## Tek oksijen kesintisi

| Yöntem | nMAE | Tepe hatası | Dip hatası | Tepe zamanı (saat) | Varyans hatası |
|---|---:|---:|---:|---:|---:|
| selected | 0.1312 | 0.2454 | 0.1546 | 58.3558 | 0.0531 |
| full_four | 0.1277 | 0.2274 | 0.1514 | 51.3077 | 0.0494 |
| seasonal_var | 0.1289 | 0.2178 | 0.1500 | 52.0288 | 0.0465 |
| interpolation | 0.2485 | 0.4717 | 0.3448 | 119.0128 | 0.0793 |
| equal_four | 0.2284 | 0.3364 | 0.2975 | 89.5353 | 0.0664 |
| anchor_tcn | 0.2215 | 0.2966 | 0.2427 | 83.7660 | 0.0631 |
| anchor_v | 0.2669 | 0.2753 | 0.3241 | 71.3141 | 0.0650 |
| anchor_bigru | 0.2486 | 0.4665 | 0.3424 | 117.4776 | 0.0793 |
| anchor_patch_transformer | 0.2407 | 0.3046 | 0.3792 | 82.4776 | 0.0564 |

## Yardımcı sensör görünürlüğü

Pozitif fark, ilgili sensör görünürken hatanın azaldığını gösterir. Oksijen maskesi ve ağırlıklar aynıdır.

| Gizlenen sensör | Seçili fark | %95 aralık | Pozitif istasyon | Holm p | VAR farkı |
|---|---:|---|---:|---:|---:|
| hide_temperature | 0.0387 | [0.0214, 0.0601] | 12/13 | 0.0137 | 0.0485 |
| hide_conductivity | 0.0036 | [-0.0022, 0.0101] | 8/13 | 0.5811 | 0.0082 |
| hide_ph | 0.0405 | [0.0206, 0.0625] | 10/13 | 0.2769 | 0.0523 |
| hide_turbidity | 0.0081 | [0.0029, 0.0144] | 9/13 | 0.5337 | 0.0054 |
| all_hidden | 0.0618 | [0.0464, 0.0799] | 13/13 | tanımsız | 0.0751 |

## Uzman çıkarma

Pozitif fark, uzman çıkarılınca hatanın arttığını gösterir. Sıfır ağırlıklı uzmanlar seçili modelde çıkarılamaz.

| Uzman | Seçili fark | Dört uzmanlı fark |
|---|---:|---:|
| anchor_tcn | -0.0023 | 0.0001 |
| anchor_v | tanımsız | 0.0000 |
| anchor_bigru | tanımsız | -0.0007 |
| anchor_patch_transformer | tanımsız | 0.0003 |

## Sınırlar

V21 istasyonları yalnız geliştirmede kullanıldı. V22 istasyonları kalite ve sınırlı nehir ağı taramasıyla seçildi. Hidrolojik bağımsızlık kesin olarak doğrulanmadı. Her istasyonda iki ayrık 30 günlük blok vardır.
Sensör çıkarma, tahmin için ek bilginin etkisini ölçer. Saha süreçleri için nedensellik kanıtı sağlamaz. Kesinti maskeleri yapaydır. Doğal arızalardaki bilinmeyen hedefler skorlanamaz.
Olay F1 tanımlılığı yöntemlere göre değişebilir. Ayrıntılı süre, zaman ve olay skorları scores.json içindedir. Önyükleme aralıkları betimseldir. Dört tekil sensör için işaret testlerine Holm düzeltmesi uygulandı.
V1 ve önceki sürümlerin kaynakları değiştirilmedi. Seçim, yeni istasyon tahminlerinden önce donduruldu. Bağımsız skor yeniden hesaplama denetimi geçti.
