# Dört mimarili hibrit — sınırlı California final değerlendirmesi

Kararlar ve dört terminal checkpoint hedef erişiminden önce donduruldu. Eğitimde görülmeyen tek California istasyonunda önceden belirlenen 126 sentetik maske / 108 kanal stratum değerlendirildi. Bu 46.608 maskelik tam benchmark değildir.

| Yöntem | q50 NMAE | WIS | %50 kapsam | %90 kapsam | %90 genişlik/IQR |
|---|---:|---:|---:|---:|---:|
| interpolation | 0.10306 | — | — | — | — |
| anchor_tcn | 0.10512 | — | — | — | — |
| anchor_v | 0.15601 | 0.11947 | 29.66% | 66.53% | 0.34286 |
| anchor_bigru | 0.11922 | — | — | — | — |
| anchor_patch_transformer | 0.13329 | — | — | — | — |
| four_weighted_adjusted | 0.11328 | 0.09431 | 68.20% | 95.37% | 0.89692 |

Düşük NMAE ve WIS daha iyidir; bu iki farklı metrik doğrudan karşılaştırılmaz. İnterpolasyon yalnız iki görünür sınır bulunan örnek/kanallarda puanlanır; eşleştirilmiş karşılaştırma common-support özetindedir.

Belirsizlik kalibrasyonu 2.000 adımlık FIT3 modellerinden 20.000 adımlık beş-TRAIN-istasyon modellerine aktarılmıştır. Ölçülen kapsam bir alt grupta veya yeni istasyon popülasyonunda güvenilirlik garantisi değildir. Florida daha önce geliştirmede kullanılmıştır. California tek istasyondur; iki maske/stratum üzerinden CI veya geniş popülasyon iddiası yoktur.

Tahminler fiziksel birimdedir. Doğal eksikler ground truth yapılmadı; yalnız Approved/qualifier-boş uygun gözlemlerin sentetik blackout hedefleri kullanıldı. Dört ana üyenin tamamı en az %10 ağırlıkla katkı verir. Q-fonksiyon havuzu olasılık karışımı veya kalibre joint trajectory değildir. Test sonucuna göre model/ağırlık/delta seçilmedi veya yeniden eğitilmedi.

Dosyalar: summary.json, example_channel_scores.csv, stratum_scores.csv, scored_cells.npz, final_freeze.json ve forecasts_completion.json. scored_cells.npz gerçek final hedeflerini ve altı yöntemin fiziksel quantile tahminlerini içerir; sonraki bağımsız hesaplama için saklanır.
