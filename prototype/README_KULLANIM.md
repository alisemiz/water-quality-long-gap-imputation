# CEVRE_PRO — Teslim ve kullanım

1. `demo.html` dosyasına çift tıkla: tüm216örnek/kanalın kayıtlı final sonuçlarını incele. Yeni model çıkarımı yapmaz. İnternet gerekmez.
2. `PROJE_SONUC_RAPORU.html` veya `.md` raporunu aç. HTML raporu tarayıcıdan yazdırıp PDF olarak kaydedebilirsin.
3. `reports/` altındaki CSV/JSON/NPZ dosyaları denetlenen gerçek126maskelik final sonucudur.46.608tambenchmark değildir.

## Yeni doğal boşluk doldurma

Tam model paketi `models/` altında dört `.pt` dosyası ve `bundle_manifest.json` içerir. Bunlar yoksa klasör yalnız yerel teslim önizlemesidir; Drive dışa aktarımı henüz tamamlanmamıştır. Son export gerçek ağırlıkları ve hedef erişimi kapalı TRAIN-parite kontrolünü ekler.

Python3.13.x/NumPy2.1.3/Torch2.11.0 ortamını kullan; mevcut Colab Torch/CUDA paketlerini değiştirme. Kod bağımlılıkları runtime/ içinde, scaler/kurallar config/ içindedir. Beş orijinal veri istasyonunu yeniden indirmen gerekmez.

```text
python runtime/impute_window_v1.py --bundle . --input examples/natural_demo.csv --query examples/query.json --output-dir demo_prediction --device auto
```

`natural_demo.csv` yapay sinyal üzerinde bir saatlik DO boşluğu olan kullanım örneğidir; gerçek USGS veya başarı ölçümü değildir. Kendi32sütunlu işlenmiş CSV dosyanı ve query.json dosyanı aynı biçimde verebilirsin. Query alanları: station_id,window_family,window_start_utc,mask_start_utc,masked_steps_per_channel,parameter_codes. UTC15dk; pencere ve boşluk süreleri aşağıdaki V1 sınırlarında olmalıdır. CSV’deki Approved/boşqualifier/target_mask sözleşmesi korunur. Query yalnız observed=0 doğal eksikleri kapsayabilir; kalite dışı gözlem veya bilinen hedef sorgusu reddedilir.

Kısa pencere3gün, boşluk15dk/1/6/24saat; orta pencere14gün, boşluk2/3/7gün; uzun pencere30gün, boşluk14/17gün. Beş tek kanal, iletkenlik+bulanıklık veya tümbeşkanal deseni desteklenir. Mincontextiki yanda kısa6saat/orta1gün/uzun6gün. Tüm girdinin penceresi eksiksiz15dk grid içermeli; doğal ve kalite dışı değerler ayrı kalır.

Yeni ve boş output-dir seç. Çıktı predictions.csv fiziksel q05/q25/q50/q75/q95 ve dört bileşeni, filled_view.csv kaynak ile model değerlerini ayrı sütunlarda, diffusion_draws.npy100fizikselüretimi, run_manifest.json kaynak/modelhash ve provenance içerir. Orijinal CSV değişmez; impute değer target_mask=1 veya Approved ground truth yapılmaz. Hiçbir eğitim,scalerfit,hibritrefit veya GTskoru çalışmaz. Araç donmuş California final CSV’sini yeniden kullanmaz.

Gerçek doğal boşlukta doğruluk bilinmez. Belirsizlik garantisi yok. Bu kullanım adaptörü final benchmarktan sonra eklendi; benchmark sonuçları doğal boşluk adaptörünün saha başarısı değildir. Birincil hibrit ve ağırlıkları sonuçtan sonra değiştirilmedi. Nihai benchmarkta interpolasyon daha düşük nokta hatası verdi; hibrit NMAE0,11328/interpolasyon0,10306. Nominal%50/%90 hibrit kapsamı%68,20/%95,37; tüm alt gruplarda güvenilir kalibrasyon iddiası yok.
