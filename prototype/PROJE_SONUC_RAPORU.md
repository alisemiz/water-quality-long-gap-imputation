# CEVRE_PRO — Dört derin öğrenme algoritmasıyla su kalitesi boşluk doldurma

## Sonuç

Dört üyeli üretken hibrit uygulanmış, beş TRAIN istasyonunda eğitilmiş ve eğitimde görülmeyen California istasyonunun önceden belirlenen alt kümesinde değerlendirilmiştir. Hibrit q50 NMAE 0,11328, interpolasyon 0,10306: hibritin hatası %9.91 yüksektir. Nokta doğruluğunda interpolasyonu geçme hedefi bu final alt kümesinde sağlanmamıştır.
Nominal %50/%90 hibrit aralıklarının gerçekleşen makro kapsamı %68.20/%95.37. Nominal düzeylere tam kalibrasyon göstermez. Makro fazla kapsama, bazı alt gruplardaki eksik kapsamayı ortadan kaldırmaz; kısa bulanıklıkta nominal %90 aralık kapsamı yaklaşık %77,99’dur.

## Amaç ve ölçülebilir görev

USGS su kalitesi sensörlerinde kısa, orta ve uzun veri kopmalarını üretken modellerle doldurmak; özellikle görülmemiş istasyonda nokta doğruluğunu ve belirsizliği ölçmek. Doğal boşlukların bilinmeyen değerleri ground truth değildir. Benchmark, yalnız sayısal, Approved ve qualifier’ı boş gözlemlerden oluşturulan sentetik blackout maskeleridir.

## Donmuş veri sözleşmesi

UTC 15 dakika grid; sabit kanal sırası: 00010 sıcaklık (°C), 00095 iletkenlik (µS/cm), 00300 çözünmüş oksijen (mg/L), 00400 pH, 63680 bulanıklık (FNU). Ham kaynaklar doldurulmadı, yumuşatılmadı veya clipping uygulanmadı. Doğal eksik, kalite dışı gözlem ve sentetik gizli uygun hedef ayrı sınıflardır.
TRAIN: Smith Creek (01632900), James River (02035000), Roanoke (02054750), Illinois (05543010) ve kısmi kanallı Bad River (04027000). Florida (02292900) validation geliştirmede kullanıldı. California (11447650) final istasyonudur. İstasyonlar roller arasında bölünmez. Maskeler: 49.652 train, 20.268 validation, 46.608 final. Readiness, 0 hata ve 2 açıklanmış uyarı ile tamamlandı.
Kısa: 15 dakika, 1/6/24 saat; orta: 2/3/7 gün; uzun: 14/17 gün. Beş tek kanal, iletkenlik+bulanıklık ve tüm beş kanal deseni var. 30 gün stres görevi V1 dışıdır.

## Dört gerçek derin algoritma ve hibrit

1. Anchored TCN: mask-conditioned dilated residual temporal convolution; görünür iki sınırdan üretilen anchor üzerine residual nokta tahmini.
2. Koşullu residual-v diffusion: TCN denoiser, 50 DDPM adımı, 100 üretim, chunk 8; temiz residual yerine native-v hedefiyle eğitim; fiziksel marjinal quantile çıktıları.
3. Anchored patch-BiGRU: 16 adımlık patch’ler, 64 genişlik, 32 hidden çift yönlü GRU; 49.680 parametre.
4. Anchored patch Transformer: 16 adımlık patch, 64 genişlik, 2 katman/4 head/128 FF; 97.808 parametre.
Model girdisi 25 düzlem: 5 ölçekli görünür değer ve 4×5 maske. Blackout gerçek değeri model koşuluna verilmez. Scaler yalnız TRAIN uygun hücrelerinden pooled robust IQR ile fit edildi. Dört model de absolute_scaled çıktı verir; anchor bir kez eklenir, fiziksel birime ters dönüşüm bir kez uygulanır. Doğrusal interpolasyon retrospektiftir; sağ sınır gerçek zamanlı gelecekte bilinmeyebilir.
Hibrit, deterministik üyelerin sabit quantile fonksiyonları ve diffusion quantile’larının aynı pozitif ağırlıklarla havuzudur. Her üye en az %10 katkı verir. 15 kanal/aile kuralı TRAIN iç fit fold kurallarının aritmetik ortalamasıdır. q50 korunarak signed interval deltalara göre iç içe aralıklar elde edilir. Bu bir probability mixture veya joint trajectory kalibrasyonu değildir.

## Geliştirme, kalibrasyon ve tam bütçeli eğitim

İlk mutlak epsilon diffusion ve eşleştirilmiş kontrol 20.000’er adımla eğitildi. İlk diffusion Florida’da NMAE 0,57799, kontrol 0,20117, interpolasyon 0,08567 verdi; bu diffusion nihai seçilmedi. Train-only ters zincir tanıları ve residual-anchor geliştirmesi izledi.
Dört mimari için TRAIN istasyonları dışarıda bırakılan FIT3/FIT4 geliştirmeleri tamamlandı. 628 iç maskenin 313’ü ağırlık seçimi, 315’i interval fit için ayrıldı; doğrudan etiketler ve tam pencereler roller arasında ayrıdır. Üst akış OOF veri soyundan dolayı tüm meta zinciri bağımsız veya conformal garantili değildir. 630 dış TRAIN maskesi tekrar kullanılmış keşifsel geliştirmedir; bağımsız final test değildir.
Geliştirmede dört core istasyon makro hibrit NMAE 0,19169, interpolasyon 0,18178; bu sonuçlar final California skorlarıyla doğrudan eğitimden önce/sonra farkı değildir. İstasyon ve normalizer kapsamı değişir. Florida yeni temiz test olarak sunulmaz.
Nihai adayın dört ağı beş TRAIN istasyonunda sıfırdan 20.000’er optimizer adımı, toplam 80.000 adımla eğitildi. Batch 2; ortak deterministik aile/istasyon/desen/süre çizelgesi, AdamW lr 0,001/weight-decay 0,0001, float32, terminal-only seçim; early stopping yok. Her 250 adımda optimizer/RNG checkpoint’i kaydedildi. Kayıtlı süre 88,81 dakika; 160.000 örnek maruziyeti. Yerine koyarak örnekleme tüm 49.652 maskenin tek tek işlendiği anlamına gelmez.
Kalibrasyon, 2.000 adımlık FIT3 modellerinden 20.000 adımlık beş-istasyon modellere aktarıldı. Bu aktarım deneysel; kapsam garantisi yok. Test sonuçlarından sonra ağırlık, delta, scaler, checkpoint veya gating değiştirilmedi.

## Dondurulmuş final değerlendirmesi

Gerçek dört terminal checkpoint baytı/state/başlangıç soyu Colab’da doğrulandı. Model/scaler/hibrit/metric/postprocessing/örnek frame’i hash’lerle frozen_for_final_test manifestine girdi. Ancak sonra California açıldı. 63 görevden metadata SHA sırasıyla ikişer farklı mevcut overlap cluster seçildi: 126 maske, 216 örnek/kanal, 108 stratum, 102.072 hücre. Bu 46.608 maskelik tam benchmark değildir. 126 hedefsiz forecast ve 100 physical draw/maske kaydedilip bütün kontroller geçtikten sonra yalnız seçili hedef görünümleri puanlandı.
NMAE: örnek/kanal fiziksel MAE/TRAIN-IQR; sonra görev/kanal stratumunda eşit örnek ortalaması ve 108 stratum eşit makro. WIS, nominal %50/%90 interval skorlarının standart ağırlıklı toplamı/TRAIN-IQR’dır; düşük daha iyidir. WIS ve NMAE doğrudan karşılaştırılmaz. CI hesaplanmadı; tek final istasyonu ve iki maske/görev, yeni istasyon popülasyonuna geniş güven aralığı sağlamaz.

| Yöntem | q50 NMAE | WIS | %50 kapsam | %90 kapsam | %90 genişlik/IQR |
|---|---:|---:|---:|---:|---:|
| İnterpolasyon | 0,10306 | — | — | — | — |
| TCN | 0,10512 | — | — | — | — |
| Koşullu diffusion | 0,15601 | 0,11947 | %29.66 | %66.53 | 0,34286 |
| BiGRU | 0,11922 | — | — | — | — |
| Transformer | 0,13329 | — | — | — | — |
| Dört üyeli hibrit | 0,11328 | 0,09431 | %68.20 | %95.37 | 0,89692 |

Tek derin üyeler içinde TCN en düşük nokta hatasını verdi. Hibrit WIS, yalnız diffusion’a göre %21.06 düşük; %90 genişliği ise %161.60 yüksek. Kapsama ve genişlik maliyeti birlikte değerlendirilir. Tüm 216 örnek/kanalda interpolasyonun iki sınırı mevcut; ortak destek karşılaştırması aynı sayıları verir.

## Kanal ve boşluk ailesi

| Aile / kanal | İnterpolasyon NMAE | Hibrit NMAE | Hibrit MAE (kanal birimi) | Hibrit signed bias | Hibrit %90 kapsam |
|---|---:|---:|---:|---:|---:|
| Kısa / Su sıcaklığı (°C) | 0,00365 | 0,00673 | 0,10700 | -0,07563 | %100.00 |
| Kısa / Özgül iletkenlik (µS/cm) | 0,00454 | 0,01202 | 4,73761 | -3,77360 | %97.61 |
| Kısa / Çözünmüş oksijen (mg/L) | 0,00826 | 0,01904 | 0,07427 | 0,06394 | %97.53 |
| Kısa / pH (pH) | 0,01474 | 0,02352 | 0,01411 | -0,00359 | %92.77 |
| Kısa / Bulanıklık (FNU) | 0,15800 | 0,17317 | 1,83556 | -1,35791 | %77.99 |
| Orta / Su sıcaklığı (°C) | 0,01523 | 0,02037 | 0,32395 | -0,23797 | %100.00 |
| Orta / Özgül iletkenlik (µS/cm) | 0,01465 | 0,01977 | 7,79038 | -3,33634 | %98.38 |
| Orta / Çözünmüş oksijen (mg/L) | 0,02964 | 0,05164 | 0,20139 | 0,16641 | %100.00 |
| Orta / pH (pH) | 0,12752 | 0,13135 | 0,07881 | -0,01530 | %95.48 |
| Orta / Bulanıklık (FNU) | 0,30967 | 0,36276 | 3,84526 | -3,39972 | %96.23 |
| Uzun / Su sıcaklığı (°C) | 0,02734 | 0,02981 | 0,47391 | -0,27063 | %100.00 |
| Uzun / Özgül iletkenlik (µS/cm) | 0,03101 | 0,03250 | 12,80485 | -11,52663 | %99.84 |
| Uzun / Çözünmüş oksijen (mg/L) | 0,04087 | 0,06669 | 0,26011 | 0,16057 | %100.00 |
| Uzun / pH (pH) | 0,09763 | 0,10119 | 0,06071 | -0,01324 | %99.92 |
| Uzun / Bulanıklık (FNU) | 0,69407 | 0,66140 | 7,01085 | 3,15971 | %91.22 |

Uzun bulanıklıkta hibrit NMAE 0,66140, interpolasyon 0,69407; yaklaşık %4,71 düşük. Diğer 14 kanal/aile grubunda hibrit nokta hatası daha yüksek. Bu gözlem test sonrası kural seçmek veya kazanan alt grubu tek başına genel başarı gibi sunmak için kullanılmadı.

## Bağımsız denetim

Kullanıcının results(11).zip arşivi 17 dosya/16 çıktı hash’i ile doğrulandı. Fiziksel scored_cells.npz üzerinden 102.072 hedef hücresi için altı yöntemin 1.296 case, 648 stratum ve bütün sayısal özetleri bağımsız formüllerle yeniden hesaplandı. 126 forecast’in tahmin ve availability NPY bayt hash’leri yeniden üretildi: 252 eşleşme. Hibrit tüm hücrelerde donmuş kurallarla birebir eşleşti; maksimum fark 0. Toplam 14 freeze artifact ve 4 checkpoint referansı eğitimle bağlı.
Ham 100-draw dosyaları ve checkpoint tensor baytları küçük sonuç ZIP’inde yok; bunların yerelde yeniden okunduğu söylenmez. Colab bu baytları final erişiminden önce doğruladı. Yerel denetim yeni final loader, inference, optimizer veya test sonrası fit çalıştırmadı.

## Kullanım ve teslim sınırları

demo.html tüm 216 örnek/kanalın kayıtlı sonuçlarını inceler; yeni veri impute etmez. Grafik yalnız gösterimde örneklenir; metrikler bütün hücrelerden hesaplanır. Dosya çevrimdışı açılır; modeller arasında görünüm değiştirmek donmuş birincil kararı değiştirmez.
runtime/impute_window_v1.py dört donmuş ağı kullanarak 32 sütunlu işlenmiş CSV’de açıkça seçilmiş doğal boşluğu doldurur. Bu uygulama adaptörü benchmarktan sonra eklendi; eski California rakamları doğal boşluk uygulamasının doğruluk/kalibrasyon kanıtı değildir. Girdi CSV’si değişmez, model tahminleri yeni predictions.csv ve filled_view.csv dosyalarına yazılır. İmpute hücresi kaynak gözlem/Approved ground truth statüsüne geçirilmez. Query doğal eksik olmalı; kalite dışı veya mevcut gözlemleri doldurmak reddedilir. V1 aile/süre/desen/context sınırları korunur; final-test CSV’si uygulama aracıyla yeniden kullanılmaz.
Dört gerçek ağırlık dosyası Drive’dadır. Son dışa aktarma komutu hash’leri doğrular ve yalnız TRAIN görünür örneklerde hedef erişimi kapalı sayısal eşdeğerlik kontrolünden sonra taşınabilir model arşivini oluşturur. Henüz bu dosyalar teslim klasöründe yoksa yerel önizlemeyi tam ağırlıklı model paketi diye sunma.

## Değerlendirme

Veri mühendisliği, dört algoritmalı hibrit geliştirme, büyük bütçeli eğitim ve önceden ilan edilen sınırlı final değerlendirmesi tamamlandı. Nokta doğruluğunda interpolasyonu aşma ve tüm kanallarda nominal belirsizlik güvenilirliği hedefi gösterilemedi. Sonuçlar güçlü baseline’ın gerekliliğini ve kalibrasyon transferi sorununu ortaya koymaktadır. Tam 46.608 maskelik benchmark, birden çok yeni final istasyon, bağımsız kalibrasyon ve gerçek doğal boşlukların dış doğrulaması ileriki çalışmadır; dört günlük prototip tesliminin gerçekleşmiş kanıtı gibi sunulmaz.

## Yetkili kayıtlar

Veri sözleşmesi:docs/DATA_ENGINEERING_HANDOFF.md ve donmuş split/mask manifestleri. Geliştirme:four_arch_development_v1. Tam eğitim:four_arch_full_training_v1. Final:four_arch_final_evaluation_v1. Teslimde reports/ klasöründeki manifest,score,freeze ve ham hücre arşivleri bu raporun hesaplanabilir dayanaklarıdır.

Final rapor SHA-256:12ba2656445643921291009ec486deee538178e8ecc1d386f3523544a1a3f982. Final-freeze:9defbcbd25059f773826c3611f700284071ae71e11e41dc68ee71c3e49f8759d. Nihai benchmark kod/protokol/checkpoint/ağırlık/delta kararları değiştirilemez.
