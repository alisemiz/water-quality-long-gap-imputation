# CEVRE_PRO · Su kalitesi sensörlerinde eksik veri tamamlama

**Bir sensör günlerce ölçüm yapmadığında, diğer kanallar ve boşluğun iki yanındaki gözlemler ne kadar bilgi sağlar?** CEVRE_PRO bu soruyu USGS istasyonlarının 15 dakikalık kayıtlarında inceler. Dört sinir ağının tahminlerini birleştirir ve aynı ölçümleri gizleyerek sonuçları doğrusal interpolasyon ve diğer referans yöntemlerle karşılaştırır.

[Kod rehberi](docs/PROJECT_STRUCTURE.md) · [Veri ve kapsam](data/README.md) · [Deney sonuçları](results/)

## Hızlı başlangıç

**Sonuçları görsel olarak incelemek için** projeyi bilgisayarınıza indirin ve [prototype/demo.html](prototype/demo.html) dosyasını tarayıcıda açın. Çevrimdışı gösterim, 216 örnek ve kanal eşleşmesinde kayıtlı tahminleri gösterir. Python kurulumu gerekmez.

**Sonuçları kontrol etmek için** proje kökünde Python 3.12 veya 3.13 ile şu komutu çalıştırın.

```sh
python -B scripts/verify_project.py
```

Komut, dört model ağırlığını ve prototip dosyalarını SHA-256 ile doğrular. Kaliforniya sonuçlarını 108 gruptan, sonraki iki deneyin ortalama hata farklarını ise eşleşmiş istasyon kayıtlarından hesaplar. İnternet bağlantısı veya ek Python paketi gerekmez.

## Bulgular

Kaliforniya değerlendirmesinde beş istasyonda eğitilen modeller, daha önce eğitimde görülmeyen bir istasyonda 126 yapay kesinti ve 102.072 hedef hücre üzerinde sınandı. Küçük nMAE daha iyi nokta tahmini anlamına gelir.

| Yöntem | Makro nMAE |
| --- | ---: |
| Doğrusal interpolasyon | **0,10306** |
| TCN | 0,10512 |
| Dört modelin ağırlıklı birleşimi | 0,11328 |
| Patch-BiGRU | 0,11922 |
| Patch Transformer | 0,13329 |
| Koşullu difüzyon | 0,15601 |

Hibritin ortalama hatası interpolasyondan %9,91 yüksekti. Uzun bulanıklık kesintilerinde hibrit daha düşük hata verdi. Bu alt grup bulgusu tek istasyonla sınırlı. [Final özeti](results/california/final_summary.md) · [Grup puanları](results/california/stratum_scores.csv)

![Kısa ve orta çözünmüş oksijen kesintileri ile uzun bir bulanıklık kesintisinde ölçümler, interpolasyon ve hibritin yüzde 90 tahmin aralığı](docs/california_reconstructions.png)

*Gri bölgeler yapay kesintiyi, mavi bant hibritin %90 tahmin aralığını gösterir. Alttaki örnekte hibritin ortalama hatası düşse de kesintinin sonundaki ani bulanıklık artışını iki yöntem de kaçırıyor.*

### Uzun kesintiler ve sensör katkısı

Sonraki deneyler, 30 günlük pencerelerin %40, %50 ve %60’ında çözünmüş oksijeni gizledi. Bu deneylerin istasyonları ve yöntemleri Kaliforniya değerlendirmesinden farklıdır.

- [Sensör katkısı](docs/modeling/CEVRE_PRO_V22_UZMAN_SENSOR_DOGRULAMA.md) deneyinde yardımcı kanalların görünürlüğü değiştirildi. Katkı sensöre ve istasyona göre değişti.
- [Bağlam modeli](docs/modeling/CEVRE_PRO_V24_BAGLAM_DOGRULAMA.md) 13 istasyonun 9’unda, [olay modeli](docs/modeling/CEVRE_PRO_V25_EKSTREM_DOGRULAMA.md) 7 istasyonun 4’ünde mevsimsel VAR’dan daha düşük hata verdi. Ortalama nMAE sırasıyla %2,83 ve %2,16 düştü. İki deney de önceden belirlenen başarı ölçütlerinin tümünü karşılamadı.
- [Fiziksel sınırlar](results/physical_projection_denominators.csv) belirli aralık ihlallerini giderdi. Doğal arızalarda gerçek değerler bilinmiyor ve hidrolojik tutarlılığın ayrıca doğrulanması gerekiyor.

## Eğitilmiş modeli deneme

Yeni bir Python ortamında [sabitlenmiş bağımlılıkları](requirements.txt) kurun. Kayıtlı uygulama NumPy 2.1.3 ve PyTorch 2.11.0 sürümlerini denetler. Aşağıdaki örnek, sentetik bir CSV’deki bir saatlik oksijen boşluğunu CPU üzerinde doldurur.

```sh
python -m pip install -r requirements.txt
python -B scripts/verify_project.py --prepare-demo
python -B dist/CEVRE_PRO_DELIVERY/runtime/impute_window_v1.py --bundle dist/CEVRE_PRO_DELIVERY --input prototype/examples/natural_demo.csv --query prototype/examples/query.json --output-dir outputs/demo --device cpu
```

`--prepare-demo` özgün 45 dosyalık çalıştırma klasörünü yerel olarak oluşturur. Kaynakları [src/modeling](src/modeling) altından alır. Örneğin dört zaman adımına ait tahminleri `outputs/demo/predictions.csv` dosyasına, ölçümler ile doldurulan değerleri `filled_view.csv` dosyasına yazar. Tekrar çalıştırırken yeni bir çıktı dizini seçin.

## Testler ve yeniden üretim

```sh
python -B -m unittest discover -s tests -q
python -B -m unittest discover -s tests/modeling -q
```

[Testler](tests/) maskeleme, bilgi sızıntısı, tahmin dönüşümü ve puanlama kurallarını sınar. Bu sürüm, kayıtlı sonuçları inceleme ve örnek tahmin üretme için gerekli dosyaları içerir. Tüm deneylerin yeniden eğitimi için ham arşivler, işlenmiş istasyon tabloları, maske dizileri ve ara koşu kayıtları ayrıca gerekir. [Veri rehberi](data/README.md) hangi girdilerin kullanıldığını açıklar.
