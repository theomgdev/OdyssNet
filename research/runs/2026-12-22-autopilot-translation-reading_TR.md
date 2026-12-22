# Kendini yerleştiren bellek, öğretmenler arası tablolar ve çıkarım sırasında okuma

[English](2026-12-22-autopilot-translation-reading.md) | **Türkçe**

22 Aralık 2026 · OdyssNet 4.6.0 · `examples/advanced/experiment_distill.py`

## Neden bu koşu

[Bellek kollarından](2026-12-19-memory-arms_TR.md) sonra üç şey eksikti. Bir tabloyu katmanlara yaymak, kartı ölçüp bayt sayılarını elle vermek demekti. Bir tablo yalnızca hasat edildiği öğretmene aitti. Öğrencinin eğitimden sonra karşılaştığı metin, çağrı bitince kayboluyordu. Bu koşu üçünü de 19 Aralık öğretmen geçişi ve öğrencisi üzerinde kuruyor ve ölçüyor: RTX 3060 Ti 8 GB (yaklaşık 3 GB'ını başka uygulamalar tutuyor), 4M wikisent2 tokenı üzerinde Qwen3.5-0.8B, 18M parametreli öğrenci, 8M satırlık tablo.

## 1. Makineyi izleyen bütçeler

`--vram` ve `--ram` bayt (`2G`) ya da pay (`max`, `30%`) alıyor. Kartın bir payı L1'i cihaza bağlıyor: ilk adımlardan sonra ve ardından her 100 adımda tablo, sürecin kendi L1'i dışında ayırdığı tepe belleği ölçüp L1'i kalan yere doğru büyütüyor ya da küçültüyor. Host katmanları `cudaHostRegister` ile kendi boyutlarında sabitleniyor, çünkü torch'un sabitlenmiş bellek ayırıcısı bir bloğu bir sonraki ikinin kuvvetine yuvarlıyor ve serbest bırakılan blokları tutuyor; 0.52 GiB'lık bir L2 önceden 1.43 GiB özel bellek tutuyordu, şimdi 0.94 GiB.

Bellek kollarındaki A koluyla aynı 2.000 adım:

| kol | bayraklar | held-out KL | token/s | tepe VRAM | RAM | yerleşim |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| A (19 Aralık, 4.5.0) | yok | 1.8536 | 12.678 | 3.00 GiB | 4.26 GB | tüm satırlar L1'de |
| E | yok | 1.8536 | 12.483 | 3.01 GiB | 4.28 GB | 2. adımdan sonra 8.388.608 satırın tamamı L1'de |
| F2 | `--vram 30% --ram 0.52G` | 1.8536 | 12.110 | 2.27 GiB | 4.81 GB | 4.079.685 L1 / 2.147.483 L2 / 2.161.440 L3 |
| C3 | `--vault on --rebalance-every 250` | 1.8609 | 11.437 | 3.34 GiB | 5.01 GB | kasada 10.784 durum |

E ve F2 her değerlendirmede A ile bit bit aynı. F2 aramaların %98,5'ini L1'den, %1,45'ini L2'den, %0,03'ünü L3'ten karşıladı; toplam üç yerleşim yaptı. Geri çağırma, bir kasa kolunu bit bit tekrarlanamaz kılıyor; şimdiye kadarki üç kasa koşusu 1.844–1.861 arasında, kasasızı 1.854.

Koşu iki hata buldu. Tamamen L1'den karşılanan bir adım boş bir kayıt bırakıyor ve önceden getirilen bir sonraki partinin yamasını çökertiyordu (F, ilk deneme). Kartı izleyen bir plan, L1 tahminini RAM katmanından da düşüyordu; F boş bir L2 ile 9.112 token/s'de koştu, F2 düzeltmeden sonraki tekrarı.

## 2. Başka bir öğretmenin tablosu

Qwen3.5-2B aynı tokenlar üzerinde koşunun hash'leyicisiyle hasat edildi (29 dk, 4.253.738 satır dolu, 6.85 GiB tepe). Satırları başka bir tabanda duruyor; bu yüzden `StateTranslator.between`, iki tablonun da doldurduğu satırlar üzerinde, küçük olan sayımla ağırlıklandırılmış bir afin dönüşüm uyduruyor ve satırların ayrılmış onda birinde puanlıyor. Her varyantı eğitilmiş öğrenci yeniden eğitilmeden değerlendiriyor.

| öğrencinin okuduğu tablo | held-out KL | NLL | top-1 |
| :--- | ---: | ---: | ---: |
| kendi, eğitilmiş | 1.854 | 3.968 | 0.488 |
| 0.8B hasadı, eğitilmemiş | 1.870 | 3.993 | 0.477 |
| yok (bellek kolu B) | 2.687 | | 0.412 |
| 2B hasadı, çevrilmemiş | 8.504 | 10.346 | 0.031 |
| 2B hasadı, eğitilmiş tabloya çevrilmiş (R² 0.753, cos 0.873) | 2.189 | 4.215 | 0.423 |
| 2B hasadı, 0.8B hasadına çevrilmiş (R² 0.777, cos 0.890) | 2.167 | 4.195 | 0.423 |
| kendi tablosu, çevrilmiş 2B ile birleştirilmiş | 1.886 | 3.966 | 0.478 |

Çevrildiğinde büyük öğretmenin satırları, o öğretmeni hiç görmemiş bir öğrenci tarafından okunarak, tablonun tablosuzluğa göre kazancının %60–62'sini geri getiriyor. Çevrilmeden tablosuzdan üç kat kötüler. Onları öğrencinin kendi tablosuna katmak 0.8B öğretmene KL'de 0.03 kaybettiriyor ve korpus NLL'sini 0.002 değiştiriyor; ölçüt 0.8B öğretmen olduğu için bu koşu, 2B satırlarının 0.8B satırlarında olmayan bir şey katıp katmadığını söyleyemez.

## 3. Çıkarım sırasında okuma

`Distiller.read(tokens)` bir metni soğuk bir durumdan okuyor ve her parçanın adreslediği satırları o parçanın sonraki-token NLL'si üzerinden adımlıyor; ağırlıklar donuk. A ve B metinleri, held-out kuyruğun ayrık iki 4.096 tokenlık parçası.

| A'nın okunma sayısı | A'da NLL | B'de NLL (hiç okunmadı) |
| :--- | ---: | ---: |
| 0 | 4.282 | 4.252 |
| 1 | 3.473 | 4.206 |
| 2 | 3.053 | 4.203 |
| 3 | 2.755 | 4.207 |

İlk okuma, okurken A'da 4.217 puan aldı, soğuk 4.282'nin altında, çünkü sonraki parçalar öncekilerin yazdığı satırları buldu. Okunmayan metin kötüleşmedi. Deneme, 4.096 token üzerinde on geçiş artı 2 GB'lık tablonun kopyalanması, 3.1 GB VRAM tepesinde 46 s sürdü.

CPU denemesinde (hasat satırlarını okumayı öğrenmiş 24 nöronluk bir öğrenci), bir metnin adreslediği satırları silmek NLL'sini 2.06'dan 3.57'ye çıkarıyor; öğretmensiz tek bir okuma onu 2.12'ye geri getiriyor.

## 4. Meşgul kartın açığa çıkardığı bir yarış

2B hasadı kartta çalışırken 4 tam test koşusunun 3'ü cihaz tarafı bir indeks hatasıyla durdu. Önceden getirilen satırlar ve indeksleri, onları kopyalayan yan stream'de ayrılıp hesap stream'inde okunuyordu ve ayırıcıya bunu söyleyen bir şey yoktu; hesap stream'i geride kaldığında bir sonraki önceden getirme, belleği okunurken yeniden kullanıyordu. Tüketicide `record_stream` ile 7 koşunun 7'si geçti. Hata bu sürümden önce de vardı ve yalnızca başka bir süreç kartı yavaşlattığında görünüyor.

## Bu koşunun ölçmedikleri

- Okumanın, öğrencinin okuduğu şey hakkında farklı sorulmuş sorulara cevap vermesini sağlayıp sağlamadığı; metnin kendisinde düşen NLL, metnin hafızasıdır.
- Büyük öğretmenin çevrilmiş satırlarının küçüğünde olmayan bilgi taşıyıp taşımadığı, küçük öğretmen olmayan bir ölçüte karşı.
- Gerçek koşularda iki çekirdeğin kasaları arasında çeviri (yalnızca CPU'da test edildi).
- Soğuk bir disk katmanı ve RAM'den büyük bir tablo.

## Tekrarlamak için

```bash
cd examples/advanced
R=runs/qwen     # 19 Aralık koşu dizini
python experiment_distill.py --mode train --run $R --steps 2000 --eval-every 500 --out runs/arm_E
python experiment_distill.py --mode train --run $R --steps 2000 --eval-every 500 \
    --out runs/arm_F2 --vram 30% --ram 0.52G
python experiment_distill.py --mode read --run $R --out runs/arm_E --text notes.txt
```

2B hasadı, koşunun `cache/tokens.npy`'si üzerinde `HFTeacher('Qwen/Qwen3.5-2B')` ile `run_teacher`, koşu boyutunda boş bir tabloya `hasher_for(config)` ile; varyantlar, öğrencinin bir kopyasının yanındaki boş bir tabloya `KnowledgeTable.merge(..., translator=StateTranslator.between(table_2b, own))`.
