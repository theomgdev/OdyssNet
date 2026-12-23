# Çevirmenin üstünde bir artık ağ

[English](2026-12-23-residual-translator.md) | **Türkçe**

23 Aralık 2026 · OdyssNet 4.12.0 ve 4.13.0

## Bu koşu neden yapıldı

22 Aralık'ta `StateTranslator.between`'in afin dönüşümüyle 0.8B öğrencisinin tabanına taşınan bir Qwen3.5-2B hasadı, tablonun kazancının %60'ını verdi. Kalanın ne kadarı dönüşümün biçiminden?

## Düzen

[2026-12-22-autopilot-translation-reading_TR.md](2026-12-22-autopilot-translation-reading_TR.md)'nin iki hasadı 19 Aralık tokenlarını tek bir hash'leyiciyle okuyor ve 8M satırın aynı 4.253.738'ini dolduruyor; her satırda 64 değer var. Bir çift, iki öğretmenin de doldurduğu bir satır; `between`'in tarttığı gibi iki sayımından küçüğüyle ağırlıklandırılıyor. Ağ, standartlaştırılmış girdi üzerinde tek bir GELU katmanı. Çıkış katmanı başta sıfır, yani afin dönüşüm olarak başlıyor. Adam (tek döngü, tepe 1e-3) onu afin dönüşümün bıraktığına, 4.096 çiftlik partilerle uyduruyor.

Uyum, dışarıda tutulan çiftlerde R². Okuma, 19 Aralık A kolunun hiç yeniden eğitilmemiş öğrencisinin her tabloyu 262.144 tokenlık kuyruğun tamamında okuması. İki hasat da o kuyruğu okumuştu; bu yüzden 22 Aralık'taki gibi bu, öğretmenler arasında taşınan bir belleği ölçüyor.

## Uyum

Çiftlerin %90'ının ilk n'i üzerinde uydurulup kalan 425.374'te puanlanmış, 3.000 adımda (`fit.py`):

| uydurulan çift | afin | ağ, 256 birim | ağ, 1.024 birim |
| ---: | ---: | ---: | ---: |
| 65.536 | 0.776 | 0.839 | 0.852 |
| 262.144 | 0.781 | 0.844 | 0.861 |
| 1.048.576 | 0.784 | 0.847 | 0.864 |

`between`'in kendi 262.144 çiftlik örneğinde (26.215'i dışarıda tutulmuş) ve örneğin dışındaki 500.000 ortak satırda. Süreler RTX 3060 Ti'de, verildiği yerde dört CPU iş parçacığında (`budget.py`):

| dönüşüm | adım | dışarıda tutulan | örneğin dışı | GPU s | CPU s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| afin | | 0.777 | 0.776 | | |
| ağ, 256 birim | 3.000 | 0.843 | 0.844 | 3.0 | 17.7 |
| ağ, 1.024 birim | 1.000 | 0.850 | 0.850 | 1.2 | 36.1 |
| ağ, 1.024 birim | 2.000 | 0.856 | 0.857 | 2.4 | |
| **ağ, 1.024 birim** | **3.000** | **0.858** | **0.859** | **3.6** | |
| ağ, 2.048 birim | 3.000 | 0.861 | 0.862 | 3.9 | |

## Okuma

| öğrencinin okuduğu tablo | KL | NLL, öğretmenin sözlüğü | bayt başına bit | top-1 |
| :--- | ---: | ---: | ---: | ---: |
| kendi tablosu, eğitilmiş | 1.863 | 4.665 | 1.583 | 0.478 |
| 0.8B hasadı | 1.878 | 4.684 | 1.589 | 0.467 |
| 2B hasadı, `between` ile, ağlı | **2.061** | 4.787 | 1.624 | 0.439 |
| 2B hasadı, yalnız afin dönüşümle | 2.148 | 4.857 | 1.648 | 0.423 |
| 2B hasadı, çevrilmeden | 8.142 | 10.660 | 3.617 | 0.033 |
| boş bir tablo | 6.930 | 9.435 | 3.201 | 0.017 |
| yok: [2026-12-23-core-table-budget_TR.md](2026-12-23-core-table-budget_TR.md)'nin tablosuz öğrencisi | 2.743 | 5.449 | 1.849 | 0.397 |

## Gösterdiği

**İki öğretmenin satırları arasındaki dönüşüm çoğunlukla afin; üstündeki ağ, afin dönüşümün bıraktığının üçte birini kapatıyor.** 132K parametreyle ağ, ölçülen her çift sayısında dışarıda tutulan R²'yi 0.78'den 0.85-0.86'ya çıkarıyor. Öğrenci 2B tablosunu o zaman 2.15 yerine KL 2.06'da okuyor: 0.8B hasadının tablosuza göre verdiğinin %79'u, %69'a karşı. Ağ, çevirdiği satırların %5.5'iyle uyduruldu ve örneğinin dışındaki satırlarda dışarıda tuttuklarındaki kadar puan alıyor; yani kazanç ezberlenmiş hedefler değil.

**Genişlik ve adım hâlâ karşılık veriyor, her seferinde daha az:** 1.024'ten 2.048 birime +0.003, 2.000'den 3.000 adıma +0.002, dört kat çifte +0.003. `between` çağrısının tamamı GPU'da 3.1 ile 3.6 s sürdü.

**Başka bir tabandaki hasat boş bir tablodan kötü** (6.93'e karşı 8.14). Öğrenci satırlarına o kadar yaslanıyor ki ikisi de tablosuz eğitilmiş bir öğrencinin çok gerisinde.

4.13.0'dan itibaren `between` ağı afin dönüşümün yanında hedef tablonun cihazında uyduruyor ve onu yalnız ayrılmış onda birde daha iyi puan aldığında tutuyor.

## Henüz bilinmeyen

Çevrilmiş 2B tablosunu 0.8B hasadından hâlâ ayıran 0.18 KL'nin dönüşümün mü, yoksa 2B'nin bu öğrencinin kullanamadığı bilgisinin mi olduğu. Ve ağın iki çekirdeğin durumları arasında da yardım edip etmediği; orada `vault.absorb` onlar üzerinde uydurulmuş bir çevirmen alıyor.

## Yeniden üretmek

Depo kökünden; 19 Aralık koşusu `tmp/gpurun/qwen2`'de, hasat ettiği tablonun hiç eğitilmeden alınmış bir kopyası `tmp/h08`'de, 22 Aralık kaydının 2B hasadı `tmp/h2b`'de ve 19 Aralık A kolunun öğrencisi (`student.pt`, `distill.json`, `vocab.npz`) `tmp/armA`'dayken:

```bash
python research/runs/2026-12-23-residual-translator/fit.py tmp/h2b tmp/h08
python research/runs/2026-12-23-residual-translator/budget.py tmp/h2b tmp/h08
python research/runs/2026-12-23-residual-translator/translate.py tmp/h2b tmp/h08 tmp/armA tmp/rt
cd examples/advanced
python -u experiment_distill.py --mode eval --run ../../tmp/gpurun/qwen2 --out ../../tmp/rt/net --eval-chunks 0
```

`--out ../../tmp/rt/affine` afin dönüşümün tablosunu okur. Diğer satırlar o tablo dizinini ya da boş bir tabloyu öğrencinin bir kopyasının yanına koyar.
