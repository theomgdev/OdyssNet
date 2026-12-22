# Duruma bağlı tablo okuması

[English](2026-12-23-state-gate.md) | **Türkçe**

23 Aralık 2026 · OdyssNet 4.6.0 ve [`gate.patch`](2026-12-23-state-gate/gate.patch)

## Bu koşu neden yapıldı

Bir token, geldiğinde çekirdek ne düşünüyor olursa olsun aynı satırları okur. Her satırı durum ölçekleseydi, bir bağlam kendisine uymayan bir satırı kısabilirdi: bir çakışmayı ya da başka bağlamların yazdığı bir satırı. Bulgu 16, eğitim metninin hasadıyla eğitilen bir öğrencinin, yeni metnin başka bağlamlarca yazılmış bulduğu satırlara güvendiğini gösterdi; bir kapı güvenmemeyi öğrenebilirdi.

## Düzen

`KnowledgeReader(state_dim=N)`, her kafanın satırını `2 * sigmoid(<query(durum), rms(key(satır))> / sqrt(dim))` ile ölçekler; durum, tokenın geldiği durumdur. Sorgu sıfırdan başlar, bu yüzden kapı tam olarak birden başlar ve kapılı bir öğrenci kapısız olarak başlar (testli). Bulgu 16'nın üç tablosu, her biri kapıyla (`--gate on`) aynı tohumda aynı 2.000 adım yeniden eğitildi. Dışarıda tutulan KL, 262.144 tokenlık kuyruğun tamamı üzerinde.

| tablo | kapısız KL | kapılı KL | kapısız top-1 | kapılı top-1 |
| :--- | ---: | ---: | ---: | ---: |
| sıfırdan eğitilen satırlar | 2.618 | 2.616 | 0.417 | 0.411 |
| başka metnin hasadı | 2.699 | 2.623 | 0.401 | 0.404 |
| eğitim metninin hasadı | 3.652 | 3.575 | 0.309 | 0.309 |
| yok | 2.743 | | 0.397 | |

## Gösterdiği

Kapı, hasat edilmiş bir tabloda 0.08 nat değerinde; sıfırdan eğitilen satırlarda ise hiçbir şey kazandırmıyor ve bu satırlar kapılı da kapısız da en iyi tablo olarak kalıyor. Kapıdan okunan başka metin hasadı, sıfırdan eğitilen satırlar kadar iyi, daha iyi değil; yani bu külliyatta öğretmenin durumları, öğrencinin satırlara kendisinin öğrenebileceğinin ötesinde bir şey katmıyor.

Kapı, eğitim metni hasadının yeni metne yaptığını geri almıyor: tablosuz 2.74'e karşı 3.58. Öğrenci eğitilirken okuduğu her satırı öğretmen o konumda yazmıştı, bu yüzden kapı kısması gereken bir satır hiç görmüyor.

Her adımın içinde hesaplanan kapı eğitimi de yavaşlatıyor: kapılı kollar saniyede 8.600-9.600 token, aynı tablolar kapısız 10.300-12.600 token işledi.

## Ne değişiyor

Kütüphanede hiçbir şey: `--mode teach`'in kurduğu tablo kapıdan bir şey kazanmıyor, bu yüzden kapı dışarıda kalıyor. 4.6.0'a karşı yama bu kaydın yanında duruyor.

## Henüz bilinmeyen

Hasat edilen durumların öğrencinin kendisinin öğrenemeyeceği şeyi taşıdığı yerde kapının işe yarayıp yaramadığı: daha büyük bir öğretmen ya da adımların kapsayamadığı bir külliyat.

## Yeniden üretmek

Yama uygulanmış 4.6.0'da, `examples/advanced` içinden, [2026-12-23-table-knowledge_TR.md](2026-12-23-table-knowledge_TR.md)'deki gibi kurulan her `T` tablosu için:

```bash
python -u experiment_distill.py --mode train --run ../../tmp/gpurun/qwen2 --steps 2000 \
    --eval-every 500 --log-every 50 --gate on --table-from <tables>/T --out <arms>/T_gate
```
