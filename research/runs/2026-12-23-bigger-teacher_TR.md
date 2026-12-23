# 4M tokenda daha büyük bir öğretmen

[English](2026-12-23-bigger-teacher.md) | **Türkçe**

23 Aralık 2026 · öğrenciler OdyssNet 4.5.0 ile 4.11.0 arasında eğitildi, 4.12.0'da değerlendirildi

## Bu koşu neden yapıldı

19 Aralık öğrencisi Qwen3.5-0.8B'den öğrendi. 2.5 kat büyük bir öğretmen daha iyi bir öğrenci verir mi? KL bunu söyleyemez, çünkü her öğrenci kendi öğretmenine göre ölçülüyor; bu yüzden burada her model dışarıda tutulan metnin kendisi üzerinde ölçülüyor.

## Düzen

Qwen3.5-2B'nin 19 Aralık tokenları üzerindeki geçişi, [2026-12-22-autopilot-translation-reading_TR.md](2026-12-22-autopilot-translation-reading_TR.md)'dekidir (pencere 1.024, örtüşme 256, ilk 32). İki öğretmen aynı tokenizer'ı paylaşıyor. Öğrencileri 19 Aralık'ın 16.384 kimlikli sözlüğünü, 1.024 nöronluk çekirdeğini ve batch 32 × 64 ile 2.000 adımını paylaşıyor; [2026-12-23-core-table-budget_TR.md](2026-12-23-core-table-budget_TR.md)'deki gibi tablosuz ve sıfırdan eğitilen 8M satırla.

Ölçüt, dışarıda tutulan 262.144 tokenın öğretmenin bütün sözlüğü üzerindeki NLL'si (`nll_full`, 4.12.0): öğrencinin sözlüğünün düşürdüğü bir token, bilinmeyen kimliğin olasılığı çarpı eğitim bölümünde düşürülen tokenlar arasındaki add-one payı kadar tutuyor. ln 2'ye ve kuyruğun token başına 4.25 baytına bölününce bit/bayt oluyor. Öğretmenler kuyruğu 1.024 tokenlık pencerelerle 768 adımla okuyor, yani ilk pencereden sonraki her token önünde en az 256 token görüyor (`teacher_nll.py`). Öğrenciler onu `evaluate()`'in okuduğu gibi, soğuk durumdan başlayan sekiz akışta okuyor.

| model | tablo | kendi öğretmenine KL | NLL, öğrencinin sözlüğü | NLL, öğretmenin sözlüğü | bit/bayt |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | | | | 2.751 | 0.933 |
| Qwen3.5-2B | | | | 2.508 | 0.851 |
| 0.8B'nin öğrencisi | yok | 2.743 | 4.845 | 5.449 | 1.849 |
| 2B'nin öğrencisi | yok | 2.897 | 4.833 | 5.437 | 1.845 |
| 0.8B'nin öğrencisi | 8M satır | 2.618 | 4.720 | 5.325 | **1.806** |
| 2B'nin öğrencisi | 8M satır | 2.796 | 4.736 | 5.340 | 1.812 |

## Gösterdiği

**Büyük öğretmen metni daha iyi okuyor, bu öğrenciye daha iyi öğretmiyor.** 0.8B'nin 0.08 bit/bayt önünde; öğrencileri tablosuz 0.004, tabloyla 0.006 farklı, ters yönlerde, her biri tek tohum. Öğrencileri öğretmenlerine KL'de 0.15 ve 0.18 daha uzak: 2B'nin tahminlerini eşlemek daha zor ve eşlemenin değeri daha fazla değil.

**Açık öğrencinin.** En iyi öğrenci metni 1.81 bit/baytla okuyor, iki öğretmenin de yaklaşık iki katı. 5.32 natının 0.60'ı, sözlüğünün düşürdüğü tokenlar (kuyruğun %5.4'ü); bunda hiçbir öğretmen yardım edemez.

## Henüz bilinmeyen

Öğrenci büyüyünce ya da daha çok okuyunca daha büyük bir öğretmenin karşılığını verip vermediği, ve 16.384 kimlikten büyük bir sözlüğün ne kazandırdığı.

## Yeniden üretmek

Depo kökünden, 19 Aralık koşusu `tmp/gpurun/qwen2`'de ve 2B geçişi `tmp/translate/cache_2b`'deyken. 4.12.0'dan önce öğretilmiş bir koşunun `config.json`'unda `bytes_per_token` yok ve bit/bayt raporlamıyor; 19 Aralık kuyruğununki 4.2525.

```bash
python research/runs/2026-12-23-core-table-budget/arm.py tmp/t2/T2z teacher=Qwen/Qwen3.5-2B
ln -s ../../translate/cache_2b tmp/t2/T2z/cache
cd examples/advanced
python -u experiment_distill.py --mode train --run ../../tmp/t2/T2z --steps 2000 --eval-every 500
python -u experiment_distill.py --mode eval --run ../../tmp/t2/T2z --eval-chunks 0
cd ../..
python research/runs/2026-12-23-bigger-teacher/teacher_nll.py Qwen/Qwen3.5-2B tmp/gpurun/qwen2/tokens.npy
```

Tablosuz kol, `arm.py`'ye `table=off`, iki koşuya da `--table off` ekliyor.
