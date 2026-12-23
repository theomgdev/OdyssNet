# 4M tokenda çekirdeğe karşı tablo

[English](2026-12-23-core-table-budget.md) | **Türkçe**

23 Aralık 2026 · OdyssNet 4.10.0 ve 4.11.0; eğitim yolları aynı

## Bu koşu neden yapıldı

Damıtılmış bir öğrenci belleğini çekirdeğine harcayabilir, orada her bayt her adımda eğitilen bir parametredir; ya da tablosuna, orada bir satır ancak bir token onu adreslediğinde eğitilir. 19 Aralık koşusunda hangisi daha fazlasını almalı?

## Düzen

19 Aralık öğretmen geçişi ve öğrencisi; her kolda batch 32 × 64 ile 2.000 adım (4.096.000 token), her seferinde 19 Aralık `config.json`'undan tek bir değişken değiştirilerek (`arm.py`). Tablolar, `--mode teach`'in kurduğu gibi sıfırdan başlıyor. Öğretmene dışarıda tutulan KL ve top-1 uyum, 262.144 tokenlık kuyruğun tamamı üzerinde. Bir tablo satırı 260 bayt: float32'de 64 değer ve Adagrad biriktiricisi.

| çekirdek nöronu | öğrenci parametresi | tablo satırı | KL | top-1 |
| :--- | ---: | :--- | ---: | ---: |
| 768 | 17.4M | yok | 2.780 | 0.388 |
| **1.024** | 17.8M | yok | **2.743** | 0.397 |
| 2.048 | 21.0M | yok | 2.859 | 0.381 |
| 4.096 | 33.6M | yok | 3.033 | 0.375 |
| 1.024 | 17.8M | 128K (32.5 MiB) | 2.707 | 0.404 |
| 1.024 | 17.8M | 1M (260 MiB) | 2.679 | 0.407 |
| **1.024** | 17.8M | 8M (2.03 GiB) | **2.618** | 0.417 |
| 2.048 | 21.0M | 8M (2.03 GiB) | 2.667 | 0.413 |

Tablosuz ve 8M satırlı 1.024 nöronluk satırlar, [2026-12-23-table-knowledge_TR.md](2026-12-23-table-knowledge_TR.md)'nin tablosuz ve sıfır kollarıdır. Her kol eager'da saniyede 12.5k ile 16.1k token arasında koştu; yani eşit token, eşit zamana yakın.

## Gösterdiği

**Bu kadar tokenda bellek tabloya ait.** Her tablo yardım etti, 1.024 nörondan büyük her çekirdek daha kötü yaptı. Satırların ilk 32.5 MiB'ı 0.036 nat değerinde ve satırlar 8M'de tükenmedi: 128K'dan 1M'ye her ikiye katlama 0.009, 1M'den 8M'ye 0.020 kazandırdı.

**Tablo, büyük çekirdeğe daha çok yardım ediyor** (2.048 nöronda 0.19, 1.024'te 0.13), ama onun yetişmesine yetmiyor: 2.618'e karşı 2.667.

## Henüz bilinmeyen

Daha büyük bir külliyatın ve daha çok adımın çekirdeğin en iyi boyutunu kaydırıp kaydırmadığı, ve satırların nerede karşılığını vermeyi bıraktığı.

## Yeniden üretmek

Depo kökünden, 19 Aralık koşusu `tmp/gpurun/qwen2`'deyken, her kol için (`neurons=`, `rows=`, `table=off`):

```bash
python research/runs/2026-12-23-core-table-budget/arm.py tmp/budget/n2048 neurons=2048 table=off
ln -s ../../gpurun/qwen2/cache tmp/budget/n2048/cache
cd examples/advanced && python -u experiment_distill.py --mode train --run ../../tmp/budget/n2048 \
    --steps 2000 --eval-every 500 --log-every 50 --table off
```
