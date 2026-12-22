# Damıtmada token başına adım

[English](2026-12-23-steps-per-token.md) | **Türkçe**

23 Aralık 2026 · OdyssNet 4.9.0

## Bu koşu neden yapıldı

OdyssNet'te derinlik zamansal: her token için `think_gap` kadar fazladan adım. Adımları bir durma kuralıyla token başına dağıtmadan önce sorulması gereken, damıtılmış bir öğrencinin bunların fazlasını kullanıp kullanmadığı. `experiment_llm.py` taraması gap'leri eşit duvar saatinde karşılaştırmıştı, bu yüzden derin gap'ler daha az token gördü; bu tarama tokenları eşit tutuyor.

## Düzen

19 Aralık öğretmen geçişi ve tablosuz öğrenci (`--table off`): batch 32 × 64 ile 2.000 adım, yani her gap'te 4.096.000 token. Her gap, 19 Aralık `config.json`'unun yalnızca `think_gap`'i değiştirilmiş kendi koşu dizininde; gap 1, 19 Aralık bellek kollarının tablosuz kolu. Dışarıda tutulan KL, perplexity ve top-1 uyum, 262.144 tokenlık kuyruğun tamamı üzerinde.

| think_gap | token başına adım | KL | ppl | top-1 | token/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 3.778 | 319.4 | 0.240 | 27.582 |
| 1 | 2 | **2.743** | **127.1** | **0.397** | 16.147 |
| 3 | 4 | 3.420 | 239.1 | 0.309 | 8.102 |
| 7 | 8 | 11.842 | 1.2e7 | 0.020 | 4.826 |

## Gösterdiği

Eşit tokenda en iyi derinlik, token başına bir fazladan adım. O adım olmadan öğrenci 1.04 nat KL kaybediyor, üç adımla 0.68. Derin gap'ler yalnızca daha yavaş değil, eğitilmesi de daha zor. Gap 3'ün damıtma kaybı 200. adımdan 900. adıma kadar 6.2'de duruyor, ancak ondan sonra düşüyor ve 2.000. adımda hâlâ düşmekte. Gap 7, 250. adımda 7.3'e iniyor, 650. adımda 10–11'e geri tırmanıyor ve orada kalıyor; oysa eğitici, ChaosGrad'ın kayıp sıçraması frenini besliyor.

Bir durma kuralı, bu öğrencinin henüz kullanamadığı adımları dağıtırdı. Derin açılımların önce eğitilebilmesi gerekiyor.

## Henüz bilinmeyen

Daha büyük bir külliyatta daha uzun eğitimle gap 3'ün gap 1'i geçip geçmediği; burada 2.000 adım eğitim metninin üzerinden zaten bir kez geçiyor. Gap 7'yi ıraksatan şeyin adım ölçeği mi, yoksa parça başına 512 adımdan geçen gradyan mı olduğu. Bir tablonun en iyi derinliği değiştirip değiştirmediği.
