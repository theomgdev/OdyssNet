# Seyrek bir kaos çekirdeği

[English](2026-12-23-sparse-core.md) | **Türkçe**

23 Aralık 2026 · OdyssNet 4.9.0 · [`2026-12-23-sparse-core.py`](2026-12-23-sparse-core.py)

## Neden bu koşu

Yoğun bir çekirdek N nöron için N² sinaps öder; sabit bir parametre bütçesinde nöron sayısı bütçenin kareköküdür. Korteksteki bir nöron ise ötekilerin çok küçük bir payına ulaşır. `OdyssNet(density=d)` köşegen dışındaki her sinapsı d olasılıkla tutar; böylece aynı sinapslar daha çok nöron satın alabilir. Soru birincil metriğin sorusu: parametre başına yetenek.

## Düzen

CPU'da MNIST, 4 iş parçacığı, ayar gerektirmeyen `OdyssNetTrainer`, doğruluk 10 bin görüntülük test kümesinin tamamında. `examples/convergence_mnist.py`'deki gibi pikseller nörondur: 784 ya da 196 giriş, 10 çıkış, gerisi gizli. 28×28'de bir koşu 3,000 görüntüde 6 dönem, 10 düşünme adımıyla eğitilir; 14×14'te 20,000 görüntüde 3 dönem, 15 adımla.

Maske çatallanmış bir RNG altında çekilir, yani bir tohumdaki seyrek çekirdek, sinapsları çıkarılmış yoğun çekirdektir. Kalan sinapslar 1/√d ile ölçeklenir; bu, her nöronun toplam girdisini yoğun çekirdekteki varyansında tutar. Olmayan bir sinaps, köşegeni sıfırda tutan üç korumayla sıfırda tutulur. Koşunun her satırı [`2026-12-23-sparse-core.jsonl`](2026-12-23-sparse-core.jsonl) dosyasında.

## 1. Aynı nöronlarda daha az sinaps

794 nöron, 28×28:

| yoğunluk | parametre | tohum 42 | tohum 123 | ortalama |
| :--- | ---: | ---: | ---: | ---: |
| yoğun | 633,612 | 92.21 | 91.14 | 91.67 |
| 0.5 | 319,341 | 91.91 | 90.88 | 91.39 |
| 0.25 | 161,187 | 91.66 | 91.51 | 91.59 |
| 0.125 | 82,671 | 91.19 | 91.24 | 91.22 |
| 0.0625 | 43,403 | 88.66 | 88.83 | 88.75 |
| 0.25, ölçeksiz | 161,187 | 86.54 | 85.99 | 86.27 |
| 0.0625, ölçeksiz | 43,403 | 84.44 | 84.88 | 84.66 |

Sinapsların sekizde birine kadar çekirdek 0.46 puan kaybediyor; bu, yoğun çekirdeğin kendi iki tohumu arasındaki 1.07 puandan az. On altıda birde sabit bir maske 2.9 puan kaybettiriyor. 1/√d ölçeği olmadan karşılaştırma bağlantıyı değil başlatmayı ölçüyor: dörtte birde 5.3 puan kayıp.

## 2. Aynı sinapslar daha çok nöronda

28×28, yaklaşık 630 bin canlı sinaps:

| nöron | yoğunluk | parametre | 42 | 123 | 7 | 1 | ortalama | eşli kazanç |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 794 | yoğun | 633,612 | 92.21 | 91.14 | 91.89 | 92.96 | 92.05 | |
| 1,588 | 0.25 | 637,503 | 92.34 | 92.13 | 91.97 | 92.86 | 92.33 | +0.28, 4 tohumun 3'ünde |
| 3,176 | 0.0625 | 642,751 | 93.21 | 90.97 | 92.78 | 92.21 | 92.29 | +0.24, 4'ün 2'sinde |
| 1,588 | yoğun | 2,527,302 | 92.83 | 92.42 | | | 92.62 | 4.0 kat parametreyle +0.95 |

Ölçülebilir bir kazanç yok: 3,000 görüntüde bu görev nöron sıkıntısı çekmiyor.

14×14, 20,000 görüntü, yaklaşık 42 bin canlı sinaps:

| nöron | yoğunluk | parametre | 42 | 123 | 7 | 1 | ortalama | eşli kazanç |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 206 | yoğun | 43,260 | 93.42 | 91.25 | 93.25 | 92.64 | 92.64 | |
| 412 | 0.25 | 44,332 | 93.79 | 93.92 | 94.10 | 95.14 | 94.24 | **+1.60, 4'ün 4'ünde** |
| 824 | 0.0625 | 46,064 | 94.86 | 95.01 | 95.71 | 93.02 | 94.65 | **+2.01, 4'ün 4'ünde** |
| 412 | yoğun | 171,186 | 95.46 | 94.74 | | | 95.10 | 3.96 kat parametreyle +2.77 |
| 824 | yoğun | 681,654 | 95.93 | 95.75 | | | 95.84 | 15.8 kat parametreyle +3.50 |

Canlı sinapslar %1 içinde eşit (42,230 ile 42,562 arası). Fazladan gelen %2.5 ve %6.5'lik parametre çoğunlukla nöron sayısıyla büyüyen dört nöron başı vektör. 42 ve 123 tohumlarında %6.25 yoğunluktaki 824 nöron, 824 yoğun nöronun kazancının %74'ünü onların parametrelerinin %6.8'iyle geri alıyor.

## Maliyet

Depolama ve adımın matris çarpımı yoğun kalıyor; bu yüzden %25'te 2N nöron adımın FLOP'larının 4 katına, %6.25'te 4N ise 16 katına mal oluyor. 14×14'te üç kol başka işlerle paylaşılan bir CPU'da yaklaşık 10, 14 ve 34 sn'de eğitildi. Ölçülen adımlar kernel başlatma sınırlı, bu yüzden seyrek bir kernel yazılmadan önce yoğun olanla karşılaştırılarak ölçülmeli.

## Ne anlama geliyor

Eşit parametre bütçesinde, görevin nöron sıkıntısı çektiği yerde daha geniş ve seyrek bir çekirdek daha iyi bir alım; çekmediği yerde nötr. Birincil metriğin sorduğu takas bu, ve artık tek bir kurucu argümanı. Henüz bilinmeyenler: bunun rekor yapılandırmalarında ve ölçekte geçerli olup olmadığı (GPU gerekir), ve SET ile RigL'deki gibi zayıf sinapsları budayıp başkalarını yeniden büyüten hareketli bir maskenin, sabit maskenin 2.9 puan kaybettirdiği %5–10 yoğunlukta doğruluğu tutup tutmadığı. Hebbian izi yoğun olduğu için seyrek bir çekirdek henüz plastik olamıyor.
