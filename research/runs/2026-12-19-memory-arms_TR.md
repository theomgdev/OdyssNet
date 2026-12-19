# GPU'da bellek kolları: tablo, tablosuz, tablo + kasa, katmanlı tablo

[English](2026-12-19-memory-arms.md) | **Türkçe**

19 Aralık 2026 · OdyssNet 4.5.0, düzeltmeler 4.5.1'de · `examples/advanced/experiment_distill.py`

## Neden bu koşu

[İlk LLM koşusu](2026-12-19-qwen3.5-distillation_TR.md) üç şeyi ölçmeden bırakmıştı: tablonun gerçek metinde ne kattığını, tablonun bir GPU'da RAM'den ve diskten akarken değerini koruyup korumadığını ve 4.5.0'da kurulan ortak bütçe altında tablonun yanındaki bir StateVault'un ne kattığını. Bu koşu aynı öğretmen geçişi üzerinde bunları cevaplıyor.

## Kurulum

Her şey ilk koşudaki gibi: RTX 3060 Ti 8 GB, 4M wikisent2 tokenı üzerinde aynı Qwen3.5-0.8B öğretmen önbelleği, 18M parametreli öğrenci, batch 32 x 64 ile 2.000 adım, her 500 adımda değerlendirme. Her kolun kendi `--out`'u var ve hasat edildiği haliyle tablonun bir kopyasından başlıyor (`--table-from` bozulmamış kopya), böylece hiçbir kol başkasının satırlarını eğitmiyor.

| kol | bayraklar | bellek yerleşimi |
| :--- | :--- | :--- |
| A | (yok) | tablonun tamamı L1'de (8.388.608 satır, 2.03 GiB) |
| B | `--table off` | tablo yok |
| C | `--vault on --rebalance-every 250` | tablo L1'de; kasa L1'de 14.494 durum (0.06 GiB), L2'de 115.954 (0.50 GiB) |
| D | `--reserve-vram 5.77G --ram-fraction 0.0122` | tablonun %18'i L1, %23'ü L2, %59'u L3 |
| D2 | `--reserve-vram 5.62G --ram-fraction 0.0132` | tablonun %25'i L1, %26'sı L2, %49'u L3 |

C 4.5.0'da, aşağıdaki düzeltmeden sonra da 4.5.1'de (C2) koştu. D `--mode plan` ile boyutlandı; bu mod boş VRAM'i çekirdek ve CUDA bağlamı kurulmadan okuduğu için bölüşüm her biri dörtte bir yerine 18/23/59 çıktı. D2, eğitim sürecinin gördüğü boş VRAM'den (6.81 GiB) ayarlandı.

## Sonuçlar

Dışarıda tutulan ölçüler son değerlendirmeden (32.768 token). Saniyede token, 2.000. adımdaki yürüyen ortalama. Zirve VRAM `torch.cuda.max_memory_allocated`; GPU toplamı, nvidia-smi'nin bütün kart için zirvesi ve yaklaşık 490 MiB başka süreç içeriyor. RAM zirve RSS.

| kol | KL | ppl | top-1 | token/s | zirve VRAM | GPU toplamı | RAM | disk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19 Aralık koşusu | 1.8536 | 52.88 | 0.4876 | 12.403 | | 4.605 MiB | 4.20 GB | 2.1 GB |
| A tablo | 1.8536 | 52.88 | 0.4876 | 12.678 | 3.00 GiB | 3.849 MiB | 4.26 GB | 2.2 GB |
| B tablosuz | 2.6871 | 111.65 | 0.4122 | 16.147 | 0.96 GiB | 1.751 MiB | 1.92 GB | 69 MB |
| C tablo + kasa (4.5.0) | 1.8439 | 52.49 | 0.4867 | 11.851 | 4.24 GiB | 7.628 MiB | 8.49 GB | 2.2 GB |
| C2 tablo + kasa (4.5.1) | 1.8547 | 53.31 | 0.4863 | 11.893 | 3.07 GiB | 5.876 MiB | 6.89 GB | 2.2 GB |
| D katmanlı 18/23/59 | 1.8536 | 52.88 | 0.4876 | 12.612 | 1.34 GiB | 2.149 MiB | 5.07 GB | 2.2 GB |
| D2 katmanlı 25/26/49 | 1.8536 | 52.88 | 0.4876 | 12.563 | 1.49 GiB | 2.306 MiB | 5.30 GB | 2.2 GB |

Her değerlendirmede dışarıda tutulan KL:

| kol | 500 | 1.000 | 1.500 | 2.000 |
| :--- | ---: | ---: | ---: | ---: |
| 19 Aralık, A, D, D2 | 2.1309 | 2.0320 | 1.8744 | 1.8633 |
| B | 3.7319 | 3.1248 | 2.8551 | 2.7429 |
| C | 2.1337 | 2.0178 | 1.8867 | 1.8526 |
| C2 | 2.1300 | 2.0136 | 1.8864 | 1.8533 |

Sonda tablo ve kasa:

| kol | tablo satırları L1 / L2 / L3 | aramaların isabeti L1 / L2 / L3 | kasa |
| :--- | :--- | :--- | :--- |
| A | 8.388.608 / 0 / 0 | 1.0 / 0 / 0 | |
| C | 7.449.156 / 929.164 / 10.288 | 1.0 / 0 / 0 | 10.695 durum; L1 311 MB, L2 295 MB, diskte 0 |
| C2 | 7.459.174 / 929.162 / 272 | 1.0 / 0 / 0 | 10.356 durum; L1 309 MB, L2 295 MB, diskte 0 |
| D | 1.499.141 / 1.928.650 / 4.960.817 | 0.766 / 0.173 / 0.061 | |
| D2 | 2.118.607 / 2.159.924 / 4.110.077 | 0.843 / 0.157 / 0.00001 | |

C'de yeniden dengeleme, önce L1 sonra L2, tablo / kasa: 250. adımda 1.899 / 245 MiB ve 181 / 331 MiB; 2.000. adımda 1.847 / 297 MiB ve 230 / 282 MiB. Her seferinde kasaya doğru 4–18 MiB kaydı. C2 aynı yoldan 1.850 / 294 ve 230 / 282'ye vardı.

## Gözlemler

- **Sonucun çoğunu tablo taşıyor.** Tablo olmadan dışarıda tutulan KL 1.85 yerine 2.69, perplexity 52.9 yerine 111.6, top-1 uyum 0.49 yerine 0.41. Bedeli hızın %22'si (saniyede 16,1 bine karşı 12,7 bin token) ve 2 GiB VRAM. Satırların öğretmenin bilgisini mi yoksa n-gram istatistiklerini mi taşıdığını bu koşu ayırmıyor.
- **Koşu tekrarlanıyor.** A kolu her değerlendirmede 19 Aralık koşusunu dört basamağa kadar tutturuyor; yani 4.5.0, kasasız tablolu yolda hiçbir şeyi değiştirmemiş.
- **Katmanlı tablo, VRAM'deki tabloyla tıpatıp aynı eğitiliyor.** D ve D2 her değerlendirmede A'yla bit bit aynı; hız %1 düşük, zirve VRAM yarı yarıya (3.00'e karşı 1.49 GiB). Satırların yarısı RAM'de ya da VRAM'deyken (D2) disk katmanı aramaların %0.001'ine, %41'iyken (D) %6.1'ine cevap verdi; hız aynı kaldı. Disk katmanı, 40 GB boş RAM'i olan bir makinede belleğe eşlenmiş bir dosya, bu yüzden okumaları işletim sisteminin sayfa önbelleğinden geldi. Soğuk disk ve RAM'den büyük bir tablo ölçülmedi.
- **Tablonun yanındaki kasa 2.000 adımda ölçülebilir bir şey katmadı.** C ve C2, A'nın 1.854'üne karşı 1.844 ve 1.855'te bitiyor. İki kasa koşusu 0.011 farklı, çünkü hatırlama kasa kolunu bit bit tekrarlanamaz yapıyor; etki kendi saçılımının içinde. Bedeli hızın %6'sı. Kasa yaklaşık 10.500 durum tuttu.
- **Yeniden dengeleme kasaya tuttuğundan çok daha fazlasını veriyor.** 10.695 durum yaklaşık 50 MB tutuyor; yeniden dengeleme kasaya 311 MB VRAM ve 295 MB RAM verdi. %10'luk taban tek başına 2.1 GiB'lık bir L1'in 214 MiB'ı; kimsenin okumadığı baytlar da her tarafın kazandığı oranda paylaşılıyor. Yerinden ettiği tablo satırları hiçbir aramanın okumadığı satırlardı, bu yüzden burada hiçbir şeye mal olmadı; okunan satırların sığmadığı bir kartta onları VRAM'den iterdi. Yeniden dengeleme yalnızca ikisinin tuttuğu baytları taşıyor; bu yüzden C'de boşta VRAM varken bile 10.288 tablo satırını diske gönderdi. Hiçbir koşu bir bedel göstermediği için ikisi de 4.5.1'de değiştirilmedi.
- **`resize` tablonun L1'inden iki kopya tutuyordu** (4.5.1'de düzeltildi). Her yeniden dengeleme yeni L1'i eskisi hâlâ yaşarken ayırıyor ve iki katmanı da bütün olarak ana bellekten geçiriyordu. Bu, C'nin zirve VRAM'ini 3 yerine 4.24 GiB yaptı ve kartın 7.6 GB'ını doldurdu. 4M satırlık bir tabloda sekiz yeniden dengelemelik bir sonda, zirveyi düzeltmeden önce 1.96 GiB (1.03 GiB'lık L1'in iki katı), sonra 1.03–1.10 GiB gösterdi. C2'nin zirvesi 3.07 GiB ve kartta 5.9 GB; RSS'i 8.49'dan 6.89 GB'a indi. A'nın üstünde kalan 2.6 GB RSS'in izi sürülmedi.
- **`stats()`, tamamı L1'de olan bir tablo için `hit_l1` 0.9999998 bildiriyordu** (4.5.1'de düzeltildi).

## Bu koşu yüzünden düzeltilenler (4.5.1)

- `KnowledgeTable.place` yeni katmanları ayırmadan önce eskilerini bırakıyor ve satırları 262.144'lük parçalarla taşıyor; böylece bir yeniden boyutlama bir L1'lik VRAM ve bir parçalık ana bellek ara alanı istiyor.
- `KnowledgeTable.stats` gerçek arama sayısına bölüyor.
- Her biri kendi düzeltmesinden önce kırılan iki test: CUDA'da bir yeniden boyutlama tablonun kapladığının yarım L1 üstünde kalıyor ve her satırı koruyor; L1'de tutulan bir tablo tam 1, 0, 0 isabet bildiriyor. Test takımında 615 test var, 4 + 1'i CUDA'da; hepsi RTX 3060 Ti'da geçiyor.

## Bu koşunun ölçmedikleri

- Soğuk bir disk katmanı ve RAM'den büyük bir tablo.
- Kasanın daha uzun koşularda ya da önceki bağlamın tekrar ettiği metinde ne kattığı.
- Tablo VRAM'e sığmadığında daha küçük ya da kasanın tuttuğuna bağlı bir tabanın bir şey değiştirip değiştirmediği.

## Tekrarlamak için

```bash
cd examples/advanced
R=runs/qwen     # 19 Aralık koşusunun dizini
python experiment_distill.py --mode train --run $R --steps 2000 --eval-every 500 \
    --out runs/arm_A --table-from <$R/table'ın bozulmamış kopyası>
# B: --table off ekle   C: --vault on --rebalance-every 250
# D: --reserve-vram 5.62G --ram-fraction 0.0132 (--mode plan ile kontrol et; bu mod
#    eğitimin gördüğünden fazla boş VRAM okur)
```
