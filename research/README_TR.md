# OdyssNet Araştırma

[English](README.md) | **Türkçe**

Bu klasör OdyssNet'in araştırma kaydıdır: projenin neyi neden kurmaya çalıştığı ve yol boyunca neyin ölçüldüğü. Reponun geri kalanı kütüphaneyi şu anki haliyle anlatır; bu klasör ise hikâyeyi tarihleri ve sayılarıyla tutar, böylece her sonuç onu üreten koşuya kadar izlenebilir.

| dosya | içeriği |
| :--- | :--- |
| [MANIFESTO_TR.md](MANIFESTO_TR.md) | OdyssNet neden var: vizyon, misyon, felsefe, yaklaşım ve hayal |
| [README_TR.md](README_TR.md) | vizyon, misyon ve ilkeler (bu sayfa) |
| [FINDINGS_TR.md](FINDINGS_TR.md) | bugüne kadarki bütün bulgular, konuya göre, sürümü ve tarihiyle |
| [runs/2026-12-19-qwen3.5-distillation_TR.md](runs/2026-12-19-qwen3.5-distillation_TR.md) | gerçek bir LLM öğretmenle ilk GPU koşusu |
| [runs/2026-12-19-memory-arms_TR.md](runs/2026-12-19-memory-arms_TR.md) | aynı koşu tablosuz, tablo + kasa ile ve VRAM, RAM ve diske yayılmış tabloyla |
| [runs/2026-12-19-samples_TR.md](runs/2026-12-19-samples_TR.md) | o koşunun öğrencisinin yazdıkları, her aşama yan yana |
| [runs/2026-12-22-autopilot-translation-reading_TR.md](runs/2026-12-22-autopilot-translation-reading_TR.md) | kendini yerleştiren bellek, çevirmenle okunan 2B tablosu, çıkarım sırasında okuma |
| [runs/2026-12-23-sparse-core_TR.md](runs/2026-12-23-sparse-core_TR.md) | aynı sinaps bütçesinde daha çok nöron |
| [runs/2026-12-23-table-knowledge_TR.md](runs/2026-12-23-table-knowledge_TR.md) | bilgi tablosunun ne bildiği, ve metni hiç okumamış tablolarda okuma |
| [runs/2026-12-23-steps-per-token_TR.md](runs/2026-12-23-steps-per-token_TR.md) | eşit tokenda `think_gap` |
| [runs/2026-12-23-state-gate_TR.md](runs/2026-12-23-state-gate_TR.md) | çekirdeğin durumuna bağlı bir tablo okuması |
| [runs/2026-12-23-generation-prefetch_TR.md](runs/2026-12-23-generation-prefetch_TR.md) | üretim sırasında sonraki tokenın tablo satırlarını tahmin etmek |
| [runs/2026-12-23-core-table-budget_TR.md](runs/2026-12-23-core-table-budget_TR.md) | 4M tokenda bellek çekirdekte mi, tabloda mı |
| [runs/2026-12-23-bigger-teacher_TR.md](runs/2026-12-23-bigger-teacher_TR.md) | bit/baytla, 2.5 kat büyük bir öğretmen |
| [runs/2026-12-23-residual-translator_TR.md](runs/2026-12-23-residual-translator_TR.md) | iki öğretmenin tabloları arasındaki çevirmenin üstünde bir artık ağ |
| [runs/2026-12-23-scale-20m_TR.md](runs/2026-12-23-scale-20m_TR.md) | beş kat metin: 20M token, beş kol |

## Vizyon

**Tüketici donanımında çalışan, akıl yürütmesiyle bilgisi birbirinden ayrı güçlü bir dil modeli.**

Düşünmeyi küçük bir OdyssNet çekirdeği yapar. Çekirdek tek bir N x N tekrarlayan matristir; derinliğini katmanlardan değil zamandan alır, bu yüzden daha fazla parametre büyütmek yerine daha fazla adım düşünebilir. Modelin *bildikleri* çekirdeğin dışında, harici durumlarda yaşar: içeriğe göre adreslenen, VRAM, RAM ve diske yayılan, kaydedilip yeniden açılabilen ve birleştirilebilen bilgi tabloları ve durum bellekleri. Böylece 10M ile 1B parametre arasındaki bir çekirdek, ağırlıklarının tutabileceğinden çok daha fazla bilgiyi yaklaşık 8 GB VRAM'li bir kartta okuyabilir.

Oraya giden yol damıtmadır. Bir öğretmen LLM (önce Qwen3.5-0.8B) bir derlemi bir kez okur; tahminleri çekirdeği eğitir, gizli durumları da çekirdeğin okumayı öğrendiği tablo satırlarına katlanır. Ardından talimat ayarı ve tercih hizalaması (SFT, DPO, GRPO) gelir, böylece sonuç yalnızca bir sonraki tokenı tahmin eden bir model değil, kullanılabilir bir asistan olur. Durumların makineler arasında paylaşılması (P2P) sonraki bir aşamadır ve şu an kurulmuyor.

Uzun vadeli hipotez ana README'de: daha fazla adım düşünen bir model, kendisinden çok daha büyük modellerin akıl yürütme derinliğine ulaşabilir (OdyssNet-1B'nin kendinden onlarca kat büyük modellerle karşılaştırılması).

## Misyon

**Beyin benzeri bir ağı kurmak, eğitmek ve çalıştırmak için kullanılabilir, açık bir kütüphane.** OdyssNet bir makale olarak değil, bir kütüphane olarak değerlendirilir:

- Yeni başlayan için kolay: sıfır ayarlı varsayılanlar (ChaosGrad adım boyunu kendi seçer, `OdyssNetTrainer` AMP'yi ve biriktirmeyi halleder), CPU'da çalışan örnekler.
- Uzmana açık: her mekanizmanın bir anahtarı, bir kancası ya da alt seviye bir API'si var.
- Dürüst: README'deki her iddiayı yeniden üreten bir örnek script var; ölçülmeyen şey ölçülmedi diye yazılır.
- MIT lisansıyla açık kaynak.

## İlkeler

- **Uzay yerine zaman.** Derinlik katman yığmaktan değil, tek bir çekirdek üzerindeki düşünme adımlarından gelir.
- **Eğitilebilir kaos.** Çekirdek kaotik dinamiklere yakın çalışır; StepNorm, kapılar ve ChaosGrad bu kaosu bastırmadan eğitilebilir tutar.
- **Her mekanizma etkisiz başlar.** Dikkat, plastisite, bilgi kanalı ve kasa köprüleri başlangıçta sıfırdır; birini açmak, eğitim aksini söyleyene kadar hiçbir şeyi değiştirmez ve her biri birebir bir ablasyondur.
- **Akıl yürütme çekirdekte, bilgi durumlarda.** Bilen kısımlar, akıl yürüten kısım yeniden eğitilmeden büyüyebilmeli, diske taşınabilmeli, birleştirilebilmeli ve paylaşılabilmeli.
- **İnanmadan önce ölç.** Olumsuz sonuçlar tutulur (System One, ikinci tohumda ayakta kalmayan cadence özellikleri) ve kaldırılan kod CHANGELOG'a yazılır.

## Nerede duruyor (Aralık 2026)

| aşama | durum |
| :--- | :--- |
| Zamansal çekirdek, ChaosGrad, dikkat, plastisite | tamam; MNIST ve kontrol görevleri örneklerle yeniden üretiliyor |
| StateVault (katmanlı durum belleği) | tamam; RTX 3060 Ti'da ölçüldü |
| Bilgi tabloları ve damıtma | tamam; öğrencinin hiç görmediği bilgilerin %79.5'i hatırlanıyor (CPU deneyi) |
| Hizalama (SFT, DPO, GRPO) | tamam; tercihler görülmemiş promptlara ulaşıyor (CPU deneyi) |
| İlk gerçek LLM koşusu | 19 Aralık 2026'da yapıldı: Qwen3.5-0.8B, 8 GB'ta 18M parametreli bir çekirdeğe |
| GPU'da tabloların RAM ve diskten akması | ölçüldü: bit bit aynı, %1 yavaş, yarı VRAM; soğuk disk yalnızca CPU'da ölçüldü (4.8.0) |
| Daha büyük çekirdekler, daha uzun derlemler, LLM ölçeğinde tablosuz karşılaştırma | 4M tokenda ölçüldü: en iyi çekirdek 1.024 nöronlu ve her tablo yardım ediyor, en çok sıfırdan eğitilen 8M satır (KL 2.74'e karşı 2.62); 20M tokenda da aynısı geçerli (1.25'e karşı 1.08) ve 2.048 nöronluk çekirdek 0.02 geride |
| Bilgi tabloları ve StateVault için tek bellek planlayıcısı | 4.5.0 ile kuruldu, 4.5.1'de GPU'da ölçüldü: kasa 2.000 adımda bir şey katmadı |
| Kendini yerleştiren bellek; öğretmenler arası tablolar; çıkarım sırasında okuma | 4.6.0'da tamam: bayraksız kart doluyor; çevrilmiş 2B tablosu, iki hasadın da okuduğu metinde 4.13.0'ın artık ağıyla hasat kazancının %79'unu veriyor (afinle %69); bir metnin tek okuması NLL'sini 0.8, onu okumamış bir tabloda 1.9 düşürüyor (4.10.0) |
| Taşınabilir bellek paketleri (P2P'nin zemini, ağ yok) | 4.7.0'da tamam: 8.4M satırlık hasat 1.1 GB'lık bir pakete giriyor ve boş bir tabloya 0.9 sn'de katlanıyor |
| Disk bütçesi ve RAM'den büyük bir tablo | 4.8.0'da tamam: soğuk diskten okunan 77.3 GiB'lık bir tablo CPU'da 8,192 aramayı 91 ms'de karşılıyor, önden getirme bunun %57'sini 20 ms'lik hesabın arkasına saklıyor |
| Seyrek bir çekirdek | 4.9.0'da tamam: eşit sinaps bütçesinde, %6.25 yoğunlukta 4 kat nöron, nöron sıkıntısı çeken MNIST'te her tohumda 2.0 puan kazandırıyor |
| Tablo ne biliyor | 4.10.0'da tamam: 19 Aralık kazancı, hasadın dışarıda tutulan metni okumasından geliyordu; okumadığı metinde eğitim metninin hasadı zarar veriyor (KL 2.74'e karşı 3.65), sıfırdan eğitilen satırlar yardım ediyor (2.62) |
| Okuyarak hatırlama | 4.10.0'da tamam: ağırlıklar donukken çıkarımda okuyan küçük bir öğrenci, sentetik bir dünya hakkında okunan sözcüklerle 0.59, başkalarıyla 0.17-0.33 cevap veriyor (şans 0.10) |
| LLM ölçeğinde token başına adım | ölçüldü: eşit tokenda en iyisi token başına bir fazladan adım (KL 2.74; adımsız 3.78, üç adımla 3.42), yedi adım ıraksıyor |
| Duruma bağlı tablo okuması | ölçüldü ve dışarıda bırakıldı: hasat tablolarında 0.08 nat, sıfırdan eğitilen satırlarda hiçbir şey |
| Üretim sırasında satır tahmini | ölçüldü ve dışarıda bırakıldı: CPU ve NVMe'de tahminler gizledikleri kadarına mal oluyor; üretim bunun yerine satırları saymadan okuyor (4.11.0) |
| Daha büyük bir öğretmen ve hiçbir öğretmenin belirlemediği bir ölçüt | 4.12.0'da ölçüldü: Qwen3.5-2B metni 0.8B'den 0.08 bit/bayt daha iyi okuyor ve 18M'lik öğrenciye fazladan bir şey öğretmiyor (ikisinden de 1.81 bit/bayt) |
| P2P durum paylaşımı | daha sonra |

Her satırın arkasındaki sayılar için [FINDINGS_TR.md](FINDINGS_TR.md) dosyasına bakın.

## Tablolar ve kasa için tek depolama katmanı (4.5.0 ile kuruldu, 4.5.1'de ölçüldü)

Bilgi tabloları ve StateVault aynı üç katmanı (VRAM, sabitlenmiş RAM, disk) kullanıyor ama her birinin kendi katman yöneticisi var ve `plan_memory` yalnızca tabloyu boyutluyor. İkisi birden bağlandığında bütçe elle bölünmek zorunda.

4.5.0 ile kuruldu ve 4.5.1'de GPU'da ölçüldü:

- **İki adresleme ayrı kalır.** Tablo satırı son birkaç tokenın hash'iyle bulunur, bu yüzden adımdan önce bilinir ve diskten önden getirilebilir; kasa durumu çekirdeğin o anki durumuna benzerlikle bulunur ve hiçbir token hash'inin bulamayacağı "buna benzer bir an"ı bulur. Biri ansiklopedi, öteki hafıza; ikisi de gerekli.
- **Depolama ortak olur.** `plan_memory(..., vault_dim=...)` VRAM, sabitlenmiş RAM ve disk payını tek bir bütçeden ikisine dağıtır, `rebalance(table, vault)` de ikisinin tuttuğu baytları bayt başına okumaya göre yeniden böler; sıcak tablo satırları ile sıcak kasa durumları iki sabit bütçe yerine tek bir bütçe içinde yarışır.
- **Ölçülür.** `experiment_distill.py` kolları tek bir öğretmen geçişi üzerinde koşturur: yalnızca tablo, `--table off`, `--rebalance-every` ile `--vault on` ve `--reserve-vram` / `--ram-fraction` ile RAM'e ve diske itilmiş bir tablo. GPU'da hasadı dışarıda tutulan metni okumuş bir tablo, o metnin KL'sini 2.69'dan 1.85'e indiriyor, katmanlı tablo VRAM'deki tabloyla bit bit aynı eğitiliyor ve yanındaki kasa 2.000 adımda bir şey katmadı ([koşu](runs/2026-12-19-memory-arms_TR.md)).
