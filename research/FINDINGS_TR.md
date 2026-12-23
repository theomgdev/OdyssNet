# Bulgular

[English](FINDINGS.md) | **Türkçe**

OdyssNet'in bugüne kadar ölçtüğü her şey, konuya göre gruplanmış, en yeni konu en sonda. Her satır geldiği sürümü ve tarihi belirtir; onu yeniden üreten örnek script varsa adı verilir. Tüm ayrıntılar [CHANGELOG.md](../CHANGELOG.md) ve ana [README_TR](../README_TR.md) dosyasında.

## 1. Katman yerine zamansal derinlik

Tek bir N x N çekirdek, gizli katman yok, derinlik düşünme adımlarından. Tüm sayılar `examples/` içindeki scriptlerle yeniden üretilir.

| görev | sonuç | script |
| :--- | :--- | :--- |
| özdeşlik | kayıp 0.000000 | `convergence_identity.py` |
| XOR, 3 nöron, 5 adım | çözüldü, kayıp 0.000000 | `convergence_gates.py` |
| MNIST, sıfır gizli katman | %98.71 | `convergence_mnist.py` |
| sürekli ağırlık yenilemeli MNIST | %98.70 | `convergence_mnist_revive.py` |
| gömülü MNIST, 10 nöronlu çekirdek (8k parametre) | %93.71 | `convergence_mnist_embed.py` |
| MNIST rekoru, **634 parametre** | **%89.89** (zirve %90.91) | `convergence_mnist_record.py` |
| 7x7 MNIST, 4.669 parametre | %96.05 | `convergence_mnist_tiny.py` |
| rakam üretici, 728 parametre | on rakamın hepsi okunaklı, kayıp 0.6522 | `convergence_mnist_reverse_record.py` |
| sinüs dalgası, gecikmeli toplayıcı, mandal, kronometre, düşünen dedektif | çözüldü (bellek, zamanlama, karar tutma, zaman üzerinde XOR) | `examples/advanced/` |

**Gösterdiği:** zaman, uzamsal derinliğin yerini tutabiliyor. Düşünen dedektif zaman üzerindeki XOR'u ancak girdiyi sindirmesi için sessiz adımlar verildiğinde çözüyor; dil modeli çalışmasının temeli bu.

## 2. ChaosGrad, sıfır ayarlı optimizer (2.6.0, Ağustos 2026)

- Adam tarzı ön koşullandırma artı çevrimiçi adım boyu tahmini; parametre aileleri (`chaos_core`, `memory_feedback`, `projections`, `plasticity`, `modulation`, sonradan `attention`), başlangıç ağırlık ölçeğine bağlı bir çekiş sınırı ve kayıp sıçraması freni. Varsayılan budur (`lr=None`).
- Kaos çekirdeği, eğitim kaybının göstermediği dejenere bir yutucu duruma düşebiliyor (2.6.2); LLM örneği bu yüzden soğuk başlangıç hata oranlarını raporluyor.
- Fren önceleri kayıp hâlâ yükselirken kendini bırakıyor ve sıradan gürültüde tahminciyi kalıcı olarak bozuyordu (2.6.1, 2.6.3); ikisi de düzeltildi.
- 4.1.0'da her eleman bazlı güncelleme tek bir çoklu tensör çekirdeğinde koşuyor; CPU'da ve RTX 3060 Ti'da tensör tensör döngüyle bit düzeyinde aynı.

## 3. Zamansal dikkat (3.0.0, 22 Ağustos 2026)

- Çekirdeğin kendi durum geçmişi üzerinde, zaman boyunca bağlanan dikkat; gerçek bir KV önbelleğiyle (gruplanmış sorgu başlıkları, RoPE, kayan pencere, halka tampon). Varsayılan kapalı; çıkış projeksiyonu sıfırdan başlıyor.
- Dalı kendi genişliğinin kareköküne bölmek, dikkatin ağa yardım mı edeceğini yoksa onu mu bozacağını belirledi.
- Token başına daha çok öğreniyor, saniye başına daha pahalı: batch 64 ve 128'de kapalı ile açık arasında saniye başına token farkı yaklaşık 3.5 kat; TinyStories'te eşit süre verildiğinde (kol başına 2 dk) dikkatsiz kol kazanıyor. Adım, çekirdek başlatma sayısıyla sınırlı, bu yüzden en büyük hızlanma `torch.compile`.
- RTX 3060 Ti'da (4.1.0, Aralık 2026): derlenmiş dikkat eager ile 7e-8 içinde eşleşiyor, batch başına 10.9 ms; `experiment_llm --compile` saniyede yaklaşık 58 bin tokenla eğitiyor (eager 25.7 bin), val kaybı 2.3486'ya karşı 2.3460.
- Sentetik ilişkisel hatırlamada dikkat yardım etmedi; bu da sonuçla birlikte kayıtlı.

## 4. Hebbian plastisite ve kovan zihni (3.1–3.2, Ağustos 2026)

- Plastisite ilk haliyle neredeyse etkisizdi; dört kusur düzeltildi (3.1.0) ve iz bir matris olarak değil, yazımları olarak tutuluyor (3.2.0).
- **Kovan zihni** (3.1.1, `convergence_hive_mind.py`): sekiz beden tek bir çekirdeği yalnızca ortak bir plastik iz üzerinden paylaşıyor. Her beden hiç görmediği halka kenarlarını hatırlıyor ve dört kenara kadar zincirler kuruyor: **0.125 şansa karşı 1.000**, çalışma anında hiçbir gradyan adımı olmadan. Ayrı koşturulduğunda aynı ağırlıklar şans seviyesine düşüyor.
- Hebbian okuma her adımda `(S, S, B, N)` boyutlu bir tensör kuruyordu (4.1.0); işlem sırasının düzeltilmesi Hebbian LLM'i tek CPU iş parçacığında saniyede 127'den 527 tokena çıkardı.

## 5. Nakille beceri aktarımı

- `convergence_skill_transfer.py`: küçük bir çekirdek gecikmeli toplamayı öğreniyor; ağırlıkları daha büyük bir çekirdeğe naklediliyor (parametrelerinin %6.7'si), o da çarpmayı öğreniyor. Son kayıp sıfırdan eğitilene karşı 0.0165'e 0.0283; sıfırdan eğitilen model 0.020'ye hiç ulaşmıyor.
- Bir tohum kontrolü kazancı dört tohumun birinde buldu; yani gönderilen tohumda gerçek bir etki, ama henüz sağlam değil.

## 6. UNet ve VAE olmadan görüntü difüzyonu (3.3–3.6, Ağustos–Eylül 2026)

- Tüm gürültü gidericisi tek bir OdyssNet (`experiment_diffusion.py`, 573 bin parametre): RTX 3060 Ti'da 15 dakikada **%91.2 koşullama sadakati**.
- Mekanizma, gürültü giderme yörüngesini çekirdeğin durumunda taşımak: aynı boyutta belleksiz bir kontrole karşı %10.4'e %83.6 sadakat.
- Sabit hesapta `K x E`, bütçeyi gürültü giderme adımları yerine düşünme derinliğine harcamak sadakati %73.0'dan %95.0'a çıkarıyor.
- Çıktı görüntünün `n_out` ranklı bir görünümü, bu yüzden gürültüyü tahmin etmek yapısı gereği imkânsız; varsayılan x0 tahmini.
- Bazı özellikler (`--cadence`, `--echo-cadence`) ikinci bir tohumda ya da ikinci bir veri setinde ayakta kalmadı ve kapalı duruyor.

## 7. Olumsuz bir sonuç: System One (3.8–4.0, Ekim 2026)

Tipli sorulara tek geçişte cevap veren bir karar katmanı eğitim bağlamlarını ezberledi (eğitimde %100'e kadar doğruluk), ama denenen her yapılandırmada dışarıda tutulan sorularda şans seviyesinde kaldı. 4.0.0'da, yalnızca onun kullandığı önbellek dallandırma API'siyle birlikte kaldırıldı.

## 8. StateVault: katmanlı durum belleği (4.1.0, 10 Aralık 2026)

- Durumlar bir VRAM levhasında (L1), sabitlenmiş RAM'de (L2) ve diskte bellek eşlemeli parçalarda (L3) yaşıyor, içeriğe göre adresleniyor. Hatırlama üçünü tek bir sıralamayla arıyor; kayıtlar neredeyse aynı olanları eklemek yerine birleştiriyor.
- RTX 3060 Ti, 256 nöron, 96.545 durum: saniyede 8.228 durum alınıyor, saniyede 2.434 hatırlama sorgusu (batch 64, top-k 8), katman isabetleri 0.35 / 0.35 / 0.31, diskte durum başına 1.206 bayt, iki bayt tavanı da korundu.
- Dikkat açıkken çekirdeğe giden köprü hiç parametre eklemiyor ve kasa bağlı değilken çekirdeği bit düzeyinde aynı bırakıyor.

## 9. Bilgi tabloları ve damıtma (4.2.0, 16 Aralık 2026)

- Her token, son birkaç tokenının hash'iyle adreslenen tablo satırlarını okuyor; böylece bir parçanın satırları o parça koşmadan bilinir ve RAM'den ya da diskten akabilir. Satırlar satır bazlı Adagrad ile eğitiliyor ve parametre değiller.
- `convergence_knowledge_transfer.py` (CPU): 400 öznenin 200'ü hakkındaki cümlelerden damıtılan bir öğrenci, tablosu o bilgileri okumuş bir öğretmenden hasat edildiğinde diğer 200 özne hakkındaki bilgilerin **%79.5**'ini hatırlıyor; aynı çekirdek tablosuz, sıfırdan eğitilmiş tabloyla ya da 5 kat geniş haliyle %0.1–0.3'te kalıyor (şans %0.5). Bilgi ile akıl yürütme ayrışıyor.
- CPU'da önden getirme tablonun G/Ç'sinin %22'sini gizliyor; kalanın çoğu yeni bir bellek eşlemesine geri yazma.

## 10. Hizalama: SFT, DPO, GRPO (4.3.0–4.4.0, 16 Aralık 2026)

- `convergence_alignment.py` (CPU): yaklaşık eşit oranda kopyalayan ya da ters çeviren (%46.9 / %46.6) temel bir modele ters çevirmenin daha iyi olduğu söyleniyor. Hiçbir aşamada görülmemiş 200 promptta DPO sonrası **%93.4**, GRPO sonrası **%94.1** ters çeviriyor.
- NLL terimi olmayan saf DPO, zamanın %96.2'sinde iki cevabı da üretmedi: seçilen ve reddedilen aynı tokenları paylaştığında, ikisini birden olasılıksız yaparak aradaki farkı açıyor. Eğitici varsayılan olarak seçilen cevabın NLL'ini tutuyor.
- Örnekleme durumu tokendan tokena taşıyor ve tek geçişli puanlamayla birebir eşleşiyor, bu yüzden GRPO yazıldığı gibi on-policy.
- Bir QA turu (4.4.0), CUDA AMP altında ilk bilgi satırı adımının yanlış kayıp ölçeğini kullandığını buldu (65.536 kat gradyan); ilk GPU koşusundan önce düzeltildi.

## 11. İlk LLM koşusu (4.4.1, 19 Aralık 2026)

Öğretmen Qwen/Qwen3.5-0.8B, **18M parametreli** öğrenci, wikisent2'den **4M token** ve **8M satırlık** bilgi tablosu, tek bir RTX 3060 Ti'da (8 GB). Tüm anlatım: [runs/2026-12-19-qwen3.5-distillation_TR.md](runs/2026-12-19-qwen3.5-distillation_TR.md).

| aşama | sonuç |
| :--- | :--- |
| damıtma, 2.000 adım | KD kaybı 9.77 -> 2.63; dışarıda tutulan KL **1.85**, perplexity 52.9, top-1 uyum 0.49 |
| ultrachat_200k ile SFT | dışarıda tutulan cevap NLL'i 6.80 -> 4.64 |
| ultrafeedback_binarized ile DPO | tercih doğruluğu 0.50 -> 0.55 |
| hakemi öğretmen olan GRPO | öğretmenin cevaplara verdiği log-olasılık -14.4 -> -8.0 |

**23 Aralık'ta düzeltildi** (bulgu 16): hasat, KL'nin puanlandığı dışarıda tutulan kuyruğu okumuştu. Tablonun hiç okumadığı metinde aynı öğrenci, sıfırdan eğitilen satırlarla 2.62'ye, tablosuz 2.74'e ulaşıyor.

**Gösterdiği:** durumlu LLM hattının tamamı 8 GB'lık bir tüketici kartında baştan sona çalışıyor ve öğretmeninden 44 kat küçük bir çekirdek, küçük bir derlemden öğretmenin dağılımını yakından takip ediyor. Bu boyutta ürettiği metin akıcı ama anlamı zayıf.

**Örneklerin gösterdiği** ([runs/2026-12-19-samples_TR.md](runs/2026-12-19-samples_TR.md), sabit tohumlar, 13 prompt): damıtma derlemin üslubunu öğreniyor, SFT onu olgular olmadan bir asistanın üslubuna taşıyor; DPO'nun 500 adımı metni pek değiştirmiyor. Ödülü öğretmenin log-olasılığı olan GRPO, öğretmenin tahmin edilebilir bulduğu rakam dizileri ve tekrarlarla hakemi kısmen kandırıyor; bu yüzden bir tekrar cezasına ve daha büyük bir `--beta`'ya ihtiyaç duyuyor. İngilizce wikisent2'den kurulan öğrenci sözlüğünde Türkçe yok, sohbet düzeninin bittiği `assistant` kelimesi bile yok.

## 12. Tablo ve kasa için tek bellek bütçesi (4.5.0, 19 Aralık 2026)

- `plan_memory(..., vault_dim=...)` bir bilgi tablosunu ve bir StateVault'u tek bir VRAM/RAM/disk bütçesinden boyutluyor. Kasa, payına kadar VRAM'i önce alıyor; çünkü durumları benzerlikle bulunuyor ve önden getirilemiyor, tablo ise alt katmanlarını önden getirmenin arkasına saklayabiliyor.
- `rebalance(table, vault)` ikisinin tuttuğu baytları koruyup bayt başına okumaya göre yeniden bölüyor (tablonun arama sayıları ile kasanın hatırlama isabetleri); kasanın yeni yazımları için bir taban ayrılıyor. İki taraf da satır ya da durum kaybetmeden yeniden boyutlanıyor (test edildi).
- İki sarmalayıcı tek bir çekirdekte üst üste çalışıyor (`StatefulOdyssWrapper(KnowledgeOdyssWrapper(core, ...), vault)`): eğitici tablo satırlarını ikisinin içinden adımlıyor, dışarıda tutulan değerlendirme de kasadan hatırlıyor ama ona yazmıyor.
- CPU smoke koşusunda (küçük, rastgele bir Qwen3.5 öğretmen, 60 adım) kollar dışarıda tutulan KL'de tabloyla 0.31, tablosuz 0.92, tablo ve kasayla 0.24 verdi. Bu koşu yalnızca bağlantıları sınıyor; iki belleğin ne kattığını söylemek için çok küçük.
- **GPU'da** (4.5.1, 19 Aralık 2026), ilk LLM koşusuyla aynı 2.000 adımlık damıtma, her kol hasat edilmiş tablodan. Tüm anlatım: [runs/2026-12-19-memory-arms_TR.md](runs/2026-12-19-memory-arms_TR.md).

| kol | dışarıda tutulan KL | ppl | top-1 | token/s | zirve VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 19 Aralık koşusu (tablo L1'de) | 1.854 | 52.9 | 0.488 | 12.403 | |
| tablo L1'de | 1.854 | 52.9 | 0.488 | 12.678 | 3.00 GiB |
| tablosuz | **2.687** | 111.6 | 0.412 | 16.147 | 0.96 GiB |
| tablo + kasa, her 250 adımda yeniden dengeleme | 1.855 (4.5.0'da 1.844) | 53.3 | 0.486 | 11.893 | 3.07 GiB (4.5.0'da 4.24) |
| tablonun %25'i VRAM, %26'sı RAM, %49'u disk | 1.854 | 52.9 | 0.488 | 12.563 | **1.49 GiB** |

**Gösterdiği:** hasadının okuduğu metinde sonucun çoğu tablodan geliyor (tablosuz KL 2.69, tabloyla 1.85; bulgu 16 ikisini ayırıyor). VRAM, RAM ve diske yayılmış bir tablo, VRAM'deki tabloyla bit bit aynı eğitiliyor; hız %1 düşük, zirve VRAM yarı yarıya. Disk dosyası sayfa önbelleğinden okundu, yani soğuk disk ölçülmedi. Tablonun yanındaki kasa 2.000 adımda ölçülebilir bir şey katmadı ve hızın %6'sına mal oldu; yeniden dengeleme ona 10.700 durumunun kullandığının yaklaşık on iki katı bayt verdi. Koşu, `resize`'ın tablonun L1'inden iki kopya tuttuğunu buldu; bu, kasa kolunun zirve VRAM'ini 4.24 GiB'a çıkardı. 4.5.1 bunu düzeltiyor.

## 13. Kendini yerleştiren bellek, öğretmenler arası tablolar, çıkarım sırasında okuma (4.6.0, 22 Aralık 2026)

Ayrıntılı anlatım: [runs/2026-12-22-autopilot-translation-reading_TR.md](runs/2026-12-22-autopilot-translation-reading_TR.md). Bulgu 11 ile aynı öğretmen geçişi ve öğrenci.

- **Pay olarak bütçeler.** Hiç bellek bayrağı olmadan L1 kartı izledi ve iki adımdan sonra 8,4M satırın tamamını aldı; `--vram 30% --ram 0.52G` ile tutulduğunda satırların %49'unu aldı, aramaların %98,5'ini VRAM'den karşıladı ve 2.27 GiB'da tepe yaptı. İkisi de VRAM'deki tabloyla bit bit aynı eğitiyor (KL 1.8536); 12.678'e karşı 12.483 ve 12.110 token/s.
- **Öğretmenler arası tablolar.** İki tablonun da doldurduğu satırlar üzerinde uydurulan afin bir dönüşümle (held-out R² 0.75) çevrilen bir Qwen3.5-2B hasadını, 0.8B öğrenci yeniden eğitilmeden KL 2.19 ile okuyor; tablosuz 2.69, kendi tablosuyla 1.85: tablo kazancının %60'ı. Çevrilmeden 8.50. İki hasat da puanlanan kuyruğu okumuştu (bulgu 16), yani bu, öğretmenler arasında taşınan bir belleği ölçüyor.
- **Çıkarım sırasında okuma.** Ağırlıklar donukken 4.096 held-out tokenın tek okuması NLL'lerini 4.28'den 3.47'ye, üç okuma 2.76'ya indiriyor; okunmayan held-out metin 4.25'ten 4.21'e gidiyor. Tablo bu metni, hasat edilirken zaten okumuştu; bulgu 16, okumayı okumamış tablolarda ölçüyor.
- Önceden getirme hattındaki bir yan stream yarışı, başka bir süreç kartı yüklerken 4 test koşusunun 3'ünü durdurdu; düzeltildi.

## 14. Bir disk bütçesi ve RAM'den büyük bir tablo (4.8.0, 23 Aralık 2026)

`examples/advanced/benchmark_knowledge.py`, CPU'da 4 iş parçacığıyla, adım başına Zipf dağılımlı 8,192 adres; zamanlamadan önce her satır yazılıyor.

- 63 GB'lık bir makinede 300M satırlık, 77.3 GiB'lık bir tablo, dosyaları sayfa önbelleğinin dışındayken bir adımın aramalarını 91.2 ms'de karşılıyor; sayfa önbelleğindeki 1 GiB'lık bir tablo için bu 4.44 ms. 20 ms'lik hesabın arkasında önden getirme bunun %57'sini saklıyor: adım başına 49.2 ms, karşısında 22.97 ms.
- `plan_memory(disk=)` diski VRAM ve RAM gibi bir bütçe yapıyor, `TierBudget(l3_bytes=)` de bir kasanın disk katmanını en az işe yarayan kayıtlarının üzerine yazarak sınırlıyor.

## 15. Seyrek bir çekirdek (4.9.0, 23 Aralık 2026)

Ayrıntılı anlatım: [runs/2026-12-23-sparse-core_TR.md](runs/2026-12-23-sparse-core_TR.md). CPU'da MNIST.

- 794 nöron, sinapslarının sekizde birine kadar doğruluğunu koruyor (−0.46 puan, iki tohum arasındaki farktan az); on altıda birde sabit bir maske 2.9 puan kaybettiriyor.
- Eşit sinaps bütçesinde, görevin nöron sıkıntısı çektiği yerde daha geniş ve seyrek bir çekirdek kazanıyor. 20 bin görüntülük 14×14 MNIST'te 206 yoğun nöronun ~42 bin sinapsı %92.64'e ulaşıyor; 412 nörona yayılınca %94.24'e, 824 nörona yayılınca %94.65'e, 4 tohumun hepsinde daha iyi. 3 bin görüntülük 28×28'de aynı takas nötr.
- Adım yoğun bir matris çarpımı olarak kalıyor, bu yüzden %6.25'te 4N nöron FLOP'larının 16 katına mal oluyor.

## 16. Tablo ne biliyor (4.10.0, 23 Aralık 2026)

Ayrıntılı anlatım: [runs/2026-12-23-table-knowledge_TR.md](runs/2026-12-23-table-knowledge_TR.md). 19 Aralık öğretmen geçişi ve öğrencisi, her kol için bir tablo; dışarıda tutulan kuyruğun tamamı üzerinde ölçülüyor.

- Bulgu 11'deki 1.86 KL'nin arkasındaki hasat, dışarıda tutulan kuyruğu okumuştu. Kuyruğun katkısı olmadan 3.65 veriyor; bu tablosuzdan (2.74) kötü. Okuduğu her satırı öğretmenin tam o yerde yazdığı bir metinde eğitilen öğrenci satırlara güvenmeyi öğreniyor; kuyruğun bağlamlarının %59'u ise başka bağlamların yazdığı satırları okuyor: orada NLL 6.81, tablosuz 5.23.
- Okumadığı metinde tablo küçük bir n-gram modeli. Sıfırdan eğitilen satırlar 2.62 ile en iyi kol; en az 4 kez yazılmış satırlar 2.65, başka metnin hasadı 2.70 veriyor.
- Okuduğu metinde tablo bir bellek: 1.86; NLL kazancının %73'ü eğitim metninin hiç görmediği bağlamlarda.
- Çıkarım sırasında okuma, metni hiç okumamış bir tabloda da çalışıyor: sıfırdan eğitilen satırlarla 4.096 held-out tokenın tek okuması NLL'lerini 4.95'ten 3.08'e, üç okuma 2.01'e indiriyor; okunmayan held-out metin 4.8'de kalıyor. Hasadı metni okumuş bir tablo onu daha yavaş öğreniyor (bulgu 13: 4.28'den 3.47'ye).
- `--mode teach` değerlendirilen kuyruğu hasadın dışında tutuyor ve satırları sıfırdan başlatıyor; `--harvest true` öğretmenin okuduğu külliyatın belleğini tutuyor.

## 17. Okuyarak hatırlama (4.10.0, 23 Aralık 2026)

`read_tokens` bir metni, bir çekirdeği saran belleğe öğretmensiz okuyor; adımlı bir kasa da her tokende okuyup yazıyor. CPU'da [`convergence_reading_recall.py`](../examples/advanced/convergence_reading_recall.py) içinde 44.672 parametreli bir öğrenci, ağırlıkları donukken, ağırlıklarının hiç tanımadığı 64 kişinin biyografilerini okuyor. Sonra her bilgi üç biçimde soruluyor (şans 0.10, tohumlar 42 / 123):

| belleğe okunan | okunan cümle | başka bir kalıp | bir soru |
| :--- | ---: | ---: | ---: |
| hiçbir şey | 0.104 / 0.098 | 0.082 / 0.090 | 0.098 / 0.096 |
| tablo | 0.594 / 0.592 | 0.275 / 0.166 | 0.330 / 0.225 |
| kasa | 0.096 / 0.109 | 0.082 / 0.082 | 0.096 / 0.113 |
| ikisi | 0.674 / 0.650 | 0.307 / 0.188 | 0.340 / 0.223 |

**Gösterdiği:** bir metnin tabloya bıraktığı bilgiye başka sözcüklerle de ulaşılabiliyor; bunu kişinin adının adreslediği satır sağlıyor ve ağırlıkların yalnızca onu okumayı öğrenmesi gerekti. Duruma göre bulunan kasa tek başına şansta kalıyor, çünkü bir sorunun durumları biyografininkilere benzemiyor.

## 18. Damıtmada token başına adım (23 Aralık 2026)

Tam anlatım: [runs/2026-12-23-steps-per-token_TR.md](runs/2026-12-23-steps-per-token_TR.md). 19 Aralık'ın tablosuz öğrencisi dört `think_gap` değerinde, her biri 2.000 adım; yani her derinlik aynı 4.096.000 tokenı görüyor.

- En iyi derinlik token başına bir fazladan adım: dışarıda tutulan KL 2.74; hiç fazladan adım olmadan 3.78, üç adımla 3.42.
- Derin açılımlar yalnızca daha yavaş değil, eğitilmesi de daha zor: üç fazladan adımla kayıp 700 adım yerinde sayıp ancak sonra düşüyor, yedi adımla kayıp sıçraması freni beslendiği halde 250. adımdan sonra ıraksıyor.
- Adımları token başına dağıtan bir kural, eğitilebilen derin açılımları beklemek zorunda.

## 19. Duruma bağlı tablo okuması (23 Aralık 2026)

Tam anlatım: [runs/2026-12-23-state-gate_TR.md](runs/2026-12-23-state-gate_TR.md). Çekirdeğin durumu, birden başlayan bir kapı üzerinden, bir tokenın okuduğu her satırı ölçekliyor.

- Kapı, hasat edilmiş bir tabloda dışarıda tutulan KL'de 0.08 nat değerinde (başka metnin hasadında 2.70'ten 2.62'ye, eğitim metninin hasadında 3.65'ten 3.58'e), sıfırdan eğitilen satırlarda ise hiçbir şey kazandırmıyor (2.62); en iyi tablo hâlâ bu.
- Eğitim metni hasadının zararını geri almıyor: öğrenci eğitilirken kısması gereken bir satırla hiç karşılaşmıyor.
- Kapı kütüphanenin dışında kalıyor.

## 20. Üretim sırasında satır tahmini (4.11.0, 23 Aralık 2026)

Tam anlatım: [runs/2026-12-23-generation-prefetch_TR.md](runs/2026-12-23-generation-prefetch_TR.md). Üretim bir tokenın satırlarını ancak o token örneklenince bilir; bir iş parçacığı her ileri geçiş sırasında en olası dört sonraki tokenın satırlarını topluyor.

- Tablo soğuk bir NVMe diskteyken CPU'da tahminler satır bekleyişinin %16-43'ünü gizliyor ve hash ile defter tutmada aşağı yukarı aynı kadarına mal oluyor: üç eşli koşuda token başına −0.45 ile +0.61 ms.
- Üretimin okuduğu satırları saymak, tahminlerin kazandırdığından fazlasına mal oluyordu; üretim artık onları saymadan okuyor, token başına 0.8-1.4 ms daha hızlı.
- Tahmin kütüphanenin dışında kalıyor.

## 21. Çekirdeğe karşı tablo (23 Aralık 2026)

Tam anlatım: [runs/2026-12-23-core-table-budget_TR.md](runs/2026-12-23-core-table-budget_TR.md). 19 Aralık öğrencisi 2.000 adımda (4.096.000 token); çekirdeği 768 ile 4.096 nöron arasında, tablosu yoktan sıfırdan eğitilen 8M satıra kadar.

- Bu kadar tokenda bellek tabloya ait: 1.024 nörondan büyük her çekirdek daha kötü yaptı (dışarıda tutulan KL 2.048'de 2.86, 4.096'da 3.03; 2.74'e karşı) ve her tablo yardım etti.
- Satırlar 8M'de tükenmedi: 128K'dan 1M'ye her ikiye katlama 0.009 nat, 1M'den 8M'ye 0.020 kazandırdı. İlk 32.5 MiB 0.036 değerinde.
- Tablo 2.048 nöronluk bir çekirdeğe 1.024 nöronluğa göre daha çok yardım ediyor (0.13'e karşı 0.19), ama onun yetişmesine yetmiyor (2.62'ye karşı 2.67).

## 22. Daha büyük bir öğretmen (23 Aralık 2026)

Tam anlatım: [runs/2026-12-23-bigger-teacher_TR.md](runs/2026-12-23-bigger-teacher_TR.md). 19 Aralık öğrencisi 0.8B yerine Qwen3.5-2B'den öğreniyor; her model dışarıda tutulan metin üzerinde, öğretmenin bütün sözlüğü üzerinden bit/baytla ölçülüyor (4.12.0).

- 2B metni 0.85, 0.8B 0.93 bit/baytla okuyor. Öğrencileri tablosuz 1.845 ve 1.849, sıfırdan eğitilen 8M satırla 1.812 ve 1.806 bit/baytla okuyor: 4M tokenda büyük öğretmen 18M parametrelik bir öğrenciye fazladan bir şey öğretmiyor.
- En iyi öğrencinin 5.32 natının 0.60'ı, 16.384 kimlikli sözlüğünün düşürdüğü tokenlar.

## 23. Çevirmenin üstünde bir artık ağ (4.13.0, 23 Aralık 2026)

Tam anlatım: [runs/2026-12-23-residual-translator_TR.md](runs/2026-12-23-residual-translator_TR.md). 22 Aralık'ın 2B hasadı `between` ile 0.8B hasadının tabanına taşınıyor; afin dönüşümün üstüne, onun bıraktığına uydurulmuş 1.024 GELU birimlik bir ağ var; 19 Aralık öğrencisi kuyruğun tamamında okuyor.

- Dönüşüm çoğunlukla afin: 65K'dan 1M çifte dışarıda tutulan R² 0.78, ağla 0.85-0.86. Öğrenci çevrilmiş tabloyu 2.15 yerine KL 2.06'da okuyor; 0.8B hasadının tablosuza göre verdiğinin %79'u, %69'a karşı. `between` ağı yalnız ayrılmış onda birde afin dönüşümü geçtiğinde tutuyor.
- Başka bir tabanda bırakılmış hasat boş bir tablodan kötü (6.93'e karşı KL 8.14).

## 24. Beş kat metin (23 Aralık 2026)

Tam anlatım: [runs/2026-12-23-scale-20m_TR.md](runs/2026-12-23-scale-20m_TR.md). Qwen3.5-0.8B'den wikisent2'nin rastgele bir örneğinin 20M tokenı, 19 Aralık öğrenci biçimi, her kolda tek değişken, derlenmiş 10.000 adım (yaklaşık bir geçiş).

- Sıfırdan eğitilen satırlar hâlâ en çok karşılık veriyor: tablosuz 1.247'ye karşı dışarıda tutulan KL 1.078; fark 2.500 adımdaki 0.157'den 10.000'de 0.169'a korundu (bayt başına 0.06 bit).
- 2.048 nöronluk çekirdek 1.024'lüğe yaklaşıyor ve geçmedi (1.247'ye karşı 1.266; 2.500 adımda 0.134 gerideydi).
- Eğitim metninin hasadı hâlâ zarar veriyor: 4M tokendaki 0.91'e karşı 0.13; token başına üç ek adım hâlâ 0.31 kaybediyor.

## Açık sorular

- Eğitim metninin hasadı öğrenciye satırlara güvenmeyi öğretiyor; oysa yeni metinde o satırları başka bağlamlar yazmış. Kat dışı (out-of-fold) bir hasat belleğini zararsız korur mu, okumadığı metinde bir hasat hangi külliyat boyutundan itibaren sıfırdan eğitilen satırları geçer?
- CPU'da soğuk diskten okunan, RAM'den büyük bir tablo aramalarda sayfa önbelleğindekinin 20 katına mal oluyor, önden getirme de bunun yarısından fazlasını 20 ms'lik hesabın arkasına saklıyor. Adımı daha kısa olan bir GPU koşusuna maliyeti ne, paralel disk okumaları bunu düşürür mü?
- Kalite ve hız derlem boyutuyla nasıl ölçekleniyor? 20M tokenda 1.024 nöronluk çekirdek 2.048'liğin hâlâ daralan bir farkla önünde, en çok sıfırdan eğitilen satırlar karşılık veriyor ve token başına üç ek adım hâlâ kaybediyor. Büyük çekirdek nerede geçiyor, derin açılımları eğitilebilir kılan ne?
- 2.5 kat büyük bir öğretmen metni 0.08 bit/bayt daha iyi okuyor ve 4M tokenda 18M'lik bir öğrenciye fazladan bir şey öğretmiyor; çevrilmiş tablosu da derlem NLL'sini kıpırdatmadı. Öğrenci büyüyünce ya da daha çok okuyunca karşılığını verir mi?
- Eşit parametre bütçesinde, nöron sıkıntısı olan yerde daha geniş ve seyrek bir çekirdek kazanıyor. Bu rekor yapılandırmalarında, ölçekte ve %10'un altında hareketli bir maskeyle (budayıp yeniden büyüterek) geçerli mi?
- Okumak, küçük bir öğrencinin sentetik bir dünya hakkında başka sözcüklerle cevap vermesini sağlıyor. Damıtılmış bir öğrencinin gerçek metin hakkında cevap vermesini sağlıyor mu?
- Tablonun yanındaki kasa 2.000 adımlık damıtmada bir şey katmadı. Daha uzun koşularda ya da önceki bağlamın tekrar ettiği metinde katıyor mu? Ortak bütçedeki tabanı her katmanın bir payı yerine tuttuğu şeye göre mi belirlenmeli?
