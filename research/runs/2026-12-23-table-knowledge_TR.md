# Bilgi tablosu ne biliyor

[English](2026-12-23-table-knowledge.md) | **Türkçe**

23 Aralık 2026 · OdyssNet 4.10.0 · [betikler ve ölçüm sonuçları](2026-12-23-table-knowledge/)

## Bu koşu neden yapıldı

İlk LLM koşusunda bilgi tablosu dışarıda tutulan KL'yi 2.74'ten 1.86'ya indirmişti. Açık soru, bunun öğretmenin bilgisi mi yoksa n-gram istatistikleri mi olduğuydu. Soruyu yanıtlarken hasadın dışarıda tutulan metni okuduğu ortaya çıktı. `--mode teach`, öğretmenin durumlarını kuyruk da dahil bütün külliyat üzerinden tabloya katlamıştı. Yani kuyruk öğrencinin eğitiminden dışarıda tutulmuştu, tablosundan değil.

## Düzen

19 Aralık öğretmen geçişi: 4.194.304 wikisent2 tokenı üzerinde Qwen3.5-0.8B; son 262.144 token dışarıda tutulan kuyruk. Her kol aynı 18M parametreli öğrenciyi farklı bir tablodan 2.000 adım eğitiyor (batch 32 × 64). Tabloların her biri 64 boyutlu 8M satır ve 2 ve 3 dereceleriyle, 2 başlıkla adresleniyor; yani token başına 4 satır. Satırlar dondurulmadıkça koşunun 0.05'lik `table_lr`'ıyla eğitilmeye devam ediyor. Her sayı, eğiticinin kuyruğun tamamı üzerindeki dışarıda tutulan değerlendirmesi. Bu ölçüyle 19 Aralık tablosu 1.863 veriyor; 19 Aralık'ta yayımlanan 1.854, 32.768 tokenlık son bir değerlendirmeden gelmişti.

Tablolar:

- **bütün külliyat**: 19 Aralık hasadı.
- **eğitim bölümü**: aynı hasat, kuyruksuz. Kuyruk, 19 Aralık geçişinin çalıştığı şekliyle öğretmenden yeniden geçirildi; top-1'i önbellekteki geçişle her konumda örtüşüyor. Sonra kuyruğun 586.592 satıra yaptığı 1.048.576 güncelleme çıkarıldı.
- **en az 4 kez yazılmış**: eğitim bölümünden, 4'ten az kez yazılan her satır boşaltılmış hali. Bu, dolu 4.062.575 satırdan güncellemelerin %68'ini tutan 555.127'sini bırakıyor.
- **karıştırılmış**: eğitim bölümünün dolu satırları kendi aralarında yer değiştirmiş.
- **sonraki token sayımları**: her satır, ardından gelen tokenın öğretmendeki çıkış gömmesinin beyazlatılmış ortalaması; eğitim bölümü üzerinden ya da bütün külliyat üzerinden.
- **sıfır**: her satır boş, yalnızca öğrencinin gradyanıyla eğitiliyor.
- **başka metin**: öğretmen, külliyattan sonraki satırlardan sabit rastgele bir örneklem olan başka 4.194.304 wikisent2 tokenı üzerinde, koşunun projektöründen geçirilmiş. Bir kol bu satırları eğitiyor, bir kol donuk tutuyor.
- **eğitim bölümü + başka metin**: iki hasat, sayımla ağırlıklı birleştirilmiş.

## Sonuçlar

| tablo | KL | NLL | top-1 |
| :--- | ---: | ---: | ---: |
| yok | 2.743 | 4.845 | 0.397 |
| bütün külliyatın hasadı (19 Aralık) | 1.863 | 4.061 | 0.478 |
| eğitim bölümünün hasadı | **3.652** | 5.718 | 0.309 |
| aynısı, en az 4 kez yazılmış | 2.647 | 4.764 | 0.400 |
| aynısı, karıştırılmış | 2.974 | 5.042 | 0.377 |
| sonraki token sayımları, bütün külliyat | 2.175 | 2.917 | 0.485 |
| sonraki token sayımları, eğitim bölümü | 3.319 | 5.363 | 0.337 |
| sıfır | **2.618** | 4.720 | 0.417 |
| başka metnin hasadı | 2.699 | 4.802 | 0.401 |
| aynısı, donuk | 2.708 | 4.806 | 0.395 |
| eğitim bölümü + başka metin | 3.310 | 5.390 | 0.331 |

Bir kuyruk konumunun eğitim bölümüne göre durumuna göre NLL: 4-gramı (üç token bağlam ve sonraki token) orada geçiyor mu, bağlamı geçiyor mu.

| tablo | 4-gram görülmüş (%22) | bağlam görülmüş, 4-gram yeni (%19) | bağlam yeni (%59) |
| :--- | ---: | ---: | ---: |
| yok | 2.02 | 6.95 | 5.23 |
| bütün külliyat | 1.49 | 6.47 | 4.26 |
| eğitim bölümü | 1.63 | 7.04 | 6.81 |
| aynısı, en az 4 kez yazılmış | 1.68 | 6.73 | 5.29 |
| sıfır | 1.74 | 6.85 | 5.15 |
| başka metin | 1.74 | 6.79 | 5.31 |

`probe.json`, her kolu bu kovalara ve sonraki tokenın sıklık sırasına göre, NLL'nin yanında KL için de veriyor.

## Gösterdiği

**Yayımlanan kazanç, hasadın kuyruğu okumasından geliyor.** Kuyruğun katkısı çıkarılınca aynı hasat KL'yi 2.74'ten 3.65'e çıkarıyor; bu tablosuzdan kötü. Sonraki token sayımları da aynısını yapıyor: bütün külliyat üzerinden 2.18, eğitim bölümü üzerinden 3.32.

**Eğitim metninin hasadı öğrenciye satırlara güvenmeyi öğretiyor.** Eğitim boyunca öğrencinin karşılaştığı her bağlamın, öğretmenin tam o yerde yazdığı bir satırı var. Kuyrukta konumların %59'unun bağlamı eğitim bölümünde hiç yok ve satırlarını aynı hash'i paylaşan başka bağlamlar yazmış. Orada hasat tablosuza göre 1.58 nat kaybettiriyor (5.23'e karşı 6.81). 4-gramı görülmüş %22'de 0.39 kazandırıyor (2.02'ye karşı 1.63). Hiç örtüşmemiş satırlar daha az güven öğretiyor; karıştırılmış satırlar daha az zarar veriyor (2.97). 4'ten az kez yazılan satırları boşaltmak zararın çoğunu kaldırıyor (2.65), başka metni hasat etmek de öyle (2.70). İkisinde de bir satır, öğrencinin onu okuduğu yerde nadiren öğretmenin tam o yerdeki durumu.

**Okumadığı metinde tablo küçük bir n-gram modeli.** Sıfırdan eğitilen satırlar en iyisi: tablosuzdan 0.125 aşağıda, kazanç her kovaya yayılmış. Başka metnin donuk bir hasadı 0.035 değerinde.

**Okuduğu metinde tablo bir bellek.** Bütün külliyatın hasadı kuyruğun KL'sini 2.74'ten 1.86'ya indiriyor ve NLL kazancının %73'ü, eğitim bölümünün hiç görmediği bağlamlarda (5.23'e karşı 4.26). Sonraki tokenın kimliği tek başına kuyruğu NLL 2.92'ye getiriyor, çünkü yalnızca kuyruğun yazdığı bir satır, orada ardından gelen tokenı tutuyor.

## Metni hiç okumamış bir tabloda okuma

Öğretmensiz ve ağırlıklar donukken `distiller.read`: kuyruktan 4.096 tokenlık bir A bölümü üç kez okunuyor, her okumadan sonra puanlanıyor; karşısında hiç okunmayan başka bir B bölümü. A / B üzerindeki NLL:

| A'nın okunma sayısı | sıfır | en az 4 kez yazılmış | başka metin | eğitim bölümü |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 4.948 / 4.824 | 4.941 / 4.857 | 4.977 / 4.885 | 5.991 / 5.831 |
| 1 | **3.080** / 4.774 | 3.764 / 4.820 | 4.277 / 4.842 | 4.433 / 5.756 |
| 2 | 2.391 / 4.792 | 3.258 / 4.820 | 3.925 / 4.831 | 3.732 / 5.750 |
| 3 | **2.012** / 4.806 | 2.926 / 4.825 | 3.674 / 4.827 | 3.263 / 5.751 |

Sıfırdan eğitilen satırlar bir metni en hızlı öğreniyor: tek okuma ondan 1.87 nat götürüyor. Hasat edilirken iki bölümü de okumuş olan 19 Aralık tablosunda bu 0.81'di (4.282'den 3.473'e). Okunmayan metin her kolda yerinde kalıyor.

## Ne değişiyor

`run_teacher(harvest_tokens=)`, öğretmenin tahminlerini hepsinde önbelleğe alırken yalnızca ilk o kadar tokenı hasat ediyor, `--mode teach` de `Distiller`'ın değerlendirdiği kuyruğu tablonun dışında tutuyor. Eğitim metninin hasadı yeni metne zarar verdiğinden `--mode teach` artık tablonun satırlarını sıfırdan başlatıyor. `--harvest true`, öğretmenin okuduğu külliyatın belleğini tutuyor; bu, o külliyat hakkında sorgulanacak bir tabloya uygun.

## Henüz bilinmeyen

- Öğrencinin yalnızca kat dışı (out-of-fold) karşılaştığı bir hasat, yani her konumun başka metnin yazdığı satırları okuması, belleği korurken zararı kaldırır mı?
- Çekirdeğin durumuna bağlı bir kapı, bağlamın yeni olduğu yerde bir satırı geri plana atmayı öğrenir mi? Eğitim bölümünün hasadıyla eğitilen bir kapı öğrenemez, çünkü orada her satır örtüşüyor.
- Hangi külliyat boyutunda en az 4 kez yazılmış satırlar yeni metnin yeterince büyük kısmını kapsayıp sıfırdan eğitilen satırları geçer?

## Yeniden üretmek

Depo kökünden, 19 Aralık koşusu `tmp/gpurun/qwen2`'de ve hasadı el değmeden `tmp/gpurun/qwen2_table_pristine`'e kopyalanmışken:

```bash
D=research/runs/2026-12-23-table-knowledge
python $D/tail.py                    # kuyruğun hasada katkısı (GPU, 42 s)
python $D/build.py htrain            # eğitim bölümü ve karıştırılmış hali
python $D/build.py ngram             # sonraki token sayımları
python $D/build.py zero
python $D/build.py floor             # en az 4 kez yazılmış
python $D/other.py && python $D/merge.py
cd examples/advanced                 # her tablo için bir kol, 19 Aralık ayarlarıyla
python experiment_distill.py --mode train --run ../../tmp/gpurun/qwen2 --steps 2000 \
    --eval-every 500 --table-from ../../tmp/knowledge/tables/Z --out ../../tmp/knowledge/arm_Z
cd ../.. && python $D/probe.py tmp/knowledge/arm_Z && python $D/table.py
python $D/read_probe.py tmp/knowledge/arm_Z   # okuma, kolun tablosunun bir kopyasında
```

Donuk kol, `manifest.json`'unda `"lr": 0.0` olan başka metin tablosu. Tablosuz kol, 19 Aralık bellek kollarının `--table off`'u.
