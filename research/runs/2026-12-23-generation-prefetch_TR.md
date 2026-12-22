# Üretim sırasında sonraki tokenın satırlarını tahmin etmek

[English](2026-12-23-generation-prefetch.md) | **Türkçe**

23 Aralık 2026 · OdyssNet 4.8.0 ve [`prefetch.patch`](2026-12-23-generation-prefetch/prefetch.patch)

## Bu koşu neden yapıldı

Eğitimde bir parçanın tablo satırları parça koşmadan önce bilinir, bu yüzden bir önceki parçanın hesabı sırasında diskten akarlar. Üretim ise bir tokenın satırlarını ancak o token örneklendiğinde bilir; tablo diskteyken her token satırlarını bekler. Sonraki tokenı tahmin etmek, onun satırlarının şimdiki tokenın ileri geçişi sırasında yüklenmesini sağlardı.

## Düzen

Her örneklenen tokendan sonra bir iş parçacığı, öğretmen önbelleğinde onu en sık izleyen dört tokenı hash'ler (önbellekten bir kez sayılan bir bigram tablosu) ve öğrenci şimdiki tokenı okurken onların satırlarını toplar. Sonraki token bu dördünden biriyse toplanan satırları alır; diğer tahminler iptal edilir. Tahmin edilen bir yığın, taze bir toplamanın alacağı adreslerin aynısını taşır, bu yüzden üretim değişmez: bir test, açgözlü ve örneklemeli üretimde her adımın logit'lerini RAM'de tutulan aynı tabloya karşı karşılaştırıyor.

Öğrenci, [4.6.0 koşularının](2026-12-22-autopilot-translation-reading_TR.md) E kolu: 19 Aralık öğretmen geçişinde 2.000 adım; eğitilmiş 8M satırlık tablosunun tamamı disk katmanında. 16 dışarıda tutulan istem × 96 token, CPU (4 iş parçacığı) ve NVMe. "Soğuk", her koldan önce tablo dosyalarını sayfa önbelleğinden düşürür; kollar istem başına eşlenir.

| örnekleme | ms/token, satırlar sayılarak | ms/token, sayılmadan | 4 tahmin | sonraki token tahminler arasında |
| :--- | ---: | ---: | ---: | ---: |
| açgözlü | 4.88 | 4.09 | 4.06 | %75.9 |
| T 0.8, top-k 40 | 6.78 | 5.51 | 6.12 | %58.6 |
| T 1.0 | 6.23 | 4.85 | 4.85 | %33.9 |

Üç eşli koşu boyunca dört tahmin, token başına süreyi −0.45 ile +0.61 ms arasında oynattı. Dosyalar sayfa önbelleğindeyken token başına 0.09-0.18 ms'ye mal oldular. Bigram tahminleri, öğrencinin örneklenen metnini, tablonun bazına eşlenmiş öğretmen LM kafasından daha iyi öngördü (top-4 %61.2'ye karşı %56.3, top-8 %71.0'a karşı %67.7).

## Gösterdiği

Tahminler satır bekleyişinin %16-43'ünü gizliyor ve gizledikleri kadarına mal oluyor. Her tahmin bir hash çağrısı (yaklaşık 0.2 ms) ve tablonun işçi iş parçacığında bir toplamanın defter tutmasını ödüyor; ikisi de ileri geçiş koşarken Python'un GIL'ini tutuyor. Soğuk bir satır ise bellek eşlemli dosyada bir sayfa hatası olarak yaklaşık 0.23 ms tutuyor ve paralel iş parçacıkları bunu hızlandırmadı. Üretimin okuduğu satırları saymak, herhangi bir tahminin kazandırdığından fazlasına mal oluyordu: saymamak token başına 0.8-1.4 ms kazandırdı.

## Ne değişiyor

`Distiller.generate` satırları, `evaluate()` gibi, saymadan okuyor (4.11.0). Tahmin dışarıda kalıyor; 4.8.0'a karşı yaması bu kaydın yanında duruyor.

## Henüz bilinmeyen

GPU ve sabit disk ölçülmedi. Daha büyük maliyetler başka yerde: soğuk satır başına sayfa hatası ve hasher'ın çağrı başına sabit maliyeti; ikisi birlikte bir CPU tokenının yaklaşık üçte biri.
