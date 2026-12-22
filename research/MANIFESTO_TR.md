# OdyssNet Manifestosu

[English](MANIFESTO.md) | **Türkçe**

## Neden buradayız

Bugün yapay zekâ büyük veri merkezlerinde duruyor ve tek bir yanlış varsayıma dayanıyor: daha fazla bilmek için bütün modeli büyütmek gerekir. Bilgi ve akıl yürütme aynı ağırlıkların içine gömülü. Bir model yeni bir şey öğrenmek için yeniden eğitilmek zorunda. Bir sohbet bittiğinde, o sohbette öğrenilen her şey kayboluyor.

Biz bunun bir doğa yasası olduğunu düşünmüyoruz, bir tasarım tercihi olduğunu düşünüyoruz. Beyin böyle çalışmıyor. Katman katman düşünmüyor. Sinyaller her yöne akıyor, aynı nöronlar zaman içinde tekrar tekrar kullanılıyor, yaşanan her şey bir iz bırakıyor.

OdyssNet bu inançtan doğdu.

## Vizyon

**Akıl yürütmesi ve bilgisi birbirinden ayrı, ev donanımında çalışan, yaşadıkça öğrenen ve ölçeği bir insan beyninden bir gezegene kadar uzanan beyin benzeri bir zekâ.**

- **Akıl yürüten küçük bir çekirdek.** Tek bir N×N matris. Derinliğini katmanlardan değil zamandan alıyor. Daha zor bir soruda daha fazla parametreyle değil, daha uzun düşünerek cevap veriyor.
- **Çekirdeğin dışında yaşayan bilgi.** Bilgi tabloları bir ansiklopedi gibi çalışıyor: son birkaç token'dan adresleniyor ve gerekmeden önce getirilebiliyor. StateVault bir hafıza gibi çalışıyor: "buna benzer bir an" olarak bulunuyor. İkisi de kaydedilebiliyor, taşınabiliyor, birleştirilebiliyor ve büyüyebiliyor. Bunun için akıl yürüten parçanın yeniden eğitilmesi gerekmiyor.
- **Makineyi sonuna kadar kullanan bir bellek hiyerarşisi:** VRAM → RAM → disk → ağ. Kullanıcı "bütün VRAM'imi, RAM'imin yarısını, diskimden 100 GB'ı kullan" diyebiliyor ve sistem bunu kendisi yapıyor. Sıcak bilgi kartta duruyor, soğuk bilgi diskte bekliyor. Bir sonraki adımın neye ihtiyaç duyacağı önceden tahmin edilip arka planda yukarı çekiliyor.

## Misyon

**Beyin benzeri bir ağı kurmak, eğitmek ve çalıştırmak için kullanılabilir, açık ve dürüst bir kütüphane.**

| kime | ne |
|---|---|
| Yeni başlayana | Tek bir satır, tek bir bayrak. Optimizer kendi adım boyunu kendisi seçiyor, bellek kendini kendisi yerleştiriyor. Örnekler CPU'da da çalışıyor. |
| Uzmana | Her mekanizmanın bir anahtarı, bir kancası, bir alt seviye API'si var. Ama yalnızca bir uzmanın gerçekten çevireceği anahtarlar. Bir soruyu cevaplamak için açılan araştırma anahtarları, soru cevaplanınca kaldırılıyor. |
| Herkese | MIT lisansı. Her iddianın onu yeniden üreten bir betiği var. Ölçülmeyen şey "ölçülmedi" diye yazılıyor. |

Büyük bir modeli, örneğin 70 milyar parametreli bir LLM'i, bir kez okutup bilgisini tablolara aktarmak ve onları okumayı öğrenmiş küçük bir çekirdeği evdeki bir kartta çalıştırmak. Kullanıcı darboğazları hiç düşünmek zorunda kalmamalı. Misyonumuz bunu mümkün kılmak.

## Felsefe

1. **Uzay yerine zaman.** Derinlik katman yığarak değil, aynı çekirdek üzerinde daha fazla düşünme adımıyla geliyor.
2. **Kaos bastırılmıyor, eğitilebilir hale getiriliyor.** Çekirdek kaotik dinamiklerin kıyısında çalışıyor. Her adımdaki normalizasyon, kapılar ve ChaosGrad onu öldürmeden eğitilebilir tutuyor. Erken eğitimde ağın bir rejime "oturması" bir doğa evresi, kaçınılması gereken bir kusur değil.
3. **Ölçüt parametre başına yetenek.** Daha hızlı eğitim güzel bir şey ama hedef değil. Aynı parametre bütçesiyle daha önce kırılamayan bir duvarı kırmak, hızdan daha değerli.
4. **Her mekanizma hiçbir şey yapmayarak başlıyor.** Dikkat, plastisite, bilgi kanalı ve kasa köprüleri ilk anda sıfır. Birini açmak, eğitim aksini söyleyene kadar hiçbir şeyi değiştirmiyor. Böylece her özellik kendi kesin ablasyonu oluyor.
5. **Akıl yürütme çekirdekte, bilgi durumlarda.** Bilen parça büyüyebilmeli, diske inebilmeli, başka bir zihne çevrilebilmeli ve paylaşılabilmeli. Bunların hiçbiri düşünen parçaya dokunmayı gerektirmemeli.
6. **Hiçbir şey boşa gitmiyor.** Okunan her metin, yapılan her sohbet, yaşanan her deneyim belleğe yazılıyor. Öğrenme, eğitim bitince durmuyor.
7. **İnanmadan önce ölçüyoruz.** Olumsuz sonuçlar saklanıyor. Hipotezler hipotez olarak, bulgular tarihleri ve onları üreten koşularla birlikte yazılıyor.

## Yaklaşım

- **Beyne yakınlaşarak güçlenmek.** Sonuçlar zayıf göründüğünde çözüm ağı katmanlı bir mimariye çevirmek değil. Biyolojik iddiayı güçlendirecek yolu arıyoruz: bölücü normalizasyon, Hebbian iz, nöromodülasyon gibi kapılar, seyreklik. Zayıf noktalarımızı da açıkça söylüyoruz: geri yayılım biyolojik değil ve W yoğun.
- **Damıtma bir köprü.** Büyük modeller bir kez okuyor. Tahminleri çekirdeği eğitiyor, gizli durumları tablolara akıyor. Sonra hizalama geliyor (SFT, DPO, GRPO), böylece sonuç yalnızca bir sonraki token'ı tahmin eden bir model değil, kullanılabilir bir asistan oluyor.
- **Zihinler arası çeviri.** Aynı dünyayı öğrenen ağlar benzer bir geometriye yakınsıyor. Aralarındaki dönüşüm çoğu zaman basit: bir döndürme, bir ölçekleme, bir kaydırma. Bilgi böylece bir öğretmenden başka bir öğrenciye, bir çekirdekten başka bir çekirdeğe taşınabilir hale geliyor.
- **Kod da bu felsefeye uyuyor.** Değişiklikler cerrahi, az kod, şişirilmiş yorum yok. Tarih yalnızca CHANGELOG'da ve `research/` klasöründe tutuluyor.

## Hayal

Evinde 8 GB'lık bir kartı olan biri, kendisinden onlarca kat büyük modellerin bildiğini bilen bir model çalıştırıyor. Model onunla birlikte her gün öğreniyor ve okuduğunu unutmuyor.

Tek bir çekirdeği paylaşan bedenler bir koloni gibi tek bir hafızayı paylaşıyor; bunu bugün küçük ölçekte gösterdik. Sonra makineler paylaşıyor: isteyen kişi, kendi kontrolünde, bilgisini ve deneyimini ağa açıyor. Tablolar ve kasalar VRAM'den RAM'e, diskten ağa, oradan web'e uzanan tek bir hiyerarşi haline geliyor. İnsanlığın bilgisi dünyaya yayılmış bir bilgi ağında duruyor, akıl yürütme her yerdeki küçük çekirdeklerde. Hiçbir sohbet, hiçbir deneyim boşa gitmiyor.

Uzun vadeli hipotezimiz şu: daha uzun düşünen bir ağ, OdyssNet-1B ölçeğinde, onlarca kat büyük modellerin akıl yürütme derinliğine ulaşabilir. Bu henüz bir hipotez ve onu ölçerek ya doğrulayacağız ya da çürüteceğiz.

## Ne değiliz

- Liderlik tablosu kovalayan bir model değiliz.
- Transformer'ın bir kopyası değiliz.
- AGI'ye ulaştığını söyleyen bir proje değiliz.
- "Bize güvenin" diyen bir proje değiliz. Her rakam bir betikle yeniden üretilebiliyor.

## Bugün neredeyiz

Parça parça bugünkü durum [README_TR.md](README_TR.md#nerede-duruyor-aralık-2026) dosyasında, arkasındaki rakamlar [FINDINGS_TR.md](FINDINGS_TR.md) dosyasında.
