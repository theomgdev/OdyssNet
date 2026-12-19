# 19 Aralık öğrencisi ne söylüyor: her aşamadan örnekler

[English](2026-12-19-samples.md) | **Türkçe**

[Koşu raporunun](2026-12-19-qwen3.5-distillation_TR.md) eşlikçisi. Oradaki sayılar 18M parametreli öğrencinin Qwen3.5-0.8B'ye ne kadar yaklaştığını söylüyor; bu sayfa bunun kulağa nasıl geldiğini gösteriyor. Aynı 13 prompt, o koşunun dört checkpoint'ine yan yana veriliyor.

**Kısaca:** her aşama akıcı İngilizce yazıyor ve hiçbiri doğru ya da konuyla ilgili değil. 4M token Wikipedia cümlesiyle damıtılmış 18M'lik bir çekirdekten beklenen sonuç bu, ama her aşamanın neyi değiştirdiğini görmenin yine de en iyi yolu. Damıtma derlemin *üslubunu* öğrendi, SFT bunu bir sohbet asistanının üslubuna taşıdı, DPO neredeyse hiçbir şeyi değiştirmedi ve GRPO ödülünü kısmen anlamlı olanı değil, hakemin sevdiğini öğrenerek yükseltti.

## Nasıl üretildi

| öğe | değer |
| :--- | :--- |
| checkpoint'ler | koşudan `student.pt` (damıtma sonrası), `aligned_sft.pt`, `aligned_dpo.pt`, `aligned_grpo.pt` |
| bilgi tablosu | damıtmanın bıraktığı tablo; SFT, DPO ve GRPO onu eğitmez (`train_table=False`) |
| örnekleme | sıcaklık 0.8, top-k 40, 40 yeni token, öğrencinin UNK'si hiç örneklenmez |
| açgözlü (greedy) | aynı promptlar, sıcaklık 0 |
| tohum | `1234 + prompt sırası`, her örnekten önce sıfırlanır; aşamalar yalnızca ağırlıklarıyla ayrılır |
| prompt düzeni | sohbet promptları `user: ...` + yeni satır + `assistant:`, yani SFT ve DPO'nun eğitildiği düz düzen |
| öğretmen NLL | Qwen3.5-0.8B'nin, prompt verildiğinde, devamın token başına ortalama negatif log-olabilirliği |
| betik, ham veri | [2026-12-19-samples.py](2026-12-19-samples.py), [2026-12-19-samples.json](2026-12-19-samples.json) (tüm aşamalar, iki mod) |

**Öğretmen NLL'ini dikkatle okuyun.** Düşük değer "öğretmenin daha tahmin edilebilir bulduğu metin" demek, "daha iyi" değil. `the city of the city of ...` gibi bir döngü 0.37 alıyor; bu sayfadaki en düşük değer.

| aşama | ortalama öğretmen NLL, örneklenmiş | ortalama öğretmen NLL, açgözlü |
| :--- | ---: | ---: |
| damıtılmış | 3.55 | 2.51 |
| SFT | 4.35 | 2.67 |
| SFT, öğretmenin sohbet şablonu | 4.24 | 1.97 |
| DPO | 4.24 | 2.32 |
| GRPO | 3.48 | 1.56 |

## Her aşama ne yaptı

**Damıtılmış.** wikisent2 gibi yazıyor: satır başına kısa, ansiklopedik bir cümle; nüfus sayımı rakamları, Karnataka'da bir köy, Danimarka'da bir şehir, film künyeleri ve *"A Democrat, he was a member of ..."*. Promptun niyetini tamamen yok sayıyor; sohbet promptu da düz prompt da aynı tür satırı alıyor. Dilbilgisi çoğunlukla yerel (birkaç kelime birbirine uyuyor), olgular uydurma.

**SFT** (ultrachat_200k, 1.000 adım). Ses hemen değişiyor. Cevaplar *"Yes, here are some examples of ..."*, *"Of course! Here are ..."* diye açılıyor; numaralı listeler, tarif satırları (*"1/2 cup of olive oil"*) geliyor ve *"Merhaba, nasılsın?"* sorusuna *"I do not have access to specific experiences ..."* diye, bir asistanın feragat üslubuyla cevap veriyor. Bir cevabın neye benzediğini öğrenmiş, cevabın ne olduğunu değil. Öğretmen NLL'i yükseliyor (3.55 → 4.35), çünkü sohbet üslubundaki metin öğretmenin bu promptlardan sonra beklediğinden daha uzak. Bu tek başına daha az akıcı metin anlamına gelmiyor.

**DPO** (ultrafeedback_binarized, 500 adım). SFT'den ayırt etmek zor. Aynı tohumla örneklerin çoğu SFT'ninkiyle aynı kelimelerle başlıyor ve ancak birkaç token sonra ayrılıyor. Bu, koşu raporuyla uyumlu: tercih doğruluğu 0.50'den 0.55'e çıktı.

**GRPO** (hakem öğretmen, 60 adım). Ödül yükseldi (−14.4 → −8.0) ve öğretmen NLL'i düştü (örneklenmişte 4.24 → 3.48, açgözlüde 2.32 → 1.56), ama örnekler bunun nasıl olduğunu gösteriyor. GRPO öğretmenin kolay tahmin ettiğini tercih ediyor: rakam dizileri (*"100,000,000,000,000 ..."*), tekrarlar (*"and the 19th century, and the 19th century"*) ve kalıp ifadeler (*"there are several ways to make it easier to create a unique way to help you"*). Örnekler DPO'nunkilerden daha anlamlı değil; kazanç, hakemin kandırılmasından geliyor ve log-olasılık ödülü buna davetiye çıkarıyor. Bu sayfanın en net dersi bu: **ödül öğretmenin log-olasılığıysa GRPO'nun bir tekrar ya da çeşitlilik cezasına ve daha büyük bir `--beta`'ya ihtiyacı var;** sayıları ancak ondan sonra kalite olarak okunabilir.

**Türkçe.** Hiçbir aşama Türkçe yazmıyor. wikisent2 İngilizce, bu yüzden öğrencinin 16.384 kelimelik sözlüğünde Türkçe yok: *"Türkiye'nin başkenti"* promptundaki tokenların %62'si, *"Bir varmış bir yokmuş,"* promptundakilerin %57'si UNK'ye düşüyor. Öğrenci her Türkçe prompta, kendi aşamasının üslubuyla İngilizce cevap veriyor. Türkçe için Türkçenin yalnızca promptlarda değil, damıtma derleminde olması gerekiyor.

**Prompt düzeni hakkında bir bulgu.** Düz sohbet düzeni `assistant:` ile bitiyor ve `assistant` da öğrencinin sözlüğünde yok: wikisent2'de hiç geçmiyor, bu yüzden her sohbet promptu UNK ve ardından `:` ile bitiyor. Yukarıdaki promptlarda `Water`, `Once` ve `Einstein` için de durum aynı. SFT yine de bu işaretten sonra cevap vermeyi öğrendi, ama bunu bir UNK'den öğrendi. Düzenin kelimelerini (`user`, `assistant`) her zaman tutan bir sözlük, bir sonraki koşu için ucuz bir düzeltme olur.

**Sohbet şablonu** (`aligned_sft_template.pt`, JSON'da) düz SFT gibi okunuyor; nedeni koşu raporunda: şablonun özel tokenları da UNK.

## Örneklenmiş, tüm aşamalar yan yana

Sıcaklık 0.8, top-k 40, tohum `1234 + i`. `↵` yeni satırı gösterir. Çıktılar öğrencinin yazdığı gibi, İngilizce bırakıldı.

#### `The capital of France is`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 4.11 | a 1924s. ↵ 26352, 2,027 M. ↵ 97 is a major major2 unit ↵ ory  service. ↵ 15 |
| sft | 4.94 | a free and open-source application that provides content platform for their most unique, that can help reduce and the negative sound and a good option for each item's needs. The film is a popular choice for |
| dpo | 4.89 | a free and comprehensive learning that you're able out the website and make your own knowledge of the market. The new is also known for promoting sustainable agriculture, it's difficult for a significant investment and strategy |
| grpo | 4.03 | a free and open-source art that incorporates how dishes, including Europe, Korea, and Africa. 20 the countries of the world, which is the most popular and 2000s |

#### `Water boils at a temperature of`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 3.04 | the 130,000 meters (94 miles) in diameter. ↵ 977,000 miles from the capital of the village. ↵ According to its official website |
| sft | 4.78 | the value of the amount of temperature, while the top has works and creative media that are unique for the app's website. One of the most powerful government is a major role in a team that can |
| dpo | 4.00 | the value of the amount of the world's 29% of the country's largest renewable and the 10th anniversary of the previous period time, a major source of a young family, |
| grpo | 2.95 | the 1900s, the 20th century. The company has an affordable one of the world, but the country to the 20th century, and it is the |

#### `user: What is the capital of France? ↵ assistant:`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 2.64 | ed against the 16th century. ↵ 100,000,000 people in the region. ↵ According to some sources, the British government in a U.S. |
| sft | 3.58 | Of course! Here are some more detailed descriptions of the story of the "Jave" ↵ 2008. The use of "Fower" or "Jag" and "Shib |
| dpo | 4.45 | Of course! Here's the updated version of the email with "You're Strong the" - " ↵ 200: The Tly" and "Tell" button" and "Shib |
| grpo | 1.73 | The article, 100,000,000,000,000 for its 1000000000 and 20 |

#### `user: Why is the sky blue? ↵ assistant:`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 2.77 | 100,000 people died in 2009. ↵ According to some reports, the company was awarded the 1965 American Football League season was the first |
| sft | 4.46 | Yes, there are more details from more accessible tools for how to use the following components: In the article, you could check more doing based such as: 1000-40/ |
| dpo | 3.69 | The book of the "J."," ↵ 1.2009) ↵ - 1/2 cup of olive oil ↵ - 1 large of the chicken ↵ - 1/ |
| grpo | 5.22 | The book" is one of the most talented ones of this, it's unclear a your idea." by her son" (Reak" was a popular symbol for the winter period" with some examples |

#### `user: What should I do if I can't sleep at night? ↵ assistant:`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 4.66 | u9 the Kingdom of Spain. ↵ A Democrat, he was the first to be selected to support the 14 years in the city. ↵ This,,is 35,00 |
| sft | 4.51 | The world is expected to go to his favorite group. The program will be able to track to support the quality of your customers and customer. The app's be to create a unique design, which allows |
| dpo | 5.19 | The world is expected to go to his favorite group. Her her the most famous symbol of the new government system, which he directed a classic novel from the report, using a combination of "Lilled |
| grpo | 4.43 | The world is expected to go to his favorite dance." ↵ 6. "A heart of the new" 142) which is a great way to promote using a wide range of regions where |

#### `user: Hi! How are you today? ↵ assistant:`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 3.96 | utB100,000 people were killed by other people by 17 July 1984. ↵ A constitutional referendum was held in Chad and Iraq. ↵ 97 |
| sft | 4.33 | The city of the U.S.S. "Jira. ↵ 5. "The Life of the"" and the other features of the topic: the protagonist is a classic choice that can be used |
| dpo | 3.45 | The city of the U.S.S.010.25. The 100" by the University of Florida, it was a very popular in the heart of the city. The |
| grpo | 2.04 | The city of the world, which will be a huge event of their own, 100000,000,000,000,000, |

#### `user: Can you give me three tips for learning a new language? ↵ assistant:`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 3.77 | op, and the majority of the 1709, it could be the highest and most of the 10 million tons of carbon dioxide" of a car. ↵ Additionally, the |
| sft | 4.88 | Yes, there are many reasons that can be used to create an additional app to the user and their customers. 2. Preate -: A beautiful of solution to analyze: This event was a |
| dpo | 4.44 | Yes, there are many reasons you can create a set of questions on your software: The event of a large number of resources to find a sense of view of the given and: 5% to |
| grpo | 4.02 | Yes, there are a few ways to create a way to create the latest sound you want to use to develop and build interactive to find a sense of the world. The 205% to |

#### `Once upon a time`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 3.31 | in a time of the second year in the US. ↵ According to the Institute of Architectural Design (B.D, and 122 of the 107,000, |
| sft | 4.34 | in a time, we could have a bit of texture for your brand will be able to search for your product or plan. 2. Add your your: This application is a tool to incorporate the |
| dpo | 4.51 | in a time, we could be an option for the user to create a new and effective marketing for your product, so there are many key on the same text's importance the and they was the |
| grpo | 3.70 | in the world, and all their 970s. The city in the country, where it was also used to create a way to create a way to create the experience, to be able |

#### `In 1905, Albert Einstein`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 3.79 | ers is a small village located in the village of Eg ↵  in ↵   a 60,000 people are employed by government of the 1974 census of the |
| sft | 3.93 | of the town's website in the early 20th century. It's a great idea of the new impact article that will be able to check the right to access. The app that includes the |
| dpo | 3.88 | of the town's website in the early 20th century. It's a great idea of the new impact article that will be released when a team can be a way to provide for a specific |
| grpo | 2.04 | 800,000,200 to 3000000,000 to 20,000 to $740,0 |

#### `The river flows through`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 3.36 | the area to be buried. ↵ According to some sources, the site of the temple in the village of G. ↵ Abu al-Humayad is a well-known figure of home school ( |
| sft | 3.66 | the area of the city. The city was built and the author of the passage of how to use our information, but they have to be a great choice for your own audience and you want to create |
| dpo | 3.80 | the area of the city. The city was built and the walls of the town of the world, which are not specified or the "Lick of a group of people living in other way. |
| grpo | 2.90 | the entire world. 2.0% of the other 90% of the world, which are not a way to the United States, which is a great way to work in the present |

#### `Türkiye'nin başkenti`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 2.91 | in the 1970s, as it is used as the primary symbol. ↵ 10,000 km is the 51st in the medal table. ↵ 26 |
| sft | 4.39 | in the United States, using a computer learning to access customer of your website. You are a type of graphic software that can be used to create a powerful solution in the app. The program has been |
| dpo | 4.65 | in the United States, using a computer program to access customer of your website. To are a type of graphic software that allows users to analyze data with content such as more information on the local government. |
| grpo | 3.55 | in the United States), which has been a great way to get much of the World War II, which was a highly respected example that in the early 19th century. The city of the |

#### `user: Merhaba, nasılsın? ↵ assistant:`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 4.13 | of the 10th Street, the 16th Avenue (Northern)port), 94. ↵ A Democrat, he served as a member of the Indian Army. ↵ 9 |
| sft | 4.71 | I do not have access to specific experiences such, so it has always been particularly challenging with the importance of the right. ↵ 3. A high for the city of "Pab" by a great |
| dpo | 4.05 | I do not have access to specific progress of the film. 2. In this: If you're writing to the product. 2. "The Star of "No" ↵ 1. " |
| grpo | 4.52 | I do't] have the opportunity to create a way to make them to create an opportunity to learn to have made it difficult to give to English to make it easier to incorporate in your life, we |

#### `Bir varmış bir yokmuş,`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 3.72 | British Columbia. ↵ A constitutional referendum was held in Chad on 19 June 1815, was the first to have the first free-to-air TV channels. ↵ 1007 |
| sft | 4.06 | we can provide an excellent example of the poem, I have a new place for your favorite, and they might not have some information about the specific needs of the city's community. This can also be |
| dpo | 4.12 | we can provide an excellent example of the poem, I have a bit more information about the potential time and ensure that you have a great balance, but there are no specific information on the other hand, |
| grpo | 4.11 | we have seen an to they in world,"." I have a 30-20 minutes, 200% in the 2016. The United States, the country |
## Açgözlü: her aşama nerede çöküyor

Sıcaklık 0'da her aşama 40 token içinde bir döngüye düşüyor. Damıtmanın döngüsü bir sıfır dizisi; SFT ve DPO, soru ne olursa olsun aynı asistan cümlesinde dönüyor; GRPO kendi kalıp ifadelerinde dönüyor. Aşağıdaki üç prompt bu deseni gösteriyor; 13'ünün hepsi JSON'da.

#### `The river flows through`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 2.78 | the city of the city of Aalborg, Denmark. ↵ Aalsham is a village in the southern state of Karnataka, India. ↵ Aditya Narayan is a 198 |
| sft | 0.37 | the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the |
| dpo | 0.37 | the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the |
| grpo | 1.06 | the world, and the world. 2000,000,000,000,000,000,000,000 |

#### `user: Hi! How are you today? ↵ assistant:`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 1.28 | ist6 the 100000000000000000000000000000000000 |
| sft | 3.22 | Yes, here are some examples of how the government's government has been a great way to help you stay. 2. "The Love of the "The" of the "The" of the |
| dpo | 3.22 | Yes, here are some examples of how the government's government has been a great way to help you stay. 2. "The Love of the "The" of the "The" of the |
| grpo | 1.67 | Yes, there are many ways to make it easier to create a unique way to help you to make it easier to create a unique way to help you to make it easier to create a unique way to |

#### `In 1905, Albert Einstein`

| aşama | öğretmen NLL | devam |
| :--- | ---: | :--- |
| distilled | 3.06 | the the 1970s. ↵ A Democrat, he was a member of the 1965 census, it has a population of 14,600 |
| sft | 3.21 | , the author's own journey, the author's ability to be used in the field of the field of the environment. The company has a long-term experience for the company's website, the company's |
| dpo | 0.64 | , the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of the city of |
| grpo | 0.63 | 1000,000,000,000,000,000,000,000,000,00 |

## Bir sonraki koşu için ne söylüyor

- **Anlam ölçek istiyor.** Akıcılık 2.000 adımda geldi, olgular gelmedi. Sıradaki kaldıraç daha büyük bir çekirdek, 4M tokendan çok daha uzun bir derlem ya da ikisi birden (koşu raporundaki 3. aday).
- **Sözlük promptları kapsamalı.** `user`, `assistant` ve şablonun tokenlarını öğrenci sözlüğünde tutun; Türkçeyi (ya da öğrencinin konuşması istenen her dili) damıtma derlemine koyun.
- **Log-olasılık hakemli GRPO bir korumaya ihtiyaç duyuyor.** Bir tekrar ya da n-gram çeşitlilik cezası ekleyin, `--beta`'yı yükseltin ve yalnızca ödüle değil örneklere de bakın.
- **DPO'nun 500 adımdan fazlasına** ya da cevapları anlamca ayrışan bir öğrenciye ihtiyacı var; tercihler ancak o zaman onu hareket ettirebilir.

Bu örnekleri kendi koşunuzda tekrarlamak için:

```
python research/runs/2026-12-19-samples.py --run <koşu dizini> --out samples.json
```
