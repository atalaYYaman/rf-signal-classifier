# Kararlar

Format: **Karar → Gerekçe → Ne zaman yeniden bakılır**

## D-001 — Çatı: PyTorch (2026-10-10)
- **Karar:** Model ve eğitim PyTorch ile yazılır.
- **Gerekçe:** Entegre edileceği Saykan SDR yazılımı Python tabanlı; PyTorch araştırma/öğrenme için de standart.
- **Yeniden bak:** Dağıtım aşamasında (ONNX'e aktarma gerekirse).

## D-002 — Hesaplama stratejisi (2026-10-10) — **ÖN KARAR, doğrulanacak**
- **Durum:** RX 5600 XT (RDNA1 / gfx1010) Windows'ta PyTorch'un resmî ROCm desteği kapsamında değil; DirectML yolu var ama bakım modunda ve kırılgan.
- **Karar (geçici):**
  1. İlk modeller **CPU'da** eğitilir. Başlangıç modelleri küçük (128–1024 örnekli IQ girdisi); 6 çekirdekte makul sürede biter.
  2. GPU gereken büyük eğitimler **RTX A2000 makinesi** veya **Colab** üzerinde yapılır. Kod aynı kalmalı: cihaz `torch.device` ile seçilir, koda "cuda" sabitlenmez.
  3. RX 5600 XT için DirectML, **ilk model çalıştıktan sonra** zaman kutulu bir deney olarak denenir (başarısızsa kaybı küçük).
- **Gerekçe:** Önce çalışan bir hat, sonra hız. Donanım sorunu öğrenmeyi bloklamasın.
- **Ölçüm (2026-10-10):** küçük 1D CNN (2→32→64 kanal), batch 256 × 1024 IQ örneği: ~0,15 sn/adım CPU'da (6 iş parçacığı). İlk modeller için CPU yeterli.
- **Yeniden bak:** CPU eğitim süresi bir deney için ~1 saati aşarsa.

## D-003 — Python ortamı (2026-10-10) — **ÖN KARAR**
- Sistem Python'u 3.14.3 çok yeni; PyTorch ve bilimsel kütüphaneler için hazır paketler 3.12/3.13'te daha garanti.
- İlk kurulumda 3.14 ile venv denenir; kurulum sorun çıkarırsa 3.12 yüklenir. Sonuç buraya yazılır.
- **Sonuç (2026-10-10): ONAYLANDI.** Python 3.14.3 venv'inde (`.venv`) torch 2.14.1+cpu, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2 sorunsuz kuruldu ve çalıştı. 3.12'ye geçmeye gerek yok.

## D-004 — Veri stratejisi (2026-10-10)
- Sentetik veriyle başla (kontrollü SNR, kanal bozulmaları, etiketler kesin), sonra gerçek kayıtlarla test et.
- Mevcut Artifact şemasındaki sinyal tanımları ve özellik sözlüğü, sentetik üreticinin başlangıç spesifikasyonu olarak kullanılacak.
- **Risk:** Sentetik→gerçek geçişte performans düşer (domain gap). Gerçek kayıtlara erken, küçük de olsa bakmak planlanmalı.

## D-005 — Şema merkezli, kademeli kıyaslı yaklaşım (2026-10-10)
- **Karar:**
  1. Sinyal şeması (62 sinyal / 10 aile / 21 özellik / karar ağacı) projenin **sınıf listesi, veri fabrikası ve kıyas ölçütü** olarak kullanılır.
  2. **Üç kademeli kıyas** aynı veride, SNR'a göre doğruluk eğrisiyle yapılır: (a) kural tabanlı ağaç, (b) 21 özellik + klasik ML (random forest), (c) ham IQ + derin ağ.
  3. `sigs.js` üreticileri **Python/NumPy'a port edilir**; iki sürümün aynı spektrumu verdiği doğrulanır.
  4. Başlangıç alt kümesi 8–10 sinyal: gürültü, saf ton, AM, FM, BPSK, QPSK, 16-QAM, FSK, OFDM (+ opsiyonel radar darbesi). Çalışan hat sonrası aile aile genişletilir; sınıflandırma hiyerarşik (aile → sinyal).
- **Gerekçe:** Elle tasarlanmış uzman bilgisiyle öğrenilen çözümü ölçerek kıyaslamak hem öğretici hem savunulabilir; hazır etiket ve üreticiler işi azaltır.
- **Riskler:** Döngüsellik (aynı üreticiyle test), kalibre olmayan eşikler, idealize JS üretici, 62 sınıfın bir anda zorluğu. Gerçek kayda erken bakış D-004 ile zorunlu.
- **Yeniden bak:** Kademe (c), kademe (b)'den anlamlı fark üretmezse veya port doğrulanamazsa.

## D-006 — Veri konvansiyonları (2026-10-10)
- **Karar:**
  1. **Blok uzunluğu N = 1024** karmaşık örnek; model girdisi `(2, 1024)` tensör (kanal 0 = I, kanal 1 = Q).
  2. **SNR = örnek başına** sinyal gücü / gürültü gücü (şemadaki bant içi SNR, F1, değildir; bant genişliği oranı kadar fark vardır). Eğitimde **uniform [−10, +20] dB**.
  3. Sinyal birim güçle üretilir; gürültü eklenir; sonra blok **yeniden birim güce** normalize edilir. Mutlak seviye bir ipucu olamaz. "noise" sınıfı yalnızca birim güçlü gürültüdür.
  4. **Sızıntısız ayrım:** her örnek `default_rng([BASE_SEED, split, sınıf, indeks])` ile üretilir; split numarası tohumun parçasıdır. Aynı veri her çalıştırmada aynıdır.
  5. Başlangıç 10 sınıf: noise, tone, am, fm, bpsk, qpsk, qam16, fsk2, ofdm, radar.
- **Sapma notu (D-005'ten):** `src/signals.py` `sigs.js`'in birebir portu **değildir**; şemanın sinyal tanımlarına bakılarak yeniden yazıldı (RRC süzgeçli doğrusal modülasyonlar, rastgele parametreler). Python ↔ JS spektrum doğrulaması **hâlâ açık iş** (ROADMAP).
- **Bilinen sınırlar:** Kanal bozulması yok (çok yollu yayılma, frekans kayması, IQ dengesizliği); parametre aralıkları (sembol hızı, sapma vb.) varsayımdır, şemadaki gerçek aralıklarla karşılaştırılmadı.

### D-005 — Güncelleme (2026-10-11): kademe (b) vs (c) ilk sonuç
- Aynı veri, aynı test seti (3000 örnek, 10 sınıf, SNR −10…+20 dB): **RF + 20 özellik %88,8** (~30 sn) · **CNN %89,8** (~19 dk, 104 bin parametre).
- Fark ~1 puan ve tek koşu; yalnızca 0…+10 dB aralığında CNN'in önde olması muhtemel (RF %96,5/%98,8 vs CNN %99,0/%99,8). Diğer aralıklarda fark ölçüm belirsizliği içinde (her aralıkta n≈500, ±2 puan).
- **Yorum sınırı:** Özellikleri aynı üreticinin sınıflarını bilerek seçtik (döngüsellik, D-005 riski). Görev yüksek SNR'da kolay. Bu sonuç "derin öğrenme gereksiz" **demek değildir**; "bu kolay veride kazancı küçük" demektir.
- **Sonraki adım:** veriyi zorlaştırıp (kanal bozulmaları, daha çok sınıf) iki yaklaşımı yeniden kıyasla. → Bozulmalar ders 6'da yapıldı (aşağıda D-007 ve D-005 ders 6 güncellemesi). D-005'in "yeniden bak" koşulu (c ile b arasında anlamlı fark yoksa) şu an kısmen tetikleniyor; karar zorlaştırılmış veriden sonra verilecek.

## D-007 — Kanal bozulma modeli (2026-10-11)
- **Karar:** `signals.apply_channel(x, rng, severity)` sinyale, gürültüden **önce**: çok yollu yayılma (0–3 yansıma, 3–12 dB zayıf, 1–5 örnek gecikme) → örnekleme hızı ofseti (±%2) + kesirli gecikme → taşıyıcı frekans kayması (±0,03) → faz gürültüsü (rastgele yürüyüş, σ ≤ 0,01 rad/örnek) → IQ dengesizliği (±1 dB, ±5°) uygular. `severity` 0..1 ölçeği; `channel=0` eski veriyi **birebir** üretir (regresyon parmak izi `experiments/.clean_fingerprint`, `src/channel_demo.py`).
- **Deney protokolü:** her model hem temiz hem bozuk veriyle eğitilir, ikisinde de test edilir (2×2). Test seti aynı tohum/indeksle üretilir.
- **Sınır:** Bozulma aralıkları varsayımdır; gerçek kayıtlara kalibre edilmedi. Sınıfların taşıyıcıları zaten rastgele olduğundan frekans kayması etkisi sınırlı.

### D-005 — Güncelleme 2 (2026-10-11): bozuk kanalda kademe (b) vs (c)
| Eğitim → Test | RF | CNN |
|---|---|---|
| temiz → temiz | 0,888 | 0,898 |
| temiz → bozuk | 0,730 | 0,757 |
| bozuk → temiz | 0,878 | 0,861 |
| bozuk → bozuk | **0,858** | 0,834 |
- Beklenti "CNN bozulmaya daha dayanıklıdır" **desteklenmedi**: bozuk veride RF ~2,4 puan önde (CNN düşük SNR'da da geride: −10…−5 dB 0,45 vs 0,55).
- İki model de temiz eğitimle bozuk veride ~15 puan kaybediyor; bozulmayı eğitim setine katmak kaybı büyük ölçüde geri alıyor (**veri çeşitlendirme** ucuz ve etkili).
- **Sınırlar:** tek tohum; CNN ayarlanmadı (15 epoch, 104 bin parametre, 15000 örnek), RF'nin özellikleri bu sınıflar bilinerek seçildi. CNN'in yetersiz kapasite/eğitimden mi yoksa yapısal olarak mı geride kaldığı **bilinmiyor**; denenecek (daha çok veri/epoch/kapasite).

### D-005 — Güncelleme 3 (2026-10-11): CNN'e adil şans (bozuk veri, aynı test seti)
| Koşu | Test doğruluk | Not |
|---|---|---|
| CNN baseline (3 tohum) | 0,834 / 0,839 / 0,842 | ort 0,838 ± 0,003 (gürültü tabanı) |
| CNN 40 epoch | 0,843 | train loss 0,115, val loss 0,466: ezberleme; tohum aralığında |
| CNN kapasite ×4 (409 bin parametre) | 0,863 | +2,5 puan |
| CNN veri ×4 (60.000 örnek) | **0,877** | +3,9 puan |
| RF (15k örnek, 3 tohum) | 0,860 ± 0,003 | |
| RF veri ×4 (3 tohum) | 0,875 ± 0,000 | +1,5 puan |
- **Sonuç:** CNN'in geride kalması büyük ölçüde **veri/kapasite eksikliğiydi**; 4× veriyle CNN 0,877, RF 0,875: **başa baş**. Ders 6'daki "RF önde" sonucu eğitim bütçesinin ürünüydü.
- Daha çok epoch işe yaramadı (ezberleme). Veri ve kapasite işe yaradı. CNN veri artışından RF'ten daha çok yararlandı (+3,9 vs +1,5); bu eğilim sürerse fark CNN lehine açılabilir, ama **birleşik (veri ×4 + kapasite ×4) koşu denenmedi**, ekstrapolasyon varsayımdır.
- **Sınırlar:** bu deneyde tek veri artışı basamağı (×4); test seti paylaşıldığı için ±0,65 puanlık örnekleme belirsizliği iki modelde de ortak; düşük SNR aralığında RF'in 4× veri sonucu SNR bazında hesaplanmadı. Süreler (CNN 4,5–17 dk) ölçüm tutarsızlığı nedeniyle güvenilmez.

## D-008 — Genişletilmiş sınıf kümesi: 14 sınıf (2026-10-11)
- **Karar:** `signals.CLASSES14 = CLASSES + [psk8, qam64, ook, gfsk]`. Yeni sınıflar **sona** eklendi; ilk 10 sınıfın etiket indeksi ve tohumu değişmez (regresyon: `channel=0` parmak izi GEÇTİ). `CLASSES` (10) eski deneyler için korunur; `train.py --classes 14` yeni kümeyi seçer.
- **Gerekçe:** Her yeni sınıf mevcut bir sınıfla "zor çift" kurar: 8PSK↔QPSK, 64-QAM↔16-QAM, OOK↔AM, GFSK↔2-FSK.
- **Sınır:** Parametre aralıkları (GFSK BT 0.3–0.5, h 0.5–1; OOK/PSK/QAM sembol hızı 4–12 örnek) varsayımdır.

### D-005 — Güncelleme 4 (2026-10-11): 14 sınıf, bozuk veri
| Sistem | Tüm | İlk 10 sınıf | Yeni 4 sınıf | −10…−5 | −5…0 | 0…5 | 5…10 | 10…15 | 15…20 dB |
|---|---|---|---|---|---|---|---|---|---|
| RF, 1500/sınıf | 0,756 | 0,787 | 0,678 | 0,43 | 0,67 | 0,81 | 0,85 | 0,89 | 0,87 |
| RF, 6000/sınıf | 0,770 | 0,805 | 0,684 | 0,46 | 0,70 | 0,79 | 0,88 | 0,89 | 0,90 |
| CNN, 1500/sınıf | 0,712 | 0,754 | 0,608 | 0,37 | 0,67 | 0,79 | 0,81 | 0,82 | 0,81 |
| CNN, 6000/sınıf | **0,778** | 0,820 | 0,675 | 0,45 | **0,77** | 0,83 | 0,85 | 0,88 | 0,88 |
- **Genel:** CNN ve RF 6000/sınıfta başa baş (0,778 vs 0,770). Az veride RF önde (0,756 vs 0,712), çok veride CNN yetişiyor: CNN veriden RF'ten ~5 kat fazla yararlanıyor (+6,6 vs +1,4 puan). Tek tohum.
- **Sınıf eklemenin bedeli:** 10→14 sınıf, 6000/sınıf: CNN 0,877→0,778, RF 0,875→0,770. Eski 10 sınıf bile düştü (CNN 0,820, RF 0,805): yeni sınıflar eskilerinden doğruluk çalıyor.
- **Tavan:** SNR ≥ 10 dB'de bile ~%88–90'da platoya iniyor; kalan hata gürültü değil, sıralı takımyıldız çiftleri (aşağıda).
- **Karışıklık (en sık):** RF: qam16→qam64 0,38, qam64→qam16 0,30, qpsk→psk8 0,15, gfsk→fsk2 0,14. CNN: qam64→qam16 0,40, psk8↔qpsk 0,34/0,34, qam16→qam64 0,22, fsk2→gfsk 0,11.
- **Tamamlayıcılık (gözlem):** RF faz mertebesinde (QPSK/8PSK) daha iyi (0,54/0,58 vs 0,44/0,44), CNN genlik seviyelerinde (16-QAM 0,62 vs 0,43) ve spektral şekilde (GFSK 0,86 vs 0,70) daha iyi. **Hibrit/topluluk bunu sömürebilir; denenmedi.**
- **Sınırlar:** tek tohum; RF 1 tohum; CNN yalnızca width 32, 15 epoch (kapasite ×4 bu kümede denenmedi); özellik kümesi x⁸ testi ve sembol hızında kümülant içermiyor; kümülantların ~0 önemi hâlâ açıklanmadı.

## D-009 — 56 sınıflı yarış, dört yöntem, Colab (2026-12-24)
- **Sınıflar:** şemadaki 62'den 56. DC ve ton karıştırıcı `tone` ile, spot ve baraj gürültü karıştırıcı `jnoise` ile, PM `nbfm` ile birleşti; UWB (bant sığmaz) ve PRI kipi (sinyal türü değil) çıkarıldı.
- **Veri:** blok 4096; tür başına eğitim 5000 (sonra ilk 2500/1250/625'i), doğrulama 500, test 1000; SNR -10..+20 dB; kanal bozulmaları D-007. Tohum 20261224. Veri `data/v2/` (git'e girmez).
- **Yöntemler:** şema kural ağacı (eşikler eğitimden), random forest (100 ağaç, yaprak >= 5; bellek sınırı), gradient boosting (sklearn HistGradientBoosting), CNN (6 blok, genişlik 48).
- **Sıra:** önce bütün aşamalar ölçülür, sorun çözmeye sonra geçilir. 4 veri boyutu x 2 gürültü aralığı.
- **Zayıf sinyal:** ikinci grup -20/-30 dB; -40 dB ve altı uzun kayıtlı ayrı deney. Alıcıdaki güç okuması SNR değildir; gürültü tabanı ölçülünce SNR'a çevrilecek.
- **Sınır:** her tür kendi normalize zaman ölçeğinde üretildi; gerçek hız oranları ve gerçek kayıtlar doğrulanmadı.
- **Ortam:** ücretsiz Colab (T4), `notebooks/colab_v2.ipynb`.

**D-009 güncelleme (2026-12-24):** Gradient boosting ayarı: öğrenme hızı .05, l2 = 1, yaprakta en az 100 örnek, 100 tur. Gerekçe: eski ayar (.1, düzenlileştirmesiz) tür başına 1000 örnekte çöktü. Dört eğitim boyutunda da bu ayar kullanılır; ayar doğrulama verisine bakılarak seçildi.

**D-002 güncelleme (2026-12-25):** Colab Pro alındı (ücretsiz ekran kartı hakkı aşama 2'de doldu). Eğitimler T4'te sürdürülür; iş bitince çalışma zamanı silinir (hesaplama birimi harcamasın).

## D-010 — Zayıf sinyal aşamaları (2026-12-25)
- **Karar:** SNR −30…−10 dB tek veri seti (`--name v2weak`), sonuçlar Drive `rf_v2_weak/`. Önce yalnız tür başına 5000; sonuca göre 2500/1250/625.
- **Gerekçe:** bu gürültüde çoğu tür büyük olasılıkla ayırt edilemeyecek; öğrenilebilir bir şey görmeden 16 eğitim koşulmaz.
- **Ne zaman yeniden bakılır:** aşama 5 sonuçlarında; SDR gürültü tabanı öğrenilince SNR aralığı.

## D-011 — Uzun kayıt deneyi; aşama 6–8 atlandı (2026-12-25)
- **Karar:** zayıf sinyalde 2500/1250/625 aşamaları ayrıca koşulmaz. Yerine kayıt uzunluğu deneyi: 4096 ↔ 16384 ölçüm, SNR −30…−10 dB, tür başına 1250, aynı dört yöntem ve ayarlar (`data/v2weak16k`, Drive `rf_v2_weak16k/`). 4096'lık 1250 koşusu atlanan aşama 7'nin kendisidir.
- **Gerekçe:** 5000 örnekle en iyi %12; daha az veriyle artması beklenmez. 4 kat uzun kayıt en iyi ihtimalle 10·log10(4) = 6 dB kazandırır; −40 dB hedefinin mesafesini gösterir.
- **Sınırlar:** her uzunluk için ayrı model; CNN mimarisi değiştirilmedi (ortalama/en büyük özetlemesi uzun kayıttan tam yararlanamayabilir); `impulse` darbe sayısı uzunlukla ölçeklendi; faz gürültüsü uzun kayıtta daha çok birikir; 16384'te doğrulama 250, test 500/tür.
- **Sonuç (2026-12-25):** 4096 → 16384: GB %11,2 → %19,9, RF %10,5 → %19,2, CNN %6,9 → %10,4, kural %2,7 → %3,7. GB/RF eğrisi ≈3 dB (bir dilim) kaydı; 6 dB'lik en iyi duruma ulaşılmadı. Ayrıntı: PROJECT_LOG.
- **Ne zaman yeniden bakılır:** SDR gürültü tabanı ve örnekleme hızı öğrenilince (16384 ölçümün kaç saniye ettiği hıza bağlı).

## D-012 — Kayıt uzunluğu testi (2026-12-26)
- **Karar:** yalnız GB, tür başına 625. Zayıf sinyalde (−30…−10 dB) 2048 / 4096 / 16384 / 65536 ölçüm; normal sinyalde (−10…+20 dB) 16384 ölçüm, 4096 karşılığı aşama 4 sonucu. Not defterindeki hücre; özellikler parça parça Drive'a yazılır.
- **Gerekçe:** hedef bandı hızlı taramak, yani kayıt uzunluğu ile süre arasındaki ödünleşim; 3 dB kuralının sürüp sürmediği; QAM/PSK karışıklığının uzun kayıtla azalıp azalmadığı. GB en iyi yöntem ve GPU istemiyor.
- **Koşmadan önceki tahmin:** 2048 eğrisi 4096'dan ≈1,5 dB geride; 65536 eğrisi 16384'ten ≈3 dB ileride; QAM/PSK'de artış (miktarı bilinmiyor).
- **Açık konu (karar verilmedi):** yapay veride zaman ölçekleri sıkıştırılmış, her tür bandın farklı bir oranını kaplıyor. SDR'ye bağlamadan önce süzme ve örnekleme hızı kuralı belirlenip veri ona göre yeniden üretilmeli. Hesaplar: `docs/explain/record_length.html`.
- **Sonuç (2026-12-26):** zayıf sinyal doğruluğu 2048/4096/16384/65536: %6,9 / %10,4 / %18,7 / %27,7. Eğri kayması ≈2,0 / 3,3 / 2,8 dB (2048→4096 tahminden büyük, diğerleri tahmine yakın). Normal sinyal 4096→16384: %83,4 → %87,6; qam64 30→38, qam256 35→39, qam16 40→49. Uzun kayıt QAM karışıklığını tek başına çözmüyor.

## D-013 — Kapsam: tüm yayın türleri (2026-12-26)
- **Karar (kullanıcı):** bütün yayın türleri hedefte; makul en dar ve en geniş genişliklerle çalışılacak. Çok zorlayan uçlar kapsam dışına alınabilir, aralıklar sonradan güncellenebilir.
- **Ölçüm:** üreticide temiz sinyalin %99 güç bant genişliği (16384 ölçüm, tür başına 60, ortanca) örnekleme hızının %0,1 (tone) ile %99 (impulse) arasında; psk31 %0,9, QPSK/QAM %16, OFDM %76.
- **Süzme ve hız kuralı (kullanıcı onayladı):** genişlik B ölçülür, süzülür, hız ≈4B (alt sınır 10 bin ölçüm/sn). Uygulama `src/signals_v3.py`: sinyal ortalanıp bandın %15–80'ini kaplayacak şekilde yeniden örneklenir (en fazla 64 kat); tone, psk31, rtty, morse, impulse doğal genişlikte; merkez hatası genişliğin ±%5'i; bozulma ve gürültü sonra eklenir. `dataset_v2.py --gen v3`.
- **SNR tanımı:** artık süzülmüş banttaki SNR; v2 sonuçlarıyla doğrudan karşılaştırılmaz.
- **B'nin modele ek bilgi olması:** ertelendi; uydurma kHz değerleriyle eğitmek modele sahte ipucu verebilir, önce B'siz ölçülecek.
- **Küçük yerel deneme (GB, tür başına 300, test 150, 4096, −10…+20 dB):** v2 %81,6 → v3 %73,9.
- **Colab sonucu (GB, tür başına 625):** normal (−10…+20 dB) 4096/16384 = %76,7 / %81,5; zayıf (−30…−10 dB) %9,4 / %16,2.
- **Kusur:** v3 genişliği %99 güçle ölçüyor; AM'de gücün çoğu taşıyıcıda olduğu için genişlik küçük çıkıyor ve kayıtların ≈%30'unda (cquam ≈%9) yan bantlar süzmede kesiliyor. Sahadaki B ölçümü için de geçerli. Düzeltme: `signals_v3.width()` — tek çizgide gücün %60'ından fazlası varsa genişlik çizgi dışından da ölçülür (am, vsb, cquam, mask). Kesilen kayıt %0.
- **Düzeltme sonrası küçük yerel deneme (GB, tür başına 300, test 150, 4096):** genel %73,9 → %74,5; am 35→41, cquam 46→53, tone 59→71. Colab tekrarı bir sonraki iyileştirmeyle birlikte yapılacak (yeni Drive klasörleri `rf_v3b_*`).
