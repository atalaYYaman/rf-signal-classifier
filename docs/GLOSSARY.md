# Sözlük

Kural: yeni terim çıkınca buraya bir cümlelik açıklamayla eklenir. Alfabetik değil, konuya göre.

## Sinyal tarafı
- **RF (radyo frekansı):** Havada yayılan elektromanyetik dalgalar; radyo, Wi-Fi, telsiz hep burada.
- **Modülasyon:** Bilgiyi bir taşıyıcı dalganın genliğini, frekansını veya fazını değiştirerek üzerine "yazmak". Örnekler: AM, FM, BPSK, QPSK, QAM.
- **IQ (I/Q) örnekleri:** Sinyali iki sayıyla gösterme biçimi: I (gerçek kısım) ve Q (sanal kısım). Bir sinyal = çok sayıda (I, Q) çifti. Faz ve genlik bilgisini birlikte taşır.
- **Örnekleme hızı (fs):** Saniyede kaç IQ örneği alındığı. Büyüdükçe daha geniş bant görürsünüz.
- **Bant genişliği:** Sinyalin frekans ekseninde kapladığı genişlik.
- **SNR (sinyal/gürültü oranı, dB):** Sinyal gücünün gürültüye oranı. 0 dB'de sinyal ile gürültü eşit güçtedir; düştükçe sınıflandırmak zorlaşır.
- **İşleme kazancı:** Birçok örneği birleştirerek (ortalama, FFT) SNR'ı yapay olarak yükseltmek; N örnek ≈ +10·log10(N) dB. Ton gibi dar sinyaller bundan en çok yararlanır. Bu en iyi durumdur ve sinyalin fazının bilinmesini ister (**eş-fazlı biriktirme**, coherent integration): 4 kat süre ≈ 6 dB.
- **Eş-fazsız biriktirme (non-coherent integration):** Faz bilinmeden yalnız güçleri (ör. spektrumları) ortalamak. Zayıf sinyalde kazanç kabaca yarıya iner: ≈ 5·log10(N) dB, 4 kat süre ≈ 3 dB.
- **Taşıyıcı ve yan bant:** Taşıyıcı, yayının ortasındaki bilgi taşımayan sabit frekans; yan bantlar onun iki yanında bilginin bulunduğu kısım. AM'de gücün çoğu taşıyıcıdadır.
- **Süzme ve hız düşürme (filtering, decimation):** Sinyalin bandı dışındaki her şeyi atıp örnekleme hızını düşürmek; gürültünün çoğu gider, aynı ölçüm sayısı daha uzun süreye yayılır.
- **Döngüsel tampon (cyclic buffer):** Dalga biçimini SDR'ye bir kez yükleyip cihazın kendisinin tekrar tekrar yayınlaması; TX için USB trafiği durur.
- **Sembol hata oranı (SER):** Alıcının bir sembolü yanlış kestiği oran; SNR düştükçe artar. QPSK'da rastgele tahminde %75'tir.
- **Spektrum / waterfall:** Sinyalin frekansa göre gücü / bunun zamanla akan görüntüsü.
- **Blok:** Modele tek seferde verilen sabit uzunluktaki IQ parçası (bizde 1024 örnek).
- **Normalizasyon (birim güç):** Bloğu ortalama gücü 1 olacak şekilde ölçeklemek; model mutlak sinyal seviyesine bakıp hile yapamaz.
- **Pulse shaping / RRC süzgeci:** Sembol geçişlerini yumuşatıp spektrumu dar tutan süzgeç; gerçek vericilerin yaptığı şey.
- **Taşıyıcı ofseti:** Sinyalin merkez frekansının beklenenden kayması; modelin buna dayanıklı olması istenir.
- **Takımyıldız (constellation):** IQ düzleminde sembollerin kümelendiği noktalar; modülasyonu ayırt etmede güçlü ipucu.

## Derin öğrenme temelleri
- **Model:** Girdiyi (IQ) alıp çıktı (sınıf tahmini) üreten parametreli fonksiyon.
- **Parametre / ağırlık:** Modelin eğitimle öğrendiği sayılar.
- **Tensör:** PyTorch'un çok boyutlu sayı dizisi; NumPy dizisine benzer ama GPU'da çalışabilir.
- **Dataset / DataLoader (PyTorch):** Dataset örnekleri tutar ve verir; DataLoader bunları batch'ler hâlinde, karıştırarak modele servis eder.
- **Etiket (label):** Doğru cevap; örn. "QPSK".
- **Sınıflandırma:** Girdiyi önceden tanımlı sınıflardan birine atama problemi.
- **Kayıp (loss):** Modelin ne kadar yanıldığının sayısı; eğitim bunu küçültür.
- **Eğitim (training), epoch, batch:** Model veriyi parçalar (batch) hâlinde görür; tüm verinin bir turu = 1 epoch.
- **Optimizasyon (optimizer):** Kaybı azaltmak için ağırlıkları güncelleyen yöntem (örn. Adam).
- **Öğrenme oranı (learning rate):** Her güncellemenin adım büyüklüğü.
- **Train / validation / test:** Eğitim / ayar ve izleme / son kez dokunulan değerlendirme verisi. Test seti eğitimde veya ayarda kullanılmaz.
- **Aşırı öğrenme (overfitting):** Model eğitim verisini ezberler, yeni veride kötü çalışır.
- **Veri sızıntısı (data leakage):** Test bilgisinin eğitime karışması; sonuçlar olduğundan iyi görünür.
- **CNN (evrişimli ağ):** Yerel örüntüleri tarayan filtrelerle çalışan ağ; IQ dizisinde zamansal örüntüleri bulur.
- **Logit:** Modelin softmax'tan önceki ham sınıf skorları; en büyüğü tahmindir.
- **BatchNorm / Dropout:** Eğitimi kararlılaştıran ve ezberlemeyi azaltan katmanlar; ilki aktivasyonları normalize eder, ikincisi rastgele nöronları kapatır.
- **Öğrenme eğrisi:** Epoch'a göre train/val kaybı grafiği. İkisi birbirinden ayrılıyorsa ezberleme var demektir.
- **Karışıklık matrisi (confusion matrix):** Hangi sınıfın hangisiyle karıştığını gösteren tablo.
- **Bulma oranı (recall):** Bir türün örneklerinin yüzde kaçını modelin doğru bildiği.
- **İsabet (precision):** Model "bu tür" dediğinde yüzde kaç haklı olduğu. Her şeye aynı türü diyen model o türde yüksek bulma, düşük isabet alır.
- **Random forest:** Çok sayıda karar ağacının oylamasıyla çalışan klasik ML yöntemi; özellik tablosuyla hızlı ve güçlü, ham diziyle değil sayılarla çalışır.
- **Özellik mühendisliği:** Sinyalden elle anlamlı sayılar (SFM, kurtosis…) çıkarma; derin öğrenme bunu ağın kendisine bırakır.
- **Permütasyon önemi:** Bir özelliğin değerlerini karıştırınca doğruluğun ne kadar düştüğü; yüksek = model o özelliğe güveniyor. Birbirine benzeyen özellikler önemi böler.
- **Ölçüm belirsizliği:** Sonlu test örneğinde doğruluğun ± oynaması; n=500'de yaklaşık ±2 puan. Bundan küçük farklar kanıt değildir.
- **Veri çeşitlendirme (augmentation):** Eğitim verisine gerçek dünyadaki varyasyonları (bozulma, kayma, gürültü) katarak modeli dayanıklı yapmak.
- **Dağılım kayması (distribution shift):** Test verisinin eğitim verisinden farklı koşulda olması; temiz→bozuk testi bunun deneyidir. Domain gap'in genel adı.
- **Çok yollu yayılma (multipath):** Sinyalin yansıyarak alıcıya gecikmeli kopyalarla gelmesi; spektrumda frekansa bağlı sönme yaratır.
- **IQ dengesizliği:** Alıcının I ve Q kollarının kazanç/faz uyuşmazlığı; spektrumda ayna (görüntü) çizgisi doğurur.
- **Faz gürültüsü:** Osilatörün fazının rastgele kayması; takımyıldızı döndürüp bulandırır.
- **Tohum (seed):** Rastgele sayı üretecinin başlangıcı; aynı tohum aynı sonucu verir. Farklı tohumlarla aynı deneyi tekrarlamak sonucun ne kadar oynadığını (gürültü tabanını) gösterir.
- **Ezberleme belirtisi:** Eğitim kaybı düşmeye devam ederken doğrulama kaybının yükselmesi/durması (40 epoch koşusunda: 0,115 vs 0,466).
- **Kapasite:** Modelin öğrenebileceği karmaşıklık; genelde parametre sayısıyla artar, ama veri yoksa ezbere yol açar.
- **Topluluk (ensemble):** Birden çok modelin tahminini birleştirmek; modeller farklı hatalar yapıyorsa tek tek hepsinden iyi olabilir.
- **Doğruluk tavanı:** SNR artsa bile doğruluğun takılıp kaldığı seviye; sebep gürültü değil, ayırt edilemeyen/bozulmuş yapı veya eksik özellik.
- **Taban çizgisi (baseline):** Kıyas için kullanılan basit model.
- **Domain gap:** Sentetik veri ile gerçek veri arasındaki fark yüzünden performansın düşmesi.

## Donanım ve ortam
- **CPU / GPU:** İşlemci / çok sayıda paralel çekirdekli grafik işlemci; derin öğrenmede GPU eğitimi çok hızlandırır.
- **CUDA:** NVIDIA GPU'ların yazılım katmanı (RTX A2000 bunu kullanır).
- **ROCm:** AMD'nin CUDA karşılığı; RX 5600 XT için Windows'ta resmî desteği yoktur.
- **DirectML:** Windows'un GPU hızlandırma katmanı; AMD kartlarda alternatif, ama bakım modunda.
- **venv:** Projeye özel izole Python ortamı.
- **Colab:** Google'ın tarayıcıdaki ücretsiz/ücretli GPU'lu not defteri ortamı.
- **Eşleşik süzgeç (matched filter):** Alıcıda vericinin darbe şekliyle (burada RRC) aynı süzgeci uygulamak; sembol anlarında SNR'ı en yükseğe çıkarır.
- **Kör senkronizasyon:** Taşıyıcı frekansını, fazı ve sembol zamanlamasını, gönderilen veriyi bilmeden yalnızca alınan sinyalden kestirmek.
- **Açık küme (open-set) sınıflandırma:** Model eğitimde görmediği bir sinyal türüyle karşılaşınca bunu bilinen sınıflardan birine zorlamak yerine "bilinmiyor" diyebilmeli.
