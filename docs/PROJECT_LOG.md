# Proje günlüğü

En yeni giriş en altta. Her oturum sonunda: **Ne yaptık / Ne öğrendik / Açık kalanlar**.

## 2026-10-10 — Oturum 1: Başlangıç ve temeller
**Ne yaptık**
- Claude masaüstü uygulamasının özelliklerini ve projeye uygun olanları tartıştık (CLAUDE.md, skill, plan modu, terminal/diff paneli, `/code-review`, `/loop`).
- Hedef ve kısıtlar netleşti: sentetik veriyle başla, gerçek veriyle test et; PyTorch; yerelde RX 5600 XT / Ryzen 5 3500X, ağır işler için RTX A2000 veya Colab.
- Doküman iskeleti kuruldu.
- Makine kontrolü: Python 3.14.3, Git kurulu, RAM 16 GB.

**Ne öğrendik**
- RX 5600 XT, Windows'ta PyTorch ROCm desteğinde yok; bu yüzden ilk eğitimler CPU'da (bkz. D-002).

**Açık kalanlar**
- Ortam kurulumu, Python sürümü doğrulaması (D-003)
- Claude'un "bakalım" dediği fikir: kural tabanlı şema ile derin öğrenmenin ilişkisi

### 2026-10-10 (devam) — Fikir, D-005 ve ortam kurulumu
**Ne yaptık**
- Şemanın `data.js`/`sigs.js` içeriğini inceledik: 62 sinyal, 10 aile, 21 özellik, karar ağacı, tohumlu JS üreticiler.
- D-005 kararı: şema = sınıf listesi + veri fabrikası + kıyas ölçütü; 3 kademeli kıyas (kural ağacı / özellik+RF / ham IQ+DL); üreticiyi Python'a port et; 8–10 sinyalle başla.
- `.venv` oluşturuldu (Python 3.14.3). Kurulanlar: torch 2.14.1+cpu, numpy, scipy, scikit-learn, matplotlib. `requirements.txt` ve `.gitignore` yazıldı; `src/ configs/ experiments/ notebooks/ data/` klasörleri açıldı.
- Duman testi: tensör oluşturma ve 20 adımlık mini CNN eğitimi çalıştı (~0,15 sn/adım, CPU).

**Ne öğrendik**
- Python 3.14 PyTorch ile sorunsuz çalıştı; D-003 doğrulandı.
- Küçük modeller için CPU yeterli; GPU ihtiyacı daha büyük modeller ve veri setleriyle ortaya çıkacak.

**Açık kalanlar**
- `git init` (kullanıcı onayı bekliyor)
- Sinyal sınıf listesini `docs/SIGNAL_CLASSES.md`'ye aktarma
- Aşama 1: IQ'yu öğrenme oturumu, sonra Python üretici portu

### 2026-10-10 (devam 2) — Dersler 1–3: IQ, SNR, veri seti
**Ne yaptık**
- `git init`, 3 commit. Uzak repo henüz açılmadı (kullanıcı kararı bekliyor; `gh` oturumu mevcut).
- Ders 1 (`src/iq_intro.py`): ton, AM, QPSK; IQ düzlemi / zarf / spektrum.
- Ders 2 (`src/snr_intro.py`): SNR düşerken takımyıldız ve spektrum; QPSK SER ölçümü kuramla örtüştü (10 örnek ortalaması ≈ +10 dB işleme kazancı).
- Ders 3: `src/signals.py` (10 sınıf üretici), `src/dataset.py` (sızıntısız split), `src/dataset_check.py` (kontroller + galeri). D-006 yazıldı.
- Kontroller: şekiller `(M,2,1024)`, güç = 1,0000, sınıf dengeli, train/val/test arası ortak örnek = 0, aynı tohum = aynı veri. 7000 örnek ~7 sn'de üretiliyor.

**Ne öğrendik**
- Takımyıldız 5 dB civarında karışırken spektrumda "dijital sinyal var" bilgisi 0 dB'ye kadar kalıyor.
- OFDM, 0 dB'de gürültüden spektrumda neredeyse ayırt edilemiyor (güç geniş banda yayılıyor); düşük SNR'da en zor sınıf olması bekleniyor.
- BPSK/QPSK/QAM IQ düzleminde net noktalar yerine halka gibi görünüyor: aşırı örnekleme + RRC süzgeci; noktalar yalnızca sembol anlarında oluşur.

**Açık kalanlar**
- `signals.py` ↔ `sigs.js` spektrum doğrulaması (D-005 maddesi, D-006 sapma notu)
- Kanal bozulmaları
- Ders 4: ilk model (küçük CNN), eğitim döngüsü, SNR'a göre doğruluk eğrisi
- Uzak repo kararı

### 2026-10-10 (devam 3) — Ders 4: ilk model
**Ne yaptık**
- `src/model.py` (4 bloklu 1D CNN, 104 bin parametre), `src/train.py` (eğitim, değerlendirme, grafik). 15 epoch, batch 128, Adam + kosinüs LR, 15000 train örneği, CPU, ~18,5 dk. Çıktılar: `experiments/04_run1.*`.
- **Sonuç:** test doğruluk 0,898 (val 0,903). SNR'a göre: ≥0 dB ~%99+, −5…0 dB %88, −10…−5 dB %54.
- Karışıklık (SNR<0): BPSK/QPSK/16-QAM birbirine, OFDM→noise, FM→ton/noise/FSK.
- İkinci koşu birincinin kayıplarını üçüncü ondalığa kadar tekrarladı: tohumlama çalışıyor.

**Ne öğrendik**
- Tek bir doğruluk sayısı yanıltıcı; model yüksek SNR'da kusursuz, tüm zayıflık düşük SNR'da.
- 10 sınıf yüksek SNR'da çok kolay; modelleri ayırt etmek için zorluk gerekecek.
- Süreç: uzun işleri log dosyasına yazdır, `tail` ardında çalıştırma; çalışan süreci ilerleme görünmüyor diye öldürme.

**Açık kalanlar**
- Kademe (b): özellik + random forest (ders 5 önerisi)
- CNN iyileştirme (uzun eğitim / büyük model) — denenmedi
- Kanal bozulmaları, `sigs.js` doğrulaması, uzak repo kararı (şimdilik yerel)

### 2026-10-11 — Ders 5: özellik + random forest, CNN ile kıyas
**Ne yaptık**
- `src/features.py`: 20 özellik (şemadaki 12 F'ye karşılık: OBW, SFM, PMR/çizgi, CV_a, κ_a, anlık frekans, CSR, x²/x⁴ üs testi, siklik, CP korelasyonu, kümülant, darbe). `src/rf_baseline.py`: 300 ağaçlı RF, CNN ile aynı veri/test seti. Çıktılar `experiments/05_rf.*`.
- **Sonuç:** RF test %88,8 (~30 sn) vs CNN %89,8 (~19 dk). SNR eğrileri çok yakın; CNN yalnızca 0…+10 dB'de belirgin önde.
- Özellik önemi: x² üs testi, CSR, siklik (sembol hızı) en yüksek; kümülantlar (c20/c40/c42) ≈ 0.
- RF karışıklığı (SNR<0): BPSK/QPSK/QAM karışımı, OFDM→noise (CNN ile aynı), ek olarak ton↔AM.

**Ne öğrendik**
- Bu kolay sentetik görevde CNN'in ~9–37× eğitim maliyeti (süre ölçümü tutarsız, aşağıya bak) küçük kazanç getiriyor; el yapımı özellikler güçlü bir taban çizgisi.
- Kümülantların sıfır önemi: büyük olasılıkla taşıyıcı ofseti (C20/C40 faz dönmesiyle sönüyor) ve süzgeçli aşırı örnekleme; **test edilmedi**, varsayım.
- Tek koşuda ±1 puanlık farklara karar vermemek gerek (n=3000; aralık başına n≈500 → ±2 puan).

**Açık kalanlar**
- Veriyi zorlaştır (kanal bozulmaları, daha çok sınıf) ve kıyası tekrarla (ders 6 önerisi)
- Kademe (a): şemanın kural ağacı
- CNN iyileştirme, `sigs.js` doğrulaması, uzak repo (yerel kalıyor)

### 2026-10-11 (devam) — Ders 6: kanal bozulmaları
**Ne yaptık**
- `signals.apply_channel` (5 bozulma, D-007), `dataset`/`train.py` `--channel/--tag` parametreleri, regresyon parmak izi (`channel=0` eski veriyle birebir aynı: GEÇTİ). `src/channel_demo.py`, `src/robustness.py`.
- 2×2 deney (eğitim temiz/bozuk × test temiz/bozuk), RF ve CNN. Sonuç tablosu D-005 güncelleme 2'de.
- **Bulgu:** temiz eğitimli modeller bozuk veride ~15 puan düşüyor (RF 0,888→0,730; CNN 0,898→0,757), düşüş tüm SNR'lara yayılı. Bozuk veride eğitim kaybı büyük ölçüde kapatıyor; bozuk→bozuk RF 0,858, CNN 0,834.

**Ne öğrendik**
- "Derin öğrenme bozulmaya doğal olarak daha dayanıklı" beklentisi bu deneyde desteklenmedi; neden bilinmiyor (CNN yetersiz eğitilmiş olabilir, tek tohum).
- **Süre ölçümü tutarsız:** aynı CNN eğitimi 1108 sn (ders 4) ve 264 sn (ders 6) sürdü; nedeni bilinmiyor (arka plan yükü/güç modu şüpheli, doğrulanmadı). Süre karşılaştırmaları güvenilmez; ders 5'teki "~19 dk" iddiasını bu çerçevede oku.
- Hata düzeltmesi: ders 5 günlüğünde yazdığım "~600×" oranı yanlıştı, doğru aralık ~9–37×.

**Açık kalanlar**
- Daha çok sınıf; CNN kapasite/veri/epoch denemesi; çoklu tohum; kademe (a) kural ağacı; `sigs.js` doğrulaması; uzak repo (yerel).

### 2026-10-11 (devam 2) — Ders 7: CNN'e adil şans
**Ne yaptık**
- Kullanıcının sorusu üzerine `06_cnn_ch1.png` ile `04_run1.png` karşılaştırıldı: farklı dosyalar (MD5, metrik farklı); karışıklığın nedeni `train.py` başlığının "Ders 4" olarak sabit yazılmasıydı. Başlık etiket/kanal/tohum/örnek sayısına göre üretilecek şekilde düzeltildi. 06 görselinin başlığı eski kaldı.
- `train.py`'ye `--seed --n_train --width` eklendi. Koşular (bozuk veri): 2 ek tohum, 40 epoch, veri ×4, kapasite ×4 (`experiments/07_*`), RF için veri ×4 (`src/rf_scale.py`).
- Sonuçlar D-005 güncelleme 3'te; özet `experiments/07_summary.png`.

**Ne öğrendik**
- Ders 6'daki "RF bozuk veride önde" sonucu CNN'in az veriyle eğitilmesinden kaynaklıydı. Veri ×4 ile başa baş.
- Tek koşudaki 0,5 puanlık farklar (tohum aralığı ±0,3) kanıt değil; 40 epoch'un "kazancı" gürültü içinde.
- Daha çok epoch ≠ daha iyi: ezberleme (train 0,115 / val 0,466).

**Açık kalanlar**
- Birleşik koşu (veri ×4 + kapasite ×4), daha çok sınıf, kademe (a), `sigs.js` doğrulaması, uzak repo (yerel).

### 2026-10-11 (devam 3) — Ders 8: 14 sınıf
**Ne yaptık**
- 4 yeni üretici (8PSK, 64-QAM, OOK, GFSK), `CLASSES14`, `train.py --classes`. Kontroller: güç 1,0000, sızıntı 0, regresyon GEÇTİ, galeri `experiments/08_new_classes.png`.
- CNN koşuları (14 sınıf, bozuk veri, 1500 ve 6000/sınıf), RF aynı bütçelerle; rapor `experiments/08_report.*` (`src/exp8_report.py`).
- Sonuçlar ve karışıklıklar D-005 güncelleme 4'te.

**Ne öğrendik**
- 4 sınıf eklemek ~10 puan düşürdü; eski 10 sınıfın doğruluğu da düştü.
- Platoya ~%88–90'da takıldık: kalan hata SNR'dan değil, QAM-16/64 ve QPSK/8PSK ayrımından.
- RF ve CNN farklı yerlerde güçlü (faz mertebesi vs genlik seviyesi/spektral şekil): hibrit umut verici ama denenmedi.
- Tahminim kısmen doğru çıktı (QAM/PSK çiftleri karışıyor); x⁸ testinin eksikliği RF'te psk8'i bozmuyor gibi görünüyor ama CNN'in qpsk↔psk8 karışıklığı beklenmedikti.

**Açık kalanlar**
- Hibrit/topluluk, özellik iyileştirme, CNN kapasite ×4 (14 sınıf), çoklu tohum, kademe (a), `sigs.js` doğrulaması, uzak repo (yerel).

### 2026-11-07 — Ek deneylerden kalan teknik bulgular
Ayrı bir veri kümesinde yapılan ek deneylerin dosyaları 2026-12-24'te kaldırıldı; aşağıdakiler ana veride **tekrarlanmadan** kesin sayılmamalı.
- RF + CNN topluluğu (olasılık ortalaması) tek başına RF'den birkaç puan iyi çıktı. Ana veride denenmeli.
- Faz döndürme / eşlenik veri artırma belirgin fark yaratmadı.
- QAM16/64 karışıklığı bozulmasız veride de sürüyor; neden kanal bozulmaları değil.
- İdeal senkron (bilinen frekans ve zamanlama, eşleşik süzgeç) ile sembol SNR'ı ≥ 15 dB'de 16/64 ayrılıyor. Kör senkron ön işlemi denenmeli.

### 2026-12-24 — Görsel kanvas
- Zaman çizelgesi sayfası oluşturuldu: `docs/canvas/index.html` (Artifact: https://claude.ai/artifact/8patHDhZDsZL1KzZK6xCT4). Her değişiklikten sonra güncellenecek (CLAUDE.md kuralı).

### 2026-12-24 — 56 türlü yarışın kurulumu (D-009)
- `signals_v2.py`, `dataset_v2.py`, `features_v2.py`, `rules_v2.py`, `run_v2.py`, Colab defteri yazıldı.
- Küçük denemede (tür başına 100) boru hattı uçtan uca çalıştı; asıl eğitim henüz başlamadı.

### 2026-12-24 — Aşama 1 sonuçları (56 tür, 5000/tür, Colab T4)
| Yöntem | Doğrulama | Test | SNR dilimleri (−10…+20 dB, 5'er dB) |
|---|---|---|---|
| CNN | .862 | .860 | .63 .83 .91 .92 .93 .93 |
| RF | .856 | .855 | .62 .79 .88 .93 .95 .96 |
| Kural ağacı | .330 | .331 | .09 .21 .28 .43 .49 .48 |
| Gradient boosting | .509 | .515 | .51 .53 .40 .44 .58 .63 |

- Kaynak: Colab çıktısının ekran görüntüsü; ayrıntılı JSON'lar Drive `rf_v2/` içinde.
- CNN süresi 4150 sn (15 tur). Özellik çıkarma: 2448 + 244 + 486 sn.
- GB sonucu şüpheli (RF'den çok düşük, SNR'la düzenli artmıyor, küçük denemede .764 idi). Tahmin: eğitim sayısal olarak kararsız (öğrenme hızı / düzenlileştirme). Doğrulanmadı. Düzeltilirse aşama 1–4'ün tamamında aynı ayarla yeniden koşulacak.

### 2026-12-24 — GB çöküşünün teşhisi
Yerel küçük veri (`--name gbdbg`, 56 tür; aynı tohum düzeni), tur tur doğrulama başarısı:

| Tür başına | Ayar | 25. tur | 50. tur | 100. tur |
|---|---|---|---|---|
| 100 | eski (lr .1) | .736 | .764 | .776 |
| 1000 | eski (lr .1) | .797 | **.392** | .398 |
| 1000 | lr .05 | .817 | .833 | .845 |
| 1000 | l2=1 | .825 | .841 | .844 |
| 1000 | lr .05 + l2=1 + yaprakta ≥100 | .818 | .834 | .848 |

- Sorun yeniden üretildi: eski ayarda veri artınca eğitim 25–50. turlar arasında çöküyor.
- Yeni ayar (son satır) `run_v2.py`'ye işlendi; betikle 1000/tür: doğrulama .848, test .844. 5000/tür ölçeğinde henüz doğrulanmadı.
- Aşama 1–4'ün GB koşuları yeni ayarla yinelenecek (defterde "GB düzeltmesi" hücresi).

### 2026-12-24 — Aşama 1–4: kural ağacı, RF, GB (Colab)
Test doğruluğu (56.000 parça). Süre: yalnız eğitim + tahmin, sn; özellik çıkarma (3178 sn, bir kez) hariç.

| Yöntem | 5000 | 2500 | 1250 | 625 |
|---|---|---|---|---|
| GB (yeni ayar) | .864 (702) | .857 (414) | .849 (279) | .834 (201) |
| CNN (T4) | .860 (4150) | bekliyor | bekliyor | bekliyor |
| RF | .855 (423) | .844 (193) | .832 (101) | .817 (47) |
| Kural ağacı | .331 (10) | .335 (5) | .341 (10) | .343 (2) |

SNR dilimleri (−10…+20 dB, 5'er dB):

| | 5000 | 2500 | 1250 | 625 |
|---|---|---|---|---|
| GB | .64 .81 .89 .94 .96 .96 | .62 .80 .89 .93 .95 .95 | .60 .79 .88 .93 .95 .95 | .58 .77 .87 .92 .94 .94 |
| RF | .62 .79 .88 .93 .95 .96 | .60 .77 .87 .92 .95 .95 | .59 .75 .86 .91 .94 .94 | .56 .74 .85 .90 .93 .93 |
| Kural | .09 .21 .28 .43 .49 .48 | .09 .21 .29 .44 .50 .49 | .09 .21 .29 .44 .52 .50 | .10 .21 .29 .45 .51 .50 |

- GB düzeltmesi 5000/tür ölçeğinde doğrulandı (.515 → .864).
- Her koşu tek tohum; GB, CNN, RF arasındaki 1 puanın altındaki farklarla sıralama kesin sayılmamalı.
- Kalan: CNN 2500 (12/15 turda, kayıt Drive'da), 1250, 625. Colab GPU kullanım hakkı bekleniyor.

### 2026-12-24 — En zor türler (aşama 1, tür başına 5000; test, tüm SNR)
| Tür | GB | RF | CNN | CNN'de en çok karıştığı |
|---|---|---|---|---|
| qam64 | .28 | .29 | .34 | qam256 (.29) |
| qam256 | .39 | .40 | .33 | qam64 (.35) |
| qam16 | .40 | .40 | .45 | qam64 (.19) |
| pi4 | .47 | .48 | .41 | psk8 (.22) |
| qpsk | .51 | .51 | .38 | psk8 (.23) |
| apsk | .54 | .52 | .56 | qam16 (.13) |
| psk8 | .63 | .61 | .33 | qpsk (.25) |
| oqpsk | .67 | .69 | .72 | pi4 (.07) |

- Bu 8 tür tüm hataların GB'de %54'ü, RF'de %51'i, CNN'de %57'si; kalan 48 türün ortalaması .92–.93.
- Diğer: am → cquam (GB .17, RF .18); yalnız CNN'in ilk 10'unda ofdm → fbmc (.21), gfsk → msk (.13).
- Faz sayısı grubunda (qpsk, pi4, psk8) CNN, GB/RF'den zayıf. Tahmin (doğrulanmadı): GB/RF'ye verilen x⁸ özellikleri faz sayısını doğrudan ölçüyor.
- Çözüm denemesi yapılmadı; bütün aşamalar ölçüldükten sonra.

### 2026-12-25 — CNN aşama 2–4; aşama 1–4 tamam (Colab Pro, T4)
| Yöntem (test) | 5000 | 2500 | 1250 | 625 |
|---|---|---|---|---|
| GB | .864 | .857 | .849 | .834 |
| CNN | .860 | .843 | .818 | .786 |
| RF | .855 | .844 | .832 | .817 |
| Kural ağacı | .331 | .335 | .341 | .343 |

| CNN | doğrulama | süre (sn) | SNR dilimleri (−10…+20 dB, 5'er dB) |
|---|---|---|---|
| 2500 | .844 | 2123 | .61 .81 .89 .92 .92 .92 |
| 1250 | .820 | 1143 | .56 .79 .87 .89 .90 .90 |
| 625 | .786 | 626 | .52 .76 .84 .86 .87 .87 |

- Az veride en çok CNN kaybediyor. Uyarı: tur sayısı her boyutta 15, yani 625'te güncelleme adımı 5000'dekinin 1/8'i; veri etkisi ile adım sayısı etkisi ayrılmadı.
- Her koşu tek tohum.
- Sırada: zayıf sinyal aşamaları (5–8).

### 2026-12-25 — Aşama 5: zayıf sinyal (−30…−10 dB, tür başına 5000, Colab T4)
| Yöntem | doğrulama | test | SNR dilimleri (−30…−10 dB, 3,3'er dB) |
|---|---|---|---|
| GB | .126 | .124 | .02 .02 .03 .08 .20 .40 |
| CNN | .116 | .115 | .02 .02 .03 .07 .20 .36 |
| RF | .116 | .115 | .02 .02 .03 .08 .18 .37 |
| Kural ağacı | .027 | .027 | .02 .02 .02 .02 .02 .07 |

- Rastgele tahmin .018. −20 dB altında dört yöntem de rastgeleye yakın (4096 ölçümlük kayıtla).
- Süreler: veri 303/30/58 sn, özellikler 1102/110/222 sn, CNN 4214 sn.
- Tür bazında sonuçlar Drive `rf_v2_weak/*.json` içinde; henüz incelenmedi.
- Aşama 6–8 (2500/1250/625) için karar bekliyor.

### 2026-12-25 — Aşama 5 tür bazında (−30…−10 dB, 5000; bulma/isabet %)
| Tür (üç yöntemin de ilk 15'inde) | GB | RF | CNN |
|---|---|---|---|
| impulse | 47/23 | 45/29 | 43/38 |
| rpulse | 30/36 | 31/35 | 24/37 |
| agile | 29/28 | 29/28 | 35/43 |
| psk31 | 27/30 | 29/29 | 23/14 |
| jsweep | 22/16 | 23/16 | 28/19 |
| ssb | 19/25 | 20/26 | 19/22 |
| pam | 16/23 | 17/23 | 19/13 |
| fmcw | 17/14 | 18/12 | 20/10 |

- Hiçbir tür güvenilir tanınmıyor (en iyisi impulse, bulma %43–47).
- "gürültü" cevabının payı: GB %21, RF %11, CNN %8 (gerçek pay %1,8). GB ve RF'de isabet %4.
- SNR kaydın tamamının ortalama gücüne göre (`signals_v2.make_sample`); darbeli türlerde darbe anındaki güç ortalamadan yüksek, bu onları avantajlı yapar.
- Yalnız GB/RF listesinde dar bantlılar (tone, rtty, fmtone), yalnız CNN listesinde radar dalga biçimleri (lfm, nlfm, stepf, polyph, barker). Nedeni ölçülmedi.

### 2026-12-25 — Uzun kayıt deneyi hazırlandı (D-011)
- `signals_v2.set_length` ve `dataset_v2.py --length`. 4096'lık veri değişiklik öncesiyle birebir aynı (tüm bölmeler, tür başına 20/5/5 örnekle karşılaştırıldı).
- 16384'te dört yöntem yerelde küçük veriyle uçtan uca çalıştı. CNN'in geri yayılım için sakladığı bellek 256'lık grupta ~8,9 GiB (T4 sınırının altında, T4'te denenmedi).
- Colab hücresi not defterinde; henüz çalıştırılmadı.

### 2026-12-25 — Uzun kayıt deneyi sonuçları (−30…−10 dB, tür başına 1250)
| Yöntem | 4096 test | 16384 test | 6 SNR dilimi, 4096 | 6 SNR dilimi, 16384 |
|---|---|---|---|---|
| GB | %11,2 | %19,9 | .02 .02 .03 .07 .18 .36 | .02 .03 .07 .18 .36 .55 |
| RF | %10,5 | %19,2 | .02 .02 .03 .06 .17 .34 | .02 .03 .07 .17 .35 .53 |
| CNN | %6,9 | %10,4 | .02 .02 .02 .04 .10 .21 | .02 .02 .03 .08 .18 .30 |
| Kural | %2,7 | %3,7 | .02 .02 .02 .02 .02 .06 | .02 .02 .02 .02 .04 .11 |

- Dilim genişliği 3,3 dB. GB ve RF'nin 16384 eğrisi 4096'nınkine göre yaklaşık bir dilim sola kaymış: 4 kat uzun kayıt ≈ 3 dB. CNN'de kayma daha az (dilimler arası ara değerle yaklaşık 2–2,5 dB).
- Yorum (ayrıca sınanmadı): en iyi durum olan 6 dB yerine ≈3 dB çıkması eş-fazsız biriktirmeyle uyumlu.
- Veri miktarı ile karşılaştırma (4096, aynı test verisi): 1250 → 5000 örnek GB'yi 11,2 → 12,4 yaptı; kayıt uzunluğu 4 kat olunca 11,2 → 19,9.
- CNN 1250 örnekle geride (5000'de %11,5, 1250'de %6,9). 16384'te doğrulama son turlarda hâlâ oynuyordu (.104 .079 .103 .110).
- 16384 test kümesi ayrı ve tür başına 500 (4096'da 1000).
- Süreler (T4): CNN 996 / 3627 sn; 16384 özellikleri 1783 + 363 + 725 sn.

### 2026-12-26 — Kayıt uzunluğu hesapları ve yeni test hazırlığı (D-012)
- Görselli hesap sayfası: `docs/explain/record_length.html`, https://claude.ai/artifact/Ea9LyXDPzaJFdC3GCpXbno (özel).
- Özellik hesabı süresi (Ryzen 5 3500X, tek çekirdek, 3 tekrarın ortancası): 2048: 3,9 ms; 4096: 6,2 ms; 16384: 21,3 ms; 65536: ≈105 ms. Tipik Pluto hızında geniş sinyal için hesap, dinlemeden uzun sürüyor.
- Üretici ve özellikler 2048 ve 65536'da hatasız, değerler sonlu.
- Yeni hücre not defterinde; küçük veriyle yerelde uçtan uca çalıştı, parçalı/yarıdan devam eden özellik hesabı tek seferlikle birebir aynı. Colab'e özel satırlar yerelde denenmedi. Colab'de henüz çalıştırılmadı.
- Hücre yalnız GitHub'daki mevcut kodu kullanıyor; push gerektirmiyor.

### 2026-12-26 — Kayıt uzunluğu testi sonuçları (D-012)
- Colab'de tamamlandı (8 çekirdek). GB, tür başına 625.
- Zayıf sinyal (−30…−10 dB), 2048/4096/16384/65536: %6,9 / %10,4 / %18,7 / %27,7.
- Normal sinyal (−10…+20 dB), 4096 → 16384: %83,4 → %87,6. qam64 30→38, qam256 35→39, qam16 40→49, pi4 45→50, qpsk 42→45, apsk 48→63, psk8 60→68, oqpsk 62→79.
- Yaklaşık her 4 kat uzunluk 3 dB. Kanvas ve hesap sayfası güncellendi.
- Sıradaki: süzme ve örnekleme hızı kuralı (ilgilenilen en dar ve en geniş sinyal genişliği gerekiyor).

### 2026-12-26 — Süzme kuralına uyan veri (D-013)
- `src/signals_v3.py` ve `--gen v3` eklendi; boş kayıt yok, özellikler 4096/16384/65536'da sonlu. Üretim ≈6 / 28 / 145 ms/kayıt.
- Yerel deneme (GB, tür başına 300): v2 %81,6, v3 %73,9. En çok düşenler: isb 93→61, cquam 75→46, fbmc 91→63, jnoise 73→47, am 59→35. vsb 72→89.
- Yorum (ayrıca sınanmadı): eski veride bant genişliği farkı türü ele veriyordu.
- Not defterine v3 hücresi eklendi (625/tür, 4096 ve 16384, normal ve zayıf); küçük veriyle yerelde çalıştı. Colab'de çalıştırılmadı.

### 2026-12-26 — Süzülmüş veri, Colab sonucu (D-013)
- GB, tür başına 625. Normal (−10…+20 dB) 4096/16384: %76,7 / %81,5. Zayıf (−30…−10 dB): %9,4 / %16,2.
- Bulma %, 4096→16384 (normal): psk31 97→100, bpsk 82→90, nbfm 87→92, wbfm 67→76, qpsk 32→37, psk8 52→60, qam16 30→33, qam64 26→28, qam256 28→33.
- En çok karışan (16384): cquam→tone 31, am→cquam 30, qam64↔qam256 29/25, tone→cquam 24, qpsk→pi4 23, am→tone 22.
- Yerel kontrol: AM'de gücün ortanca %94'ü taşıyıcıda; v3'te AM kayıtlarının ≈%30'unda yan bantlar kesiliyor. Karışıklığın bundan olduğu henüz sınanmadı.

### 2026-12-26 — AM genişlik düzeltmesi (D-013)
- `signals_v3.width()`: baskın taşıyıcı varsa yan bantlar ayrıca ölçülüyor. am/cquam/vsb/mask'ta kesilen kayıt %0; üretici kontrolleri geçti.
- Yerel deneme (GB, 300/tür): %73,9 → %74,5; am 35→41, cquam 46→53, tone 59→71. Karışıklığın yalnız bir kısmı bu kusurdanmış.
- Colab hücresi yeni klasör adlarıyla (`rf_v3b_*`) güncellendi; Colab'de henüz çalıştırılmadı. Sahadaki genişlik ölçümü de aynı kuralı izlemeli.
