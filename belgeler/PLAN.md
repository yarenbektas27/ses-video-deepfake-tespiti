# Proje Planı — Deepfake Manipülasyon Tespiti

## 1. Hedef

Verilen bir ses kaydı veya video için `P(sahte)` olasılığı üreten ikili sınıflandırma sistemi.

- **Ses:** TTS ve ses dönüştürme (VC) ile üretilmiş sahte konuşma
- **Video:** İki tür sahte video
  - **Yüz manipülasyonu:** yüz değiştirme (face-swap) ve dudak senkronu gibi, gerçek bir videonun üzerinde oynanmış olanlar
  - **Tamamen üretilmiş video:** bir metinden veya tek bir fotoğraftan yapay zekâyla baştan üretilmiş olanlar (ör. internette bir siyasetçiye halay çektirilen videolar)
- Hedef, en yüksek doğruluğu kovalamak değil; modelin neye bakarak karar verdiğini ve nerede neden yanıldığını anlamak. Buna rağmen gerçek dünya videolarında makul bir başarı beklenir (Bölüm 7).

**Etiket sözleşmesi (her yerde aynı):** `0 = gerçek`, `1 = sahte`. Bütün skorlar `P(sahte)` anlamına gelir.

**Donanım:** RTX 3050 Laptop, 4 GB VRAM. Önce yerelde çalışılacak, yetersiz kalırsa Colab'e geçilecek.

---

## 2. Klasör yapısı

```
proje1_deepfake/
├── .venv/                        # sanal ortam — içine dosya koyulmaz, git'e girmez
├── .gitignore
├── README.md
├── requirements.txt
│
├── ayarlar/                      # hiperparametreler ve yollar (YAML)
│   ├── ses_veri.yaml
│   ├── ses_klasik.yaml
│   ├── ses_cnn.yaml
│   ├── ses_xlsr.yaml             # XLS-R ince ayarı (Faz 3B)
│   ├── video_veri.yaml           # GenVideo alt kümesi, kare ve yüz ayarları
│   ├── video_klasik.yaml         # FFT + klasik ML
│   ├── video_clip.yaml           # CLIP öznitelikleri + başlıklar
│   └── video_cnn.yaml            # EfficientNet karşılaştırması (5.7)
│
├── araclar/                      # terminalden çalıştırılan script'ler
│   ├── pytorch_gpu_kontrol.py
│   ├── veri_kontrol.py
│   ├── ses_hazirla.py
│   ├── genvideo_ayikla.py        # GenVideo arşivlerinden seçilen videoları çıkarır
│   ├── video_hazirla.py          # video tabloları (biçim bilgileriyle)
│   ├── video_ozellikleri.py      # çözünürlük, kare hızı, süre, bit hızı özeti
│   ├── kare_cikar.py             # videolardan kare şeritleri
│   ├── yuz_cikar.py              # videolardan yüz şeritleri
│   ├── video_bol.py              # train / val / test bölmesi
│   ├── oznitelik_cikar.py        # ses öznitelikleri
│   ├── itw_bol.py                # In-the-Wild'ı konuşmacıya göre ikiye böler (Faz 3B)
│   ├── xlsr_kontrol.py           # XLS-R'ın Colab'de tek kayıtla denenmesi (Faz 3B)
│   ├── ssl_oznitelik_cikar.py    # XLS-R temsilleri (Faz 3B, Colab)
│   ├── ssl_klasik_egit.py        # XLS-R temsili + klasik modeller (Faz 3B)
│   ├── egit_xlsr.py              # XLS-R ince ayarı (Faz 3B, Colab)
│   ├── video_oznitelik_cikar.py  # CLIP ve FFT öznitelikleri
│   ├── egit.py
│   ├── degerlendir.py
│   ├── demo.py                   # Gradio demosu (video ve ses)
│   ├── tahmin_kontrol.py         # demo = ölçülen video sistemi mi (val'de)
│   └── ses_tahmin_kontrol.py     # demo = ölçülen ses sistemi mi (geliştirme yarısında)
│
├── veri/                         # git'e girmez (bolumler/ hariç)
│   ├── ham/                      # indirilen orijinal veri, dokunulmaz
│   │   ├── asvspoof2019/
│   │   ├── in_the_wild/
│   │   ├── celebdf_v2/
│   │   ├── genvideo/             # tamamen üretilmiş videolar (GenVideo-100K'dan alt küme)
│   │   └── gercek_dunya/         # kendi topladığımız test videoları
│   ├── ara/                      # metadata tabloları, kareler, yüz kırpıntıları
│   ├── islenmis/                 # modele girecek son hali
│   └── bolumler/                 # train/val/test listeleri (git'te tutulur)
│
├── defterler/                    # sadece keşif (EDA)
│   ├── 01_ses_kesif.ipynb
│   ├── 02_ses_sessizlik_analizi.ipynb
│   ├── 03_ses_genelleme_teshisi.ipynb    # In-the-Wild'daki ters tahminlerin sebebi
│   ├── colab_ses.ipynb                   # Faz 3B'nin Colab adımları
│   ├── 04_video_kesif.ipynb             # şeritler, yüz kontrolü, filigran, siyah bantlar
│   └── 06_video_frekans_analizi.ipynb   # GAN ve üretici izleri
│
├── kaynak/
│   └── deepfake_tespit/          # asıl kodun paketi
│       ├── __init__.py
│       ├── ayar.py               # ayar yükleme, etiket sabitleri
│       ├── veri_isleme/
│       │   ├── bolme.py          # sızıntısız train/val/test bölme
│       │   ├── ses/
│       │   │   ├── tablo.py      # protokol dosyalarını okuma
│       │   │   ├── on_isleme.py  # yükleme, normalize, sabit uzunluk
│       │   │   └── veri_kumesi.py
│       │   └── video/
│       │       ├── arsiv.py      # arşivden alt küme seçme ve çıkarma
│       │       ├── video_bilgisi.py  # bir videonun biçim bilgileri (PyAV)
│       │       ├── tablo.py
│       │       ├── kareler.py    # kare örnekleme, kare şeritleri
│       │       ├── yuzler.py     # yüz bulma ve kırpma
│       │       ├── bolme.py      # kişi bazlı (Celeb-DF) ve rastgele (GenVideo) bölme
│       │       ├── sbi.py        # Self-Blended Images: gerçek yüzden sahte örnek üretme
│       │       └── bozulmalar.py # sıkıştırma, bulanıklık, yeniden boyutlandırma
│       ├── oznitelikler/
│       │   ├── ses_oznitelik.py  # MFCC, LFCC, spektrogram
│       │   ├── ssl_oznitelik.py  # XLS-R temsilleri
│       │   ├── video_oznitelik.py  # FFT spektrumu
│       │   └── clip_oznitelik.py   # CLIP görüntü öznitelikleri
│       ├── mimariler/
│       │   ├── klasik.py         # SVM, XGBoost vb. (ses ve video ortak)
│       │   ├── ses_cnn.py
│       │   ├── ses_xlsr.py       # XLS-R + katman ağırlıklı havuzlama + sınıflandırıcı
│       │   ├── video_baslik.py   # CLIP üzerindeki küçük sınıflandırıcı başlıklar
│       │   └── video_cnn.py      # EfficientNet-B0 karşılaştırması (5.7)
│       ├── egitim/
│       │   ├── egitici.py
│       │   └── erken_durdurma.py
│       ├── degerlendirme/
│       │   ├── metrikler.py      # AUC, EER
│       │   ├── birlestirme.py    # kare skorları → video skoru, iki dal → son skor
│       │   ├── isi_haritasi.py   # kapatma yöntemiyle kararı etkileyen bölgeler
│       │   └── grafikler.py
│       ├── tahmin/
│       │   ├── video_tahminci.py # tek bir videoyu son sistemle değerlendirir (demo)
│       │   ├── ses_tahminci.py   # tek bir ses kaydını (ya da videonun sesini) değerlendirir
│       │   └── sunum.py          # demoda gösterilen metinler, galeriler, tablolar
│       └── yardimci/
│           ├── tohum.py          # seed sabitleme
│           └── gunluk.py         # log
│
├── testler/
├── modeller/                     # eğitilmiş ağırlıklar — git'e girmez
├── raporlar/
│   ├── grafikler/
│   ├── metrikler/
│   └── deney_gunlugu.md
└── belgeler/
    ├── PLAN.md
    ├── KOD_STANDARTLARI.md       # adlandırma, yorum, sabit ve biçim kuralları
    ├── GERCEK_DUNYA_KUMESI.md    # gerçek dünya test kümesinin toplama yönergesi
    ├── VERI_SETLERI.md
    └── KARARLAR.md
```

Dosyalar ilgili faza gelindiğinde oluşturulur; önceden boş dosya açılmaz.

### Adlandırma ve kod kuralları

Bütün kod **[`belgeler/KOD_STANDARTLARI.md`](KOD_STANDARTLARI.md)** dosyasındaki kurallara göre yazılır: dil ve terim sözlüğü, adlandırma, sabitler, yorum ve docstring biçimi, dosya yapısı, hata yönetimi, notebook ve commit kuralları. Özet:

- Dosya, klasör, değişken ve fonksiyon isimleri Türkçe; **Türkçe karakter yok** (ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u), küçük harf, kelimeler alt çizgiyle (`on_isleme.py`).
- Yorumlar, docstring'ler, belgeler ve commit mesajları Türkçe karakterli ve dil kurallarına uygun.
- Standart dosyalar İngilizce kalır: `requirements.txt`, `README.md`, `.gitignore`, `.venv`, `__init__.py`.
- Kodun içindeki model klasörü `mimariler/`, veri klasörü `veri_isleme/` — üst seviyedeki `modeller/` ve `veri/` ile karışmasın diye.
- Türkçesi zorlama olan ML terimleri (batch, epoch, logit) İngilizce kalır; terimlerin tam listesi kod standartlarındaki sözlükte.

---

## 3. Veri setleri

| Rol | Ses | Video |
|---|---|---|
| Eğitim — yüz manipülasyonu | ASVspoof 2019 LA (train) | Celeb-DF v2 (train) + SBI ile gerçek yüzlerden üretilen sahteler |
| Eğitim — tamamen üretilmiş | — | GenVideo-100K'dan seçilen birkaç üretici + gerçek videolar |
| Test — aynı dağılım | ASVspoof 2019 LA (eval) | Celeb-DF v2 resmi test listesi |
| Test — görülmemiş yöntem | ASVspoof eval'deki A07–A19 | GenVideo'da eğitimde kullanılmayan üreticiler |
| Test — gerçek dünya | In-the-Wild | Kendi gerçek dünya test kümemiz (Deepfake-Eval-2024'e erişim reddedildi) |

- ASVspoof 2019 LA: resmi train/dev/eval bölünmesi var; eval'de eğitimde görülmemiş saldırılar (A07–A19). Train'de 2.580 gerçek / 22.800 sahte.
- Celeb-DF v2: 590 Celeb-real + 300 YouTube-real gerçek, 5.639 sahte video; resmi test listesi var.
- In-the-Wild: 31.779 kayıt, 54 konuşmacı (meta dosyasına göre), %63 gerçek / %37 sahte; yalnızca test için kullanılır.
- **GenVideo-100K:** GenVideo veri setinin hafif sürümü; her sahte kategorisinden 10.000 örnek, lisansı CC-BY-NC-SA-4.0. ModelScope'ta (`cccnju/GenVideo-100K`); tamamı ~280 GB olduğu için yalnızca seçilen üreticiler ve gerçek videoların ilk parçası indirilir (ayrıntılar 4.1'de).
- **Kendi gerçek dünya test kümemiz:** İnternetten toplanan 60–100 kısa video; yaklaşık yarısı gerçek, yarısı sahte. Sahte olduğu kesin olanlar seçilir (yapımcısının "yapay zekâ" diye işaretlediği veya Teyit.org gibi doğrulama sitelerinin sahte dediği videolar). Her videonun kaynağı ve etiket gerekçesi tabloya yazılır. Eğitimde asla kullanılmaz.
- **Deepfake-Eval-2024:** 2024'te sosyal medyada dolaşan gerçek deepfake'lerden oluşuyor. Hugging Face'te kurumsal e-posta ile başvuruyla açılıyor; okul e-postasıyla hemen başvurulur. Onay gelmezse plan bunsuz da yürür. **29 Aralık: başvuru reddedildi, veri plandan çıkarıldı (4.1).**
- FaceForensics++: form gönderildi, onay gelirse yüz eğitim verisine eklenir; gelmezse yok sayılır.
- Eval/test kümeleri sadece en sonda, bir kez kullanılır.

## 4. Kütüphaneler

| Amaç | Kütüphane |
|---|---|
| Derin öğrenme | `torch`, `torchvision` (CUDA 13.2), `timm` |
| CLIP omurgası | `open_clip_torch` |
| Klasik ML | `scikit-learn`, `xgboost` |
| Ses | `librosa`, `soundfile` |
| Video / görüntü | `opencv-python`, `av` (PyAV; video okuma) |
| Veri / ayar | `numpy`, `pandas`, `pyyaml`, `joblib` |
| Görselleştirme | `matplotlib`, `tensorboard` |
| Demo | `gradio` |
| Test | `pytest` |

Her yeni paket kurulduğunda sürümüyle birlikte `requirements.txt`'ye elle eklenir. Sürümler `pip freeze | Select-String "^paket=="` ile ekranda görülüp kopyalanır; `pip freeze > requirements.txt` kullanılmaz (CUDA adresini kaybeder ve PowerShell dosyayı UTF-16 yazar).

---

## 5. Fazlar

| Faz | İçerik | Süre |
|---|---|---|
| **1** | Ortam, klasör yapısı + git, veri edinimi, ses verisini tanıma | ✓ |
| **2** | Ses ön işleme, öznitelikler, metrikler, klasik ML baseline | ✓ |
| **3** | Ses CNN, In-the-Wild ile genelleme testi | ✓ |
| **3B** | Ses: Colab'de XLS-R (temsil + klasik model, ince ayar), In-the-Wild bölmesi | ✓ |
| **4** | Video veri hattı: indirme, tablolar, kareler, yüzler, bölme, gerçek dünya test kümesi | ~1 hafta |
| **5** | Video modelleri: FFT baseline, CLIP + iki dal, SBI, birleştirme | ~1 hafta |
| **6** | Analiz: genelleme, hata analizi, ablasyonlar | ~4 gün |
| **7** | Demo ve rapor | ~3 gün |

**Takvim (yaklaşık bir ay):**

| Hafta | Ses | Video |
|---|---|---|
| 1 | Faz 2'yi bitir (2.4–2.7) | İndirmeleri başlat, Deepfake-Eval başvurusu, gerçek dünya videolarını toplamaya başla |
| 2 | Faz 3 | Faz 4 |
| 3 | — | Faz 5 |
| 4 | Faz 6 (ses kısmı) | Faz 6 (video kısmı), Faz 7 |

Video indirmeleri ve gerçek dünya videolarının toplanması ses fazlarıyla paralel yürür; indirme beklenirken boş durulmaz.

**Kısa vadeli hedefler:**
- 13 Aralık gecesi: Faz 2 biter, Faz 3'e geçilir ✓
- 15 Aralık: Faz 3 biter ✓ (hedeften bir gün önce)
- 16–18 Aralık: Faz 3B ✓ (video bekletiliyor)
- 19 Aralık'tan itibaren: Faz 4
- **Teslim takvimi (28 Aralık):** sunum 4 Ocak (Pazartesi), rapor en geç 8 Ocak
  - 28–31 Aralık: gerçek dünya kümesi (en az 28 video daha); arada raporun Faz 6'dan bağımsız bölümleri (giriş, ilgili çalışmalar, veri, yöntem, ses sonuçları)
  - 31 Aralık: gerçek dünya kümesinin kapatılması (Deepfake-Eval'e erişim 29 Aralık'ta reddedildi; beklenecek karar kalmadı). Küme 1 Ocak gecesi 40 videoyla kapatıldı ✓
  - 1–2 Ocak: Faz 6 (test öznitelikleri, tek seferlik test ölçümü, biçim modelinin test ölçümü) ✓ (2 Ocak gecesi)
  - 2–3 Ocak: analizler ve sunum
  - 5–8 Ocak: raporun bitirilmesi

**Commit kuralı:** Her alt adım (X.Y) bittiğinde commit yapılır ve GitHub'a gönderilir. Mesaj, adım numarası olmadan ne yapıldığını biraz ayrıntıyla anlatır. Ayrıntılar: [`KOD_STANDARTLARI.md`](KOD_STANDARTLARI.md), Bölüm 10.

### Faz 1 — Kurulum ve veriyi tanıma ✓

**1.1 Ortam ✓**
- [x] Python 3.11.9 ile `.venv` oluşturuldu, VSCode'a tanıtıldı (PowerShell ExecutionPolicy: RemoteSigned)
- [x] `torch 2.15.0+cu132`, `torchvision 0.29.2+cu132` kuruldu
- [x] `araclar/pytorch_gpu_kontrol.py` ile doğrulandı: RTX 3050 Laptop, 4.0 GB, cuDNN 9.26, GPU'da matris çarpımı çalışıyor
- [x] Paket listesi `--extra-index-url` satırıyla `requirements.txt`'ye elle yazıldı

**1.2 Klasör yapısı ve git ✓**
- [x] Bölüm 2'deki klasörler oluşturuldu, boş klasörlere `.gitkeep` konuldu
- [x] Repo başlatıldı, `.gitignore` yazıldı (`.venv` ve veri klasörleri dışarıda)
- [x] İlk commit yapıldı, GitHub'a (private) yüklendi

**1.3 Veri edinimi ✓**
- [x] Celeb-DF formu gönderildi; indirme bağlantıları form gönderilir gönderilmez geldi (2026-11-25)
- [x] ASVspoof 2019 LA (`LA.zip`), In-the-Wild ve Celeb-DF v2 indirildi
- [x] Proje paket olarak kuruldu (`pyproject.toml`, `kaynak/deepfake_tespit/__init__.py`, `pip install -e .`); yollar ve sabitler `ayar.py`'de
- [x] Veri `veri/ham/` altına açıldı: `asvspoof2019/`, `in_the_wild/`, `celebdf_v2/`
- [x] `araclar/veri_kontrol.py` ile dosya sayıları doğrulandı (ASVspoof dev/eval klasörlerinde protokol dışı ASV kayıt dosyaları da var: dev 24.986, eval 71.933 dosya)

**1.4 Ses metadata tabloları ✓** — `veri_isleme/ses/tablo.py`, `araclar/ses_hazirla.py`
- [x] ASVspoof protokolleri ve In-the-Wild `meta.csv` aynı sütunlarda iki tabloya dönüştürüldü: dosya kimliği, yol, konuşmacı, saldırı, etiket, bölüm, veri seti
- [x] ASVspoof: 121.461 kayıt, 107 konuşmacı; train 2.580 / 22.800, dev 2.548 / 22.296, eval 7.355 / 63.882 (gerçek / sahte)
- [x] In-the-Wild: 31.779 kayıt, 54 konuşmacı; 19.963 gerçek / 11.816 sahte
- [x] Eksik dosya sayısı iki tabloda da 0; tablolar `veri/ara/ses/` altına kaydedildi

**1.5 Keşifsel analiz ✓** — `defterler/01_ses_kesif.ipynb`, `02_ses_sessizlik_analizi.ipynb`
- [x] Sınıf dengesi: ASVspoof %10 gerçek / %90 sahte, In-the-Wild %63 gerçek / %37 sahte → metrik EER
- [x] Süre dağılımı: train medyanı ~3.2 sn, %90'ı 5.2 sn altında → 4 saniyelik kesit; In-the-Wild kayıtları daha uzun (en uzunu ~25 sn)
- [x] Gerçek/sahte örnek dinleme ve spektrogram karşılaştırması
- [x] Sessizlik analizi: yalnızca baştaki sessizlikle dev AUC 0.74 → sessizlik kırpılacak
- Kararlar sadece train/dev'e bakılarak verildi

**1.6 Karar günlüğü ✓** — [`belgeler/KARARLAR.md`](KARARLAR.md)
- [x] 11 karar gerekçeleri ve kanıtlarıyla yazıldı: etiket sözleşmesi, veri setleri, eval kümesinin kullanımı, verinin konumu, veri bütünlüğü, metrik, kesit uzunluğu, uzatma yöntemi, sessizlik kırpma, In-the-Wild'daki uzun kayıtlar, konuşmacı sayısı

**Faz 1 bitti sayılır:** CUDA çalışıyor; ses verisi indirilmiş ve tablosu doğrulanmış; EDA'da süre ve sessizlik grafikleri var; Celeb-DF formu gönderilmiş.

### Faz 2 — Ses: ön işleme ve klasik ML ✓

**Amaç:** İlk çalışan modeli elde etmek. Ses dosyalarından öznitelik çıkarılır, klasik ML modelleri eğitilir ve dev kümesinde EER ile değerlendirilir.

**Kurulacak paketler:** `xgboost`, `pytest`, `joblib` (scikit-learn 1.5'te kuruldu). Her biri sürümüyle `requirements.txt`'ye eklenir.

**2.1 Ayar dosyaları ✓** — `ayarlar/ses_veri.yaml`, `ayarlar/ses_klasik.yaml`, `ayar.py`
- [x] `ses_veri.yaml`: örnekleme hızı (16 kHz), kesit süresi (4 sn), uzatma yöntemi (tekrar), sessizlik kırpma (açık, 40 dB) — `KARARLAR.md` 7–9
- [x] `ses_klasik.yaml`: öznitelik türü ve parametreleri, model adı ve parametreleri
- [x] `ayar.py`'ye `ayar_yukle(dosya_adi)` fonksiyonu: `ayarlar/` klasöründeki YAML dosyasını okuyup sözlük döndürür
- Script'lerde sabit olarak duran deney parametreleri bu dosyalara taşınır

**2.2 Ön işleme ✓** — `veri_isleme/ses/on_isleme.py`
- [x] `ses_yukle`: 16 kHz, mono, float32
- [x] `tepe_normalize`: en yüksek genlik 1 olacak şekilde ölçekleme; sessiz kayıtta sıfıra bölme olmamalı
- [x] `sessizlik_kirp`: baştaki ve sondaki sessizliği kırpma (ayara bağlı)
- [x] `uzunluk_sabitle`: kısa kaydı tekrar ederek uzatma, uzun kaydı kesme (eğitimde rastgele, testte baştan)
- [x] `on_isle`: yukarıdaki adımları ayar dosyasına göre sırayla uygulayan fonksiyon
- [x] `testler/test_on_isleme.py`: çıktının her zaman tam istenen uzunlukta olduğunu ve sessiz kayıtta hata çıkmadığını doğrulayan testler
- Doğrulama: birkaç kaydın ön işlenmiş hali dinlenir

**2.3 Öznitelik çıkarma ✓** — `oznitelikler/ses_oznitelik.py`, `araclar/oznitelik_cikar.py`
- [x] MFCC (`librosa`), LFCC (doğrusal filtre bankası + DCT, kendimiz kuruyoruz), log-spektrogram (Faz 3 için)
- [x] Delta ve delta-delta öznitelikleri
- [x] İstatistik havuzlama: zamana yayılmış öznitelikleri ortalama ve standart sapmayla tek vektöre indirme
- [x] Script: her bölüm için öznitelik matrisi, etiketler, konuşmacılar ve dosya kimlikleri `veri/islenmis/ses/<öznitelik türü>/` altına `.npy` olarak kaydedilir
- [x] 500 dosyalık deneme: kayıt başına ~1 ms (ilk bölümde işçilerin açılması yüzünden 8 sn) → tam çıkarım birkaç dakika
- [x] Tam çıkarım: LFCC ve MFCC (her biri ~2,5 dakika); satır sayıları protokollerle aynı (train 25.380, dev 24.844, eval 71.237, In-the-Wild 31.779)

**2.4 Metrikler ✓** — `degerlendirme/metrikler.py`
- [x] `eer_hesapla`: EER değeri ve o noktadaki eşik
- [x] `metrikleri_hesapla`: AUC, EER, doğruluk, dengeli doğruluk, F1
- [x] `testler/test_metrikler.py`: elle hesaplanabilen küçük örneklerle doğrulama (mükemmel ayrım → EER 0, rastgele skor → EER ≈ 0.5)

**2.5 Klasik modeller ve eğitim ✓** — `mimariler/klasik.py`, `araclar/egit.py`
- [x] `model_olustur`: `StandardScaler` + model içeren pipeline; lojistik regresyon, SVM, Random Forest, XGBoost
- [x] Sınıf dengesizliği için sınıf ağırlıkları (XGBoost'ta `scale_pos_weight`)
- [x] Script: train kümesinde eğitir, dev kümesinde değerlendirir; modeli `modeller/` altına, metrikleri, kullanılan ayarları ve dev skorlarını `raporlar/metrikler/` altına kaydeder; deney günlüğüne otomatik satır ekler
- [x] `testler/test_klasik.py`: her model geçerli P(sahte) skoru üretiyor ve kolay ayrılabilen veride şanstan iyi ayırıyor
- `klasik.py` video tarafında da kullanılacak (FFT ve CLIP öznitelikleri), bu yüzden sese özgü bir şey içermez

**2.6 Deneyler ✓**
- [x] 2 öznitelik (MFCC, LFCC) × 4 model karşılaştırması: LFCC her modelde açık ara önde (dev EER %3–6, MFCC'de %19–24). En iyi: **LFCC + SVM, dev EER %3,14, AUC 0,996**
- [x] En iyi kombinasyonla sessizlik kırpma açık/kapalı karşılaştırması: kırpma kapalıyken dev EER %3,14 → %0,91. Beklenen sonuç; model sessizlik kısayolunu kullanıyor. Kırpma açık kalıyor, In-the-Wild karşılaştırması Faz 3'te (`KARARLAR.md` 9)
- [x] Her deney `raporlar/deney_gunlugu.md`'ye bir satır olarak yazılır (`egit.py` otomatik yazıyor)

**2.7 Sonuçlar ✓** — `degerlendirme/grafikler.py`, `araclar/ses_klasik_ozet.py`
- [x] Dev sonuç tablosu (`raporlar/metrikler/ses_klasik_ozet.csv`) ve ROC eğrileri (`raporlar/grafikler/ses_klasik_roc_*.png`)
- [x] En iyi model kaydedildi (`modeller/ses_lfcc_svm.joblib`)
- [x] Seçilen öznitelik ve model gerekçesiyle `KARARLAR.md`'ye eklendi (karar 12 ve 13)
- [x] Deney günlüğü, özet tablo ve grafikler commit'lendi
- Eval kümesine hâlâ dokunulmaz

**Faz 2 bitti sayılır:** Metrik testleri geçiyor; 8 kombinasyonun dev sonuçları tabloda; sessizlik deneyinin sonucu yazılmış; en iyi model kaydedilmiş.

### Faz 3 — Ses: derin öğrenme ve genelleme testi ✓

**Amaç:** Log-spektrogram üzerinde küçük bir CNN eğitmek, klasik modelle karşılaştırmak ve seçilen modelleri eğitimde hiç görülmemiş verilerde (ASVspoof eval, In-the-Wild) **bir kez** test etmek. Sessizlik kısayolunun gerçek dünyadaki etkisi burada ölçülür.

**Kurulacak paket:** yok (`torch` Faz 1'de kuruldu).

**3.1 Veri kümesi ve tohum ✓** — `veri_isleme/ses/veri_kumesi.py`, `yardimci/tohum.py`, `ayarlar/ses_cnn.yaml`
- [x] `SesVeriKumesi`: tablodaki bir bölümün kayıtlarını `on_isle` ile işleyip `(dalga, etiket)` çifti olarak verir; eğitimde her epoch rastgele bir 4 saniyelik dilim, değerlendirmede baştan
- [x] Ön işleme her epoch'ta anlık yapılır (diske spektrogram yazılmaz; train için bile birkaç GB tutardı)
- [x] `tohum_sabitle`: `random`, `numpy` ve `torch` tohumlarını sabitler
- [x] `ses_cnn.yaml`: batch, epoch sayısı, öğrenme oranı, erken durdurma sabrı, model kanal sayıları, spektrogram parametreleri
- [x] `testler/test_veri_kumesi.py`

**3.2 Model ✓** — `mimariler/ses_cnn.py`
- [x] Log-spektrogram modelin ilk katmanında, GPU'da hesaplanır (`torch.stft`); LFCC'nin başarısı yüksek frekansların önemli olduğunu gösterdiği için mel değil doğrusal frekans ekseni
- [x] 4 evrişim bloğu (evrişim + batch normalizasyonu + ReLU + havuzlama), global ortalama havuzlama, dropout, tek çıkış (logit)
- [x] `testler/test_ses_cnn.py`: çıktı boyutu, parametre sayısı (~98 bin), sessiz kayıtta sonlu çıktı, geri yayılım

**3.3 Eğitim döngüsü ✓** — `egitim/egitici.py`, `egitim/erken_durdurma.py`, `degerlendirme/kayit.py`, `araclar/egit_cnn.py`
- [x] AMP (4 GB VRAM için), AdamW, `BCEWithLogitsLoss` (sınıf dengesizliği için `pos_weight`)
- [x] Her epoch sonunda dev EER; en iyi model kaydedilir, sabır kadar epoch iyileşme olmazsa eğitim durur
- [x] Epoch kayıpları ve dev EER'leri CSV'ye yazılır (öğrenme eğrisi için)
- [x] `--sinir` ile küçük bir alt kümede hızlı deneme: 2.000 + 2.000 kayıt, 2 epoch → dev EER %9,81; ilk epoch 41 sn (işçilerin açılması ve diskten ilk okuma), ikinci 6 sn
- [x] Sonuç kaydetme ve deney günlüğü fonksiyonları `degerlendirme/kayit.py`'de toplandı; `egit.py` de onları kullanıyor

**3.4 Deneyler ✓**
- [x] CNN, sessizlik kırpma açık: en iyi epoch 10, dev EER %0,00 (AUC 1,0); 14 epoch, 16,8 dk
- [x] CNN, sessizlik kırpma kapalı: en iyi epoch 6, dev EER %0,00 (AUC 1,0); 10 epoch, 12,4 dk
- [x] Dev sonuçları deney günlüğünde
- **Not:** İki CNN de dev'de hatasız. Dev'deki saldırılar (A01–A06) train'dekilerle aynı olduğu için dev artık iki modeli ayırt edemiyor; asıl karşılaştırma 3.5'te. Dev EER epoch'lar arasında dalgalanıyor (ör. kırpma açıkta 4. epoch'ta %3,57), bu yüzden en iyi epoch'un ağırlıkları saklanıyor.

**3.5 Genelleme testi (eval kümelerinin tek kullanımı) ✓** — `araclar/degerlendir.py`, `on_isleme.py`'ye pencereleme, `veri_kumesi.py`'ye `PencereliSesVeriKumesi`
- [x] `--deneme`: kod eval yerine dev'in küçük bir parçasında denenir, test kümelerine bakılmaz
- [x] Dört model: LFCC + SVM ve CNN, her biri kırpma açık ve kapalı
- [x] ASVspoof eval: toplam EER ve saldırı bazında EER (A07–A19; A07 GAN kullanıyor, Bölüm 7)
- [x] In-the-Wild: yalnızca ilk 4 saniye ve kayan pencereler (4 sn pencere, 2 sn adım, pencere skorlarının ortalaması) (`KARARLAR.md` 10)
- [x] Bu adımdan sonra modellerde değişiklik yapılmaz; yapılırsa raporda açıkça yazılır
- **Sonuçlar (EER %):**

  | Model | ASVspoof eval | In-the-Wild ilk 4 sn | In-the-Wild pencereli |
  |---|---|---|---|
  | SVM, kırpma açık | 23,44 | 66,24 | 67,28 |
  | SVM, kırpma kapalı | 11,80 | 80,19 | 81,46 |
  | CNN, kırpma açık | 17,18 | 93,19 | 93,41 |
  | CNN, kırpma kapalı | 19,18 | 86,48 | 87,68 |

- In-the-Wild'da bütün modellerin EER'si %50'nin üstünde, AUC'leri 0,03–0,30: modeller şanstan da kötü, yani gerçek kayıtlara sistematik olarak "sahte", sahtelere "gerçek" diyor. Müller vd. (2022) aynı düzeni bildiriyor: 4 sn log-spektrogram LCNN'de ASVspoof eval %22,3, In-the-Wild %91,1.
- Skorları ters çevirmek (AUC 0,97 gibi görünür) test etiketlerine bakarak karar vermek olur; yapılmayacak.
- Saldırı bazında: A07 (GAN) bütün modellerde kolay (CNN %0,02); A10, A12, A13 ve A17 zor.

**3.6 Teşhis ve düzeltme deneyi ✓** (In-the-Wild sonuçları görüldükten sonra eklendi; raporda böyle belirtilecek)
- [x] `defterler/03_ses_genelleme_teshisi.ipynb`: In-the-Wild gerçekleri ~15 dB daha gürültülü ve daha dar bantlı; CNN onların neredeyse hepsine 1,0 veriyor (`KARARLAR.md` 15)
- [x] `veri_isleme/ses/bozulmalar.py`: gürültü (SNR 10–40 dB), yankı (0,1–0,6 sn), bant sınırlaması (3–7,5 kHz); her biri %50 olasılıkla, iki sınıfa aynı şekilde
- [x] CNN bozulmalı eğitim (kırpma açık): en iyi epoch 10, dev EER %1,03; 17,7 dk
- [x] Beş modelle `degerlendir.py` yeniden çalıştırıldı; ilk dört modelin sonuçları birebir aynı çıktı. Bozulmalı CNN: eval %15,08, In-the-Wild %76,60 (bozulmasız CNN'de %17,18 ve %93,41)
- Bozulma aralıkları literatürdeki tipik değerlerden seçildi, In-the-Wild'a bakılarak ayarlanmadı ve bu deneyden sonra değiştirilmedi
- Not: 16 GB RAM'de notebook ile eğitim aynı anda çalışınca bellek yetmedi; ağır işler sırayla yapılıyor, paralel süreç sayıları 4 ile sınırlı

**3.7 Sonuçlar ✓** — `araclar/ses_genelleme_grafik.py`
- [x] Dev → eval → In-the-Wild tablosu (`raporlar/metrikler/ses_genelleme_ozet.csv`) ve grafiği (`raporlar/grafikler/ses_genelleme_eer.png`)
- [x] `KARARLAR.md`: 9'a gerçek dünya sonucu; 14 (CNN ve klasik model), 15 (ters tahmin ve teşhisi), 16 (bozulmalı eğitim)

**Faz 3 bitti sayılır:** CNN eğitilmiş ve dev sonucu tabloda; dört modelin eval ve In-the-Wild sonuçları tek tabloda; sessizlik kararı gerçek dünya verisiyle doğrulanmış ya da çürütülmüş ve yazılmış.

### Faz 3B — Ses: Colab ile önceden eğitilmiş model (XLS-R) ✓

**Amaç:** Ses modellerini gerçek dünyada çalışır hâle getirmek. Faz 3, sorunun modelin gücünde değil özniteliklerde olduğunu gösterdi (`KARARLAR.md` 15): LFCC ve log-spektrogram, ASVspoof'un tek stüdyodan gelen gerçek kayıtlarının özelliklerine takılıyor. Bu fazda elle tasarlanmış öznitelikler yerine, 128 dilde yüz binlerce saatlik konuşmayla önceden eğitilmiş XLS-R (wav2vec 2.0, 300 milyon parametre) modelinin temsilleri kullanılır. Video tarafındaki CLIP kararıyla aynı fikir.

İki kol var:
- **Klasik kol:** Sınıflandırıcı aynı kalır (LR, SVM, XGBoost), öznitelik LFCC'den XLS-R temsiline geçer.
- **Derin öğrenme kolu:** XLS-R'ın kendisi ince ayarlanır.

**Video bu faz boyunca bekletiliyor.** Arada boşluk olursa yalnızca Faz 4.1'in hafif işleri (arşivleri inceleme, gerçek dünya videolarını toplama) yapılır.

**Nerede çalışılır:**
- **Yerel:** Kod yazımı, testler, klasik modellerin eğitimi (CPU), commit'ler.
- **Colab:** GPU isteyen her şey: XLS-R temsil çıkarma ve ince ayar. Önerilen GPU L4 (24 GB, bf16); yoksa T4 (iki kat yavaş), varsa A100. Veri Colab'e doğrudan indirilir, kod GitHub'dan klonlanır, kalıcı çıktılar Drive'a yazılır.

**Değerlendirme düzeni** (bu fazın en önemli kuralı): ASVspoof eval ve In-the-Wild'ın sonuçlarını Faz 3'te bir kez gördük. Bundan sonraki iyileştirmelerin sonuçları olduğundan iyi görünmesin diye:

| Küme | Kullanım |
|---|---|
| ASVspoof train | Eğitim |
| ASVspoof dev | Eğitim sırasında kayıp ve EER takibi (modelleri artık ayırt edemiyor) |
| In-the-Wild **geliştirme** (konuşmacıların yarısı) | Seçenekler arasında karar. **En fazla 8 karşılaştırma**, hepsi deney günlüğüne yazılır |
| In-the-Wild **test** (diğer yarı) | Yalnızca son modeller, bir kez. Raporun gerçek dünya rakamı |
| ASVspoof eval | Yalnızca son modeller, bir kez |

**Kurulacak paketler:** Colab'de `transformers` (XLS-R için); yerelde de demo için kurulacak (3B.8). Colab'de PyTorch, Colab'in kendi sürümü kalır; `requirements.txt`'deki `torch==...+cu132` satırı orada kurulmaz.

**3B.1 In-the-Wild'ı konuşmacıya göre bölme ✓** — `veri_isleme/bolme.py`, `araclar/itw_bol.py` (yerel)
- [x] `konusmaci_bazli_bol`: konuşmacıları iki gruba ayırır. Aynı kişi iki tarafta olamaz. İki tarafın kayıt sayısı ve gerçek/sahte oranı dengelenir (en kalabalık konuşmacıdan başlayıp hangi taraf eksikse ona ekleyerek). Tohum sabit.
- [x] Obama (3.636 kayıt) gibi büyük konuşmacılar yüzünden tam eşitlik olmayabilir; sapma %5'i geçmemeli
- [x] Çıktı: `veri/bolumler/in_the_wild_gelistirme.csv` ve `in_the_wild_test.csv` (dosya kimliği, konuşmacı, etiket). Git'e girer.
- [x] `testler/test_bolme.py`: konuşmacı çakışması yok, oranlar dengeli, aynı tohumla aynı sonuç
- Sonuç: geliştirme 28 konuşmacı, 15.885 kayıt (%50,0), gerçek oranı %62,6; test 26 konuşmacı, 15.894 kayıt (%50,0), gerçek oranı %63,0; ortak konuşmacı 0

**3B.2 Klasik referans tablosu ✓** — `araclar/degerlendir.py` (yerel)
- [x] `degerlendir.py`'ye In-the-Wild'ı yarılara göre ölçme seçeneği (`--itw-yarisi gelistirme|test`)
- [x] LFCC ile dört klasik model (LR, SVM, RF, XGBoost) ve üç CNN, ASVspoof eval ve In-the-Wild test yarısında ölçüldü
- [x] Tutarlılık: eski modellerin eval sonuçları Faz 3'tekiyle birebir aynı; In-the-Wild test yarısındaki sonuçlar tüm kümedekilere yakın (ör. SVM %66,8'e karşı %67,3)
- **Sonuçlar (EER %, In-the-Wild test yarısı, pencereli):**

  | Model | ASVspoof eval | In-the-Wild test |
  |---|---|---|
  | LFCC + lojistik regresyon | 24,42 | **27,58** |
  | LFCC + SVM | 23,44 | 66,83 |
  | LFCC + XGBoost | 25,10 | 72,88 |
  | LFCC + Random Forest | 27,81 | 76,67* |
  | SVM, kırpma kapalı | 11,80 | 81,27 |
  | CNN | 17,18 | 94,12 |
  | CNN, kırpma kapalı | 19,18 | 88,24 |
  | CNN bozulmalı | 15,08 | 81,45 |

- \* 3B.8'deki ölçümde %76,63 çıktı; nedeni 3B.8'in notunda.
- **Beklenmeyen bulgu:** En basit model (lojistik regresyon), gerçek dünyada açık ara en iyisi: şans seviyesinin altında (%27,6, AUC 0,78), ötekilerin hepsi üstünde. Doğrusal olmayan modeller (SVM, ağaçlar, CNN) "stüdyo sesi = gerçek" bölgesini sıkı biçimde öğrenip gerçek dünyada ters çalışıyor; doğrusal model bunu yapamıyor. Bu sonuç test yarısında görüldüğü için model **seçimi** için kullanılmaz, yalnızca raporlanır; Faz 3B'deki kararlar geliştirme yarısında verilir.

**3B.3 Colab ortamı ✓** — `defterler/colab_ses.ipynb`, `araclar/xlsr_kontrol.py`, `araclar/veri_kontrol.py`'ye `--yalnizca-ses`
- [x] Drive bağlantısı; Drive'da `deepfake_colab/` klasörü (modeller, temsiller, günlükler)
- [x] Repo klonlanır, `pip install -e .` ve `transformers` kurulur; Colab'in paket sürümleriyle testlerin hepsi geçmeli
- [x] Veri Colab'in yerel diskine (`veri/ham/`) alınıp açılır. In-the-Wild Hugging Face'ten indirilir (`mueller91/In-The-Wild`, ~7,6 GB). ASVspoof 2019 LA'nın resmi kaynağı Edinburgh DataShare, Colab'in adreslerinden gelen indirmelere 403 veriyor (tarayıcı kimliğiyle de); bu yüzden bilgisayardaki `LA.zip` (7,12 GB) Drive'a bir kere yüklendi, her oturumda oradan kopyalanır. Arşiv 1 GB'tan küçükse (yarım yükleme, hata sayfası) defter durur.
- [x] `veri_kontrol.py --yalnizca-ses` ve `ses_hazirla.py` çalıştırılır; dosya sayıları yereldekiyle aynı olmalı. In-the-Wild yarıları repodan gelir, yeniden üretilmez.
- [x] `modeller/` ve `raporlar/` klasörleri Drive'a bağlanır (sembolik bağlantı); oturum kopsa da çıktılar kalır. İlk oturumda repodaki dosyalar Drive'a kopyalanır, sonrakilerde Drive'dakilere dokunulmaz.
- [x] GPU kontrolü (`pytorch_gpu_kontrol.py`) ve XLS-R'ın bir kayıtta denenmesi (`xlsr_kontrol.py`: katman sayısı, boyut, süre, GPU belleği)
- Defter yalnızca çalıştırma adımlarını içerir; bütün mantık repodaki script'lerde
- Colab defteri kodu GitHub'dan aldığı için adım iki commit'le kapanır: önce kod (Colab'de çalıştırılabilsin diye), sonra ilk çalıştırmanın gözlemleri
- Sonuç (16 Aralık, L4): 63 testin hepsi Colab'in sürümleriyle de geçti (pandas 2.2.3, scikit-learn 1.6.1; yerelde 3.1.1 ve 1.9.1). Dosya sayıları ve tablolar yereldekiyle aynı. XLS-R (315 M parametre, fp16): 4 sn kayıt 0,02 sn, en yüksek GPU belleği 671 MB; temsil çıkarmada darboğaz CPU tarafı (ses okuma, ön işleme) olacak.
- **3B.5 için not:** scikit-learn sürümleri farklı; `.joblib` modeller sürümler arasında güvenilir taşınmıyor. Klasik modeller hangi ortamda eğitilirse orada değerlendirilir ya da sürüm eşitlenir.

**3B.4 XLS-R temsillerini çıkarma ✓** — `oznitelikler/ssl_oznitelik.py`, `araclar/ssl_oznitelik_cikar.py`, `ayarlar/ses_xlsr.yaml`, `veri_kumesi.py`'ye `TemsilVeriKumesi` (Colab)
- [x] Model: `facebook/wav2vec2-xls-r-300m`, dondurulmuş, fp16
- [x] Her kayıt Faz 2'deki gibi ön işlenir (16 kHz, kırpma, normalize, 4 sn). ASVspoof'ta kaydın başından tek pencere; In-the-Wild'da kaydın tamamını kapsayan pencereler (4 sn, 2 sn adım), pencere temsillerinin ortalaması kaydın temsili (Faz 3'teki pencereli değerlendirmeyle aynı)
- [x] XLS-R'ın 25 çıkışının her biri zaman boyunca ortalanır, sonra **dört katman grubunun ortalaması** saklanır: alt (1–8), orta (9–16), üst (17–24), hepsi (0–24) → kayıt başına 4 × 1.024, float16
  - Plandan sapma: Önce 25 × 1.024 saklanacaktı. Bozulmalı kopyalarla bu ~6 GB tutuyor; Drive'da `LA.zip`'ten sonra ~3,8 GB yer var. 3B.5 zaten yalnızca bu dört grubu karşılaştırıyor; grup ortalamaları ~1 GB tutuyor ve Drive'a sığıyor, böylece oturum koparsa kaybolmuyor.
- [x] Train'in **bozulmalı iki kopyası** (gürültü, yankı, bant sınırlaması, MP3). Bozulma, (tohum, kopya, kayıt sırası) ile kurulan üreteçle yapılır; işçi sayısından bağımsız, her çalıştırmada aynı
- [x] Her parça ayrı dosyaya yazılır (`veri/islenmis/ses/xlsr/`, Colab'de Drive'a bağlı); dosyası olan parça atlanır, kopan oturum kaldığı yerden devam eder. Klasördeki temsiller başka ayarlarla çıkarılmışsa script durur
- [x] Test kümeleri (ASVspoof eval, In-the-Wild test yarısı) yalnızca `--test-kumeleri` ile ve son ölçümde (3B.8) çıkarılır
- [x] Testler: katman grubu ortalaması, batch büyüklüğünden bağımsızlık, pencerelerin kayıtlara göre ortalanması, bozulmalı kopyaların tekrarlanabilirliği, In-the-Wild yarısının seçimi (73 testin hepsi geçiyor)
- [x] Colab'de önce 500 kayıtla süre ölçülür, sonra tam çıkarım (~117 bin kayıt)
- Sonuç (16 Aralık, L4): tam çıkarım 860 sn (~14 dk, ~0,5 birim; plandaki tahmin 1–1,5 saatti). Kayıt başına ASVspoof'ta 6,5–6,7 ms, In-the-Wild'da 11,9 ms. Train ve iki kopyası 25.380, dev 24.844, In-the-Wild geliştirme 15.885 kayıt; hepsi (kayıt, 4, 1.024), toplam ~944 MB

**3B.5 Klasik kol: katman seçimi ve modeller ✓** — `araclar/ssl_klasik_egit.py`, `ayarlar/ses_xlsr.yaml` (`klasik`), `degerlendirme/kayit.py` (yerel, CPU)
- Yerelde çalışılıyor: GPU gerekmiyor, işlem birimi harcanmıyor ve scikit-learn sürümü önceki modellerle aynı (1.9.1; Colab'de 1.6.1). Temsiller Drive'dan `veri/islenmis/ses/xlsr/` altına indirildi.
- Eğitim: ASVspoof train + iki bozulmalı kopyası (76.140 kayıt). Model parametreleri Faz 2'dekilerle aynı (`ses_klasik.yaml`).
- Karar ölçütü **önceden belirlendi**: In-the-Wild geliştirme yarısındaki EER; dev EER yalnızca kontrol için. Eşitlikte daha basit model.
- [x] **Katman aşaması:** dört katman grubu (alt 1–8, orta 9–16, üst 17–24, hepsi 0–24), her biri için lojistik regresyon (4 karşılaştırma)
- [x] **Model aşaması:** seçilen grupta SVM ve XGBoost (2 karşılaştırma; lojistik regresyon katman aşamasından). En iyisi klasik kolun son modeli
  - SVM (RBF) 76.140 kayıtla yarım saatten uzun sürüyor (süre örnek sayısıyla ~1,5–2. kuvvetten artıyor, tek çekirdek); sınıf oranı korunarak seçilen 20.000 kayıtla eğitiliyor. Raporda belirtilecek.
- [x] Toplam 6 karşılaştırma (sınır 8). Script, sınırı aşacak bir çalıştırmayı eğitime başlamadan reddediyor; aynı grup ve model tekrar çalıştırılırsa yeni karşılaştırma sayılmıyor
- [x] Her karşılaştırma deney günlüğüne (model sütununda In-the-Wild geliştirme EER'ı ile) ve `raporlar/metrikler/ssl_klasik_karsilastirma.csv`'ye yazılır
- Not: In-the-Wild'da kaydın temsili, pencere temsillerinin ortalaması (Faz 3'te pencere skorlarının ortalaması alınıyordu)
- Beklenti: LFCC'li en iyi model (lojistik regresyon) In-the-Wild test yarısında %27,6. XLS-R temsilinin bunu belirgin şekilde geçmesi gerekir; geçemezse bu da bir sonuçtur
- `requirements.txt`'ye Faz 2'den beri eksik olan xgboost, joblib ve pytest eklendi; transformers kendi başlığına taşındı
- **Sonuçlar (17 Aralık, EER %):**

  | Grup | Model | Dev | In-the-Wild geliştirme | AUC |
  |---|---|---|---|---|
  | orta | **SVM** (20.000 örnek) | 0,49 | **15,14** | 0,926 |
  | orta | lojistik regresyon | 0,90 | 15,71 | 0,923 |
  | üst | lojistik regresyon | 0,80 | 16,65 | 0,915 |
  | hepsi | lojistik regresyon | 0,64 | 17,09 | 0,913 |
  | orta | XGBoost | 1,02 | 17,63 | 0,909 |
  | alt | lojistik regresyon | 0,94 | 25,97 | 0,825 |

- **Klasik kolun son modeli: XLS-R (orta katmanlar) + SVM.** Önceden konan kurala göre seçildi; lojistik regresyondan farkı 0,6 puan ve 28 konuşmacılık geliştirme yarısında anlamlı olmayabilir, raporda belirtilecek.
- Bulgular: (1) Yalnızca öznitelik değişince aynı lojistik regresyon gerçek dünyada şansın çok altına indi (AUC 0,92). (2) Orta katmanlar en iyi; alt katmanlar açıkça geride. (3) Dev bütün gruplarda %0,6–0,9; dev'e bakılsaydı "hepsi" seçilirdi. (4) LFCC'de ters çalışan SVM, XLS-R temsiliyle en iyi model oldu: 3B.2'deki sorun modelden çok LFCC'nin kısayolu kolay sunmasından kaynaklanıyordu.

**3B.6 Bozulmalara MP3 sıkıştırması ✓** — `veri_isleme/ses/bozulmalar.py` (yerel)
- [x] `sikistir`: kayıt bellekte MP3'e yazılıp geri okunur (`soundfile`, libsndfile 1.2.2; `ffmpeg` gerekmedi). Sıkıştırma düzeyi 0,5–0,9 arasından rastgele; 16 kHz'de yaklaşık 80–24 kbps.
- [x] `rastgele_boz`'a eklendi, aynı olasılıkla (%50). Ayar dosyasında `sikistirma_duzeyi_araligi` yoksa atlanır; eski deneyler aynen tekrarlanabilir.
- [x] Testler: uzunluk korunuyor, yüksek frekanslar azalıyor, sessiz kayıtta hata yok, eski ayarlarda sıkıştırma atlanıyor (63 testin hepsi geçti)
- Filtre derecesi ve sönüm katsayısı aynı adımda sabit olarak tanımlandı
- 3B.4'teki bozulmalı kopyalardan önce yapılır

**3B.7 Derin öğrenme kolu: XLS-R ince ayarı ✓** — `mimariler/ses_xlsr.py`, `araclar/egit_xlsr.py`, `ayarlar/ses_xlsr.yaml` (Colab)
- [x] Model (`mimariler/ses_xlsr.py`): XLS-R 300M; ses özelliklerini çıkaran alt evrişim katmanları dondurulur, 24 transformer katmanı eğitilir. Ham ses modelin içinde, GPU'da normalize edilir (Wav2Vec2FeatureExtractor ile aynı sonuç, testle doğrulandı)
- [x] Üstünde: 25 çıkışın öğrenilen ağırlıklarla toplamı (model hangi katmana ne kadar güveneceğini kendisi öğrenir) → zaman boyunca ortalama → küçük bir sınıflandırıcı (1.024 → 256 → 1). Eğitimden sonra katman ağırlıklarına bakılacak: 3B.5'teki "orta katmanlar en iyi" bulgusuyla örtüşüyor mu?
- [x] Kodlayıcının son katman normalizasyonu donduruldu: transformers 5'te `hidden_states`'in son elemanı bu normalizasyondan önceki çıktı, normalizasyon hesaba girmiyor (testle doğrulandı; davranış transformers sürümüne bağlı, yerelde ve Colab'de 5.24.1)
- [x] Zaman maskeleme (0,05) XLS-R'ın varsayılanına bırakılmadı, ayar dosyasına açıkça yazıldı. Katman atlama (layerdrop) **kapalı**: transformers 5'te atlanan katmanın çıkışı `hidden_states`'e eklenmiyor ve katman ağırlıklı havuzlama bozuluyor (uçtan uca denemede yakalandı; model, katman atlama açıksa hata veriyor, testli)
- [x] İki öğrenme oranı: XLS-R için 1e-5, sınıflandırıcı için 1e-3 (önceden öğrenilmiş bilgi bozulmasın). İlk %10 adımda doğrusal ısınma, sonra sıfıra doğrusal azalma; gradyan normu 1'de kırpılır (`egitim/ince_ayar.py`, testli)
- [x] Batch 16, 4 sn kesit, bf16, 6 epoch; sınıf ağırlıklı kayıp; bozulmalar (MP3 dahil) açık
- [x] Her epoch sonunda: dev EER, In-the-Wild geliştirme yarısında EER (pencereli); satır `raporlar/metrikler/ses_xlsr_ince_ayar_epochlar.csv`'ye yazılır
- [x] Hangi epoch'un kullanılacağı In-the-Wild geliştirme yarısına göre seçilir (1 karşılaştırma; dev doymuş olduğu için). Erken durdurma yok; 6 epoch'un hepsi çalışır
- [x] **`--devam` kaldırıldı.** Optimizasyon durumuyla birlikte bir kayıt noktası ~3,8 GB tutuyor; Drive'da ~2,8 GB boş yer var ve Drive üzerine yazılan dosyaların eski sürümlerini de kotadan sayıyor. Bunun yerine en iyi model eğitim boyunca Colab'in diskine yazılır (`--gecici-klasor`), eğitim bitince bir kez `modeller/`'e (Drive) kopyalanır (fp16, ~0,6 GB). Oturum koparsa eğitim baştan çalıştırılır; Colab Pro+'ın arka planda çalıştırma özelliği bu riski azaltıyor
- [x] Script ve testler: `araclar/egit_xlsr.py`, `testler/test_ince_ayar.py` (küçük bir XLS-R ve sahte seslerle uçtan uca eğitim dahil). Colab defterinde 12. bölüm
- [x] `--sinir 2000 --epoch 1` denemesi: 311,5 milyon eğitilebilir parametre, GPU belleği 8 GB, epoch 1,6 dk
- [x] Tam eğitim (17 Aralık, L4): epoch başına 17,4 dk, toplam 104 dk; GPU belleği 8,6 GB
- **Sonuçlar (EER %):**

  | Epoch | Kayıp | Dev | In-the-Wild geliştirme |
  |---|---|---|---|
  | 1 | 0,066 | 1,08 | 24,01 |
  | 2 | 0,028 | 1,26 | 22,36 |
  | 3 | 0,018 | 0,74 | 20,76 |
  | 4 | 0,015 | 0,44 | 18,33 |
  | 5 | 0,010 | 0,43 | **17,46** |
  | 6 | 0,009 | 0,43 | 17,90 |

- En iyi epoch 5 (In-the-Wild geliştirme %17,46). Klasik kolun en iyisi (XLS-R orta katmanlar + SVM, %15,14) geçilemedi; önceden konan kurala göre ses tarafının en iyi modeli klasik kol. İkisi de 3B.8'de test kümelerinde birer kez ölçülür
- **Katman ağırlıkları neredeyse hiç değişmedi:** 25 katmanın hepsi 0,038–0,041 (eşit pay 0,04); gruplar alt 0,320, orta 0,323, üst 0,317. Son üç katman en düşük (0,038), 9–10 ve 17–19. katmanlar biraz yüksek (0,041), ama farklar küçük. Ağırlıklar doğru grupta (1e-3) eğitiliyordu (testli); 24 katmanın hepsi de eğitildiği için katmanlar göreve uyum sağlıyor ve ağırlıkları değiştirmeye gerek kalmıyor olabilir. Yani ince ayarlı model 3B.5'teki "orta katmanlar en iyi" bulgusunu ne doğruluyor ne çürütüyor; raporda böyle yazılacak
- Tahmini süre: L4'te 3–5 saat; ~6–9 birim
- Beklenti: literatürde yalnızca ASVspoof 2019 LA ile eğitilen XLS-R sistemleri In-the-Wild'da %7–11. Bizim daha basit ve kısa eğitilen sürüm için tahmin %10–25.

**3B.8 Son ölçüm ✓** — `araclar/degerlendir.py` (yerel)
- **Plandan sapma:** Ölçüm Colab yerine yerelde yapılıyor. RTX 3050'nin 4 GB belleği XLS-R'ın fp16 çıkarımına ve ince ayarlı modelin tahminine yetiyor; Colab kurulumu ve veri kopyalaması gerekmiyor. Gerçek süre `--deneme` ile ölçülür
- [x] `degerlendir.py`'ye iki model türü eklendi:
  - `xlsr_orta_svm`: önceden çıkarılmış temsilleri kullanır; kayıtlar temsil dosyasının kimlik listesiyle eşleştirilir (satır sırasına güvenilmez). In-the-Wild temsilleri yalnızca pencereli çıkarıldığı için "ilk 4 sn" testinde ölçülmez, tabloda boş kalır
  - `xlsr_ince_ayar`: kaydındaki ayarlarla kurulur (önceden eğitilmiş ağırlıklar indirilmez, `model_olustur(..., onceden_egitilmis=False)`); bf16 (kart desteklemiyorsa fp16), pencereli testte pencere olasılıklarının ortalaması (eğitimdekiyle aynı)
  - `--modeller` ile yalnızca seçilen modeller çalışır; çıktı adlarına `_kismi` eklenir, tam tablonun üzerine yazılmaz
  - Klasik modellerin pencere ortalaması ortak `pencere_ortalamasi`'na, deneme örneklemesi `sinif_oraniyla_ornekle`'ye geçti (aynı 300 kaydı seçtiği doğrulandı). `grup_adlari` ortak modüle (`ssl_oznitelik.py`) taşındı
- [x] Test temsilleri yerelde çıkarıldı: `ssl_oznitelik_cikar.py --test-kumeleri` (ASVspoof eval 71.237 kayıt 1.512 sn, kayıt başına 21 ms; In-the-Wild test yarısı 15.894 kayıt 561 sn). Temsillerin pencere ortalaması float32 (3B.7); geliştirme temsilleriyle fark yalnızca float16 yuvarlamasında
- [x] İnce ayarlı model Drive'dan `modeller/`'e indirildi (602 MB)
- [x] `degerlendir.py --deneme --modeller xlsr_orta_svm xlsr_ince_ayar`: kod çalışıyor, dev sonuçları eğitimdekilerle tutarlı (XLS-R + SVM %0,37, ince ayarlı %0). Ama ince ayarlı model 300 kayıtta 67 sn sürdü (eval için 4 saatten fazla)
- [x] **Neden:** GPU belleği 4.613 MB'a çıkıyordu (kart 4.096 MB); fazlası Windows'un paylaşımlı sistem belleğine taşıyor ve işlem ~10 kat yavaşlıyordu. float32 ağırlıklar (1,26 GB), karışık hassasiyetin yarım kopyaları ve batch 32 birlikte sığmıyordu. **Çözüm:** ağırlıklar GPU'da doğrudan bf16 (0,6 GB), batch 16: bellek 2 GB, kayıt başına 194 ms'den 20 ms'ye. Ağırlıkları bf16'ya çevirmenin skorlara etkisi, aynı denemenin float32 ağırlıklı skorlarıyla karşılaştırılarak ölçülür
- [x] İki yeni model ASVspoof eval ve In-the-Wild test yarısında **bir kez** ölçüldü (18 Aralık, `degerlendir.py --itw-yarisi test`); eski modeller aynı çalıştırmada yeniden hesaplandı. Sonuçlar `raporlar/metrikler/genelleme_*_itw_test.csv`
- [x] İnce ayarlı model yerelde çalışıyor (bu ölçüm yerelde yapıldı); demo için hazır
- [ ] **Referans (isteğe bağlı):** Hugging Face'teki hazır, ASVspoof 2019 LA ile eğitilmiş bir XLS-R modeli (ör. W2V2-AASIST) aynı test yarısında çalıştırılır (lisansı kontrol edilir). Kendi modelimiz yerine değil, "literatürün en iyisi bu veride ne yapıyor" sorusu için. Zaman kalırsa Faz 6'da
- **Sonuçlar (EER %, AUC parantez içinde):**

  | Model | Dev | ASVspoof eval | In-the-Wild test, ilk 4 sn | In-the-Wild test, pencereli |
  |---|---|---|---|---|
  | LFCC + lojistik regresyon | 5,92 | 24,42 | 26,37 | 27,58 (0,784) |
  | LFCC + SVM | 3,14 | 23,44 | 65,71 | 66,83 (0,281) |
  | CNN bozulmalı | 1,03 | 15,08 | 80,13 | 81,45 (0,116) |
  | **XLS-R orta katmanlar + SVM** | 0,49 | **5,20** (0,988) | — | **12,55** (0,944) |
  | XLS-R ince ayar | 0,43 | 10,83 (0,963) | 14,18 (0,933) | 12,79 (0,945) |

  XLS-R + SVM'nin In-the-Wild temsilleri yalnızca pencereli çıkarıldığı için "ilk 4 sn" sütunu boş. Bütün modeller `genelleme_eer_itw_test.csv`'de.
- **Bulgular:**
  - Ses tarafının son modeli XLS-R + SVM; LFCC + SVM'nin In-the-Wild test yarısındaki EER'ı %66,8'di, XLS-R temsiliyle %12,6'ya indi. Önceki en iyi sonucun (LFCC + lojistik regresyon, %27,6) yarısından az.
  - Seçim geliştirme yarısında yapılmıştı (SVM %15,14, ince ayar %17,46). Test yarısında iki model neredeyse aynı (%12,55 ve %12,79, AUC 0,944 ve 0,945); geliştirme yarısındaki 2,3 puanlık fark test yarısında görülmedi. İkisi de test yarısında geliştirme yarısından iyi. Yarılar konuşmacıya göre ayrıldığı için iki yarının zorluğu farklı olabilir.
  - ASVspoof eval'de fark büyük: SVM %5,20, ince ayar %10,83. Saldırı bazında: ince ayar A11'de %25,38 (SVM %11,22), A10'da %30,94 (SVM %18,95), A07'de %6,01 (SVM %0,73).
  - Eski modellerin zorlandığı A12, A13 ve A17'yi XLS-R çözdü (SVM'de %2,87, %0,09 ve %0,32; LFCC + SVM'de %58,76, %33,48 ve %28,37). A10 (WaveRNN) iki XLS-R modeli için de en zor saldırı.
  - Beklenti tutuyor: literatürde ASVspoof 2019 LA ile eğitilen XLS-R sistemleri In-the-Wild'da %7–11, bizim tahminimiz %10–25'ti.
- **Not (Random Forest):** Random Forest'ın In-the-Wild pencereli EER'ı 3B.2'de %76,67, bu ölçümde %76,63 çıktı (lojistik regresyonun AUC'si de 0,7843 → 0,7842). Neden: 3B.7'de klasik modellerin pencere ortalaması ortak `pencere_ortalamasi`'na geçti ve bu fonksiyon skorları float32'de ortalıyordu. Random Forest'ın skorları ağaç sayısının katları olduğu için çok sayıda eşit skor var; float32 yuvarlaması bunların bir kısmının sırasını değiştiriyor. Test kümesi ikinci kez kullanılmasın diye ölçüm tekrarlanmadı; tabloda 3B.8'in değeri duruyor. Fonksiyon 3B.9'da düzeltildi: float64 skorlar float64 ortalanıyor (eski hesapla birebir aynı sonucu verdiği testle gösterildi), temsiller yine float32. Commit `b70306d`'nin mesajındaki "eski modellerin sonuçları 3B.2 ile aynı" ifadesi bu yüzden tam doğru değil.

**3B.9 Sonuçlar ve teşhis tekrarı ✓**
- [x] Son tablo 3B.8'de. `ses_genelleme_grafik.py` In-the-Wild test yarısına ve iki XLS-R modeline geçti (`genelleme_eer_itw_test.csv`); Faz 3'ün tüm kümedeki sonuçları `genelleme_eer.csv`'de kalıyor. İnce ayarın dev EER'ı Colab'de Drive'a yazılan `ses_xlsr_ince_ayar.yaml`'dan okunuyor; bu dosya ve epoch tablosu repoya alındı
- [x] `03_ses_genelleme_teshisi.ipynb`'ye "Tekrar: XLS-R modelleri" bölümü eklendi (test yarısı skorları; sınıf başına ortanca skor ve 0,5'in üstünde "sahte" denilen pay, histogram, gerçekler içinde gürültü ve bant genişliğiyle Spearman). Sonuçlar:
  - Ters tahmin kalktı. 0,5 eşiğinde "sahte" denilen gerçek kayıtlar: CNN %97,5, LFCC + LR %91, XLS-R + SVM %17, ince ayar %1. Sahtelerde: %19, %98, %91, %58
  - LFCC + LR'nin iyi EER'ı yalnızca sıralamadan geliyor; iki sınıfın skor ortancası da ~1,0
  - İnce ayarlı modelin skorları uçlarda; sahtelerin üçte biri kadarına emin biçimde "gerçek" diyor, 0,5 eşiği ona uymuyor. SVM'de 0,5 dengeli
  - Gerçek kayıtlar içinde XLS-R + SVM'nin skoru gürültü tabanıyla artıyor (Spearman 0,43, ince ayarda 0,23): gürültü kısayolunun izi kalmış, ama skorlar tavana yapışmıyor
- [x] Deney günlüğüne ince ayarın satırı (Colab'de Drive'daki günlüğe yazılmıştı) eklendi
- [x] `pencere_ortalamasi` skorları float64 tutuyor (3B.8'in Random Forest notu); testli
- [x] `KARARLAR.md`: In-the-Wild bölmesi ve değerlendirme düzeni (19), ses özniteliği olarak XLS-R ve katman seçimi (20), ses tarafının son modeli (21)
- [x] README baştan güncellendi (18 Aralık): veri setleri, değerlendirme düzeni, ses ve video yöntemleri, şimdiye kadarki sonuçlar (test ve model seçimi ayrı tablolarda), bulgular, komutlar, durum tablosu
- [x] README'deki XLS-R test sonuçları dolduruldu

**Faz 3B bitti sayılır:** In-the-Wild bölmesi commit'lenmiş; iki kolun son modeli seçilmiş ve test yarısında bir kez ölçülmüş; son tablo, grafik ve kararlar yazılmış; ince ayarlı model yerelde çalışıyor.

**Takvim ve maliyet:**

| Gün | Adımlar | Colab |
|---|---|---|
| 1 | 3B.1, 3B.2, 3B.6 (yerel); 3B.3 (Colab kurulumu) | ~1 birim |
| 2 | 3B.4, 3B.5 | L4, ~2 saat, ~4 birim |
| 2–3 | 3B.7 | L4, ~5 saat, ~9 birim |
| 3 | 3B.8, 3B.9 | ~1 birim |

Toplam ~3 iş günü, ~15 işlem birimi (100 birim ≈ 10 dolar; oranlar zamana göre değişebiliyor).

**Riskler:**
- L4 bulunamazsa T4'te ince ayar ~2 kat sürer; batch 8'e düşürülür.
- In-the-Wild geliştirme yarısında çok seçenek denenirse ona da aşırı uyum olur; karşılaştırma sayısı önceden sınırlandı (en fazla 8).
- Colab oturumu kopabilir. Kaldığı yerden devam etmek Drive kotasına sığmadığı için (3B.7) eğitim baştan çalıştırılır; epoch tablosu Drive'da olduğu için ne kadar ilerlendiği kaybolmaz. Arka planda çalıştırma açılarak tarayıcıya bağlı kopmalar önlenir.
- Yeni modeller de In-the-Wild'da beklenenden kötü çıkarsa sonuç yine raporlanır; o durumda teşhis tekrarı (3B.9) nedeni gösterir.

### Faz 4 — Video veri hattı

**Amaç:** İki tür sahte videoyu (yüz manipülasyonu ve tamamen üretilmiş) aynı tabloda toplamak; her videodan hem yüz kırpıntısı hem tam kare çıkarmak.

**Kurulacak paketler:** `opencv-python` (boyutlandırma, JPEG, yüz bulma) ve `av` (PyAV; video okuma). Sürümleriyle `requirements.txt`'ye eklenir.

**4.1 Veri edinimi** (Hafta 1'de, ses fazlarıyla paralel)

*GenVideo-100K — seçilen dosyalar:*

| Rol | Dosya | Boyut | Tür |
|---|---|---|---|
| Eğitim | `SVD.tar.gz` | 6,4 GB | fotoğraftan video |
| Eğitim | `OpenSora.tar.gz` | 1,8 GB | metinden video |
| Eğitim | `Latte.tar.gz` | 3,9 GB | metinden video |
| Eğitim | `pika.tar.gz` | 5,9 GB | metinden video |
| Test (görülmemiş üretici) | `SEINE.tar.gz` | 3,6 GB | fotoğraftan video |
| Test (görülmemiş üretici) | `ZeroScope.tar.gz` | 2,4 GB | metinden video |
| Gerçek videolar | `Real_part_aa` | 32,2 GB | gerçek (3 parçanın ilki) |

- İndirilmeyenler: VideoCrafter (15,4 GB), SD (16,1 GB), DynamicCrafter (16,6 GB), I2VGEN_XL (3 parça, 64,8 GB), `Real_part_ab` ve `Real_part_ac`. Sayfadaki `git clone` komutu her şeyi (~280 GB) indirdiği için kullanılmaz.
- Doğrudan indirme bağlantısı kalıbı (IDM veya tarayıcı):
  `https://modelscope.cn/api/v1/datasets/cccnju/GenVideo-100K/repo?Revision=master&FilePath=<dosya adı>`
- Arşivler OneDrive dışındaki bir klasöre indirildi (bilgisayarda `İndirilenler\GEN100K`). **Plandan sapma:** Arşivler tamamen açılmıyor (~56 GB ve geçici ~100 GB yer gerekirdi). `araclar/genvideo_ayikla.py` her arşivi okuyup yalnızca seçilen videoları `veri/ham/genvideo/<üretici>/` altına çıkarıyor; geçici yer gerekmiyor.
- `Real_part_aa`, tek bir arşivin bölünmüş ilk parçası ve sonu kesik. Python'un `tarfile` modülü kesik yerde hata veriyor; script son videoyu (verisi eksik olabilir) atlıyor, öncekiler sağlam (testli).
- Diskte yer kalmazsa Latte ve pika çıkarılır (sahte videolar ~14 GB'a düşer).

*Adımlar:*
- [x] Seçilen dosyaların indirilmesi başlatıldı (IDM, 2026-12-13)
- [x] Yedi arşivin hepsi tam inmiş (boyutlar sayfadakilerle aynı; sayfa GB'ı 10⁹ bayt sayıyor). C diskinde 122 GB boş
- [x] Arşivlerin yapısı: her birinde tek klasör (`train_<üretici>/`, gerçeklerde `Real/`), içinde düz mp4 dosyaları. OpenSora'da 10.000 video
- [x] `veri_isleme/video/arsiv.py` ve `araclar/genvideo_ayikla.py`: videoları listeler, ada göre sıralayıp `TOHUM` ile rastgele seçer, yalnızca seçilenleri çıkarır. Hedefte aynı boyutta dosyası olan video atlanır (kaldığı yerden devam); çıkarmadan sonra diskte 20 GB'tan az yer kalacaksa durur. Seçim listesi `veri/bolumler/genvideo_secim.csv`'ye yazılır (git'te). Sayılar `ayarlar/video_veri.yaml`'da. Testler: `testler/test_arsiv.py`
- [x] Önce yalnızca OpenSora ile denendi: 2.000 video, 0,36 GB, 20 sn
- [x] Çıkarılan 22.000 videonun hepsinin çözünürlüğü, kare hızı, süresi, kodeği ve bit hızı ölçüldü (elle bakmak yerine). **Biçim tuzağı gerçek çıktı** (`KARARLAR.md` 17). İlk ölçüm OpenCV'yleydi; gerçeklerin süre, kare hızı ve bit hızı değerleri yanlış çıktı (4.3) ve PyAV ile yeniden ölçüldü: gerçek videolar ~10 sn (10,0–10,2), ortalama 29 kare/sn (24–48,7, değişken), çoğu 640x360, medyan 669 kbps; sahteler 2–3,6 sn, çoğu 7–8 kare/sn, 256x256–1024x576, 604–1.497 kbps. Yalnızca süreye bakan bir kural bile iki sınıfı neredeyse ayırırdı. 137 sahte video (%0,6) okunamıyor (dosyanın sonu eksik ya da OpenCV'nin açamadığı kodek); veri setinde de böyle. ZeroScope'un %19'u 16x576 görünüyor, 4.6'da gözle bakılacak
- [x] Üretici başına 2.000 sahte (toplam 12.000, ~4,9 GB) ve 10.000 gerçek video (9,42 GB) çıkarıldı; toplam ~8 dakika. `Real_part_aa`'da 34.493 sağlam video var. Seçim listesi commit'lendi. Arşivler, 4.2–4.4 bitene kadar silinmez (seçimi değiştirmek gerekebilir)
  - `Real_part_aa` (30 GB) 26 Aralık'ta disk yeri için silindi (Kinetics'e yer açmak için). 4.2–4.4 bitmişti ve seçim listesi git'te; seçilen 10.000 gerçek video `veri/ham/genvideo/` altında duruyor. Gerekirse arşiv Hugging Face'ten yeniden indirilebilir. Üreticilerin arşivleri duruyor
- [x] OneDrive kontrolü: `veri/ham` (~39 GB, 182.630 dosya) diskte duruyor, yalnızca bulutta tutulan dosya yok
*Deepfake-Eval-2024 — başvuru ve indirme (reddedildi, plandan çıkarıldı):*

- Sayfa: https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024 (açıklamalar: https://github.com/nuriachandra/Deepfake-Eval-2024)
- 2024'te sosyal medyada dolaşan ve elle etiketlenmiş gerçek/sahte medyadan oluşuyor: 45 saat video, 56,5 saat ses, 1.975 görüntü. Bize video ve ses kısmı lazım.
- Erişim kapalı: Hugging Face hesabıyla giriş yapılıp form doldurulur, başvuru elle onaylanır. Onay süresi belli değil.
- Kullanım koşulu: veri yalnızca tespit araştırması için; üretici model eğitmek yasak. Bizde yalnızca **test** için kullanılır, eğitime hiç girmez.

Form alanları:

| Alan | Yazılacak |
|---|---|
| Institutional email address | Okulun verdiği `.edu.tr` uzantılı e-posta (kişisel Gmail değil) |
| Country | Turkey |
| Specific date | Başvuru günü |
| I want to use this model to | Aşağıdaki metin |
| Link to a verifiable source | Proje reposu ve danışman hocanın akademik sayfası (aşağıda) |

"I want to use this model to" metni:
```
Evaluate a deepfake detection system developed as a university course project, supervised by Assoc. Prof. Dr. Serkan Savaş. The dataset will be used only as a held-out test set to measure how well our audio and video detectors generalize to real-world deepfakes. It will not be used for training, redistribution, or developing generative models.
```

"Link" alanı:
```
https://github.com/yarenbektas27/ses-video-deepfake-tespiti (project repository)
https://kariyer.kku.edu.tr/akademik/default.aspx?sicil=A-5566 (supervisor: Assoc. Prof. Dr. Serkan Savaş)
```

Başvurudan önce:
- [x] Proje reposu public yapıldı
- [x] Repo gizli sekmede, giriş yapmadan açılıyor
- [x] Repo açıklaması ("About") yazıldı: `Yapay zekâ ile ses ve video deepfake tespiti — üniversite proje çalışması. (Audio and video deepfake detection — university project)`
- [x] Repoda veri veya gizli bilgi olmadığı kontrol edildi

Başvuru ve sonrası:
- [x] Form gönderildi (2026-12-13)
- [x] Bekleme: 20 ve 28 Aralık'ta kontrol edildi (Hugging Face → Settings → Gated repositories), ikisinde de **pending**. 28 Aralık'ta son tarih 31 Aralık akşamı olarak kararlaştırıldı ve veri setinin Hugging Face sayfasında (Community) hatırlatma açıldı
- [x] **Sonuç: reddedildi** (29 Aralık'ta görüldü; durum **rejected**). Neden bildirilmedi. Veri setinin sayfasına göre erişim yalnızca deepfake tespiti üzerine çalışan kişi ve kurumlara açılıyor; eksik ya da soruyu doğrudan karşılamayan yanıtlar reddediliyor ve yanıtlar sonradan düzenlenemiyor. Yeniden başvuru yolu yok
- **Veri plandan çıkarıldı** (`KARARLAR.md` 32). Erişimi olan birinden dosyaları almak, yazarların ret kararının etrafından dolanmak olacağı için düşünülmedi. Onaydan sonraki adımlar (dosya listesi, indirme, etiket tablosu, ses kısmının Faz 6'da kullanılması) yapılmadı. Gerçek dünya testi yalnızca kendi topladığımız kümeyle yapılır
- Raporda (sınırlılıklar): "Deepfake-Eval-2024'e erişim için başvurdum (13 Aralık), başvuru reddedildi (29 Aralık). Bu yüzden gerçek dünya değerlendirmesi kendi topladığım kümeyle sınırlı; ses tarafında In-the-Wild dışında ikinci bir gerçek dünya testi yok."

*Diğer:*
- [x] Kendi gerçek dünya test kümesi toplanmaya başlanır (Bölüm 3). Yönerge: [`belgeler/GERCEK_DUNYA_KUMESI.md`](GERCEK_DUNYA_KUMESI.md) (etiket kuralları, içerik dengesi, kayıt); tablo `veri/bolumler/gercek_dunya.csv`, videolar `veri/ham/gercek_dunya/` (repoya girmez)
  - [x] İndirme aracı: yt-dlp (`requirements.txt`). Üreticilerin sayfalarındaki videolar tarayıcıdan "Videoyu farklı kaydet" ile
  - [x] Kontrol script'i: `araclar/gercek_dunya_kontrol.py` (`veri_isleme/video/gercek_dunya.py`, testli). Tabloyu (sütunlar, etiketler, içerik türleri, adresler, tarihler; virgül ya da noktalı virgül), dosyaları (eksik, fazla, sayfa kaydedilmiş, uzantı biçime uymuyor, video açılmıyor) ve dengeyi (sınıflara göre içerik, platform, filigran, kodek) denetler; yönergenin kapatma listesini değerlendirir. Biçim bilgilerini `veri/ara/video/gercek_dunya_bilgileri.csv`'ye yazar. Modeli çalıştırmaz
  - [x] Yönerge güncellendi: `insan` içerik türü, platform ve kodek dengesi (kodek sınıfla örtüşmesin diye), indirme adımları, WebM uzantısı, Reddit kuralı, resmi kaynaklardan en fazla 5 video ve en az üç üretici, "model çalıştırılmadan önce kapatılır"
  - 20–21 Aralık: 5 video (resmi sayfalardan; Veo 2, Hailuo 2, Kling 1)
  - 23 Aralık: 5 gerçek video (gd_006–gd_010), TikTok'ta 2020–2021'de yayınlanmış. Sahtelerin içerik türleriyle eşlendi: konuşan kişi, keman çalan sanatçı, karlı dağda kayan sporcu, şehir (`sokak`), kedi. Yayın tarihleri video numarasıyla da doğrulandı (TikTok video numarasının ilk 32 biti yüklenme zamanı). TikTok'un indirme düğmesiyle indirildi: hepsi H.264 ve hepsinde yer değiştiren TikTok filigranı var; yönergedeki "TikTok çoğunlukla H.265" bilgisi düzeltildi
  - Durum: 10 video (5 gerçek, 5 sahte), hata yok. Eksikler: yüz manipülasyonu (`yuz`) hiç yok; `sokak` türünde sahte yok; platform sınıfla örtüşüyor (gerçeklerin hepsi TikTok'tan, sahtelerin hiçbiri). Sıradaki: TikTok'tan yapay zekâ olduğu açıkça belirtilmiş sahteler, sonra yüz manipülasyonu ve YouTube'dan gerçekler
  - 24 Aralık – 1 Ocak: 30 video daha (gd_011–gd_040). Her videonun kareleri ve kanıtı eklenmeden önce kontrol edildi. Alınmayanlar (kural gereği): çizgi film tarzı üretilmiş bir kedi videosu ("çizgi film = sahte" kısayolu), film sahnelerine Reface uygulamasıyla yapılmış bir yüz değiştirme (görsel efektler ve muhtemelen özel bir kişinin yüzü), oyun motoruyla yapılmış bir bilgisayar grafiği (ne gerçek ne yapay zekâ), araya yazı kartları giren bir tanıtım videosu, özel bir kişinin montaj videosu, gerçek dışı öğe içeren (oyuncak ayılardan elbise) üretilmiş bir video
  - Kanıt türleri: YouTube'un 'Yapay zeka' etiketi; YouTube'un "Bu içerik nasıl oluşturuldu?" bölümündeki OpenAI bilgisi (videonun içine gömülü üretici bilgisi); yapımcının kendi kanalı ve açıklaması (ör. gd_033 ve gd_039); Sora filigranı; 2022 öncesi yayın tarihi; kurumun resmi kanalı
  - Başta ya da sonda kart, yazı, muhabir çekimi ya da kamera kayması olan videolarda `aralik` kullanıldı (7 video). gd_039'da ~48. saniyede yüzün gerçek sahibi gösteriliyor; aralık onu dışarıda bırakıyor
  - 1 Ocak'ta TikTok'un indirme düğmesi video yerine boş bir JSON dosyası verdi (iki farklı videoda). yt-dlp'yle indirmek gerçeklerle (gd_006–010) farklı bir yol olacağı için kullanılmadı; TikTok'tan sahte alınamadı, sahteler YouTube'dan alındı
  - [x] **Küme 1 Ocak'ta 40 videoyla kapatıldı** (`veri/bolumler/gercek_dunya_kapanis.yaml`; SHA-256 repodaki koddan yeniden hesaplandı, aynı; CRLF satır sonlarında da aynı): 20 gerçek, 20 sahte (15 üretilmiş, 5 yüz). İçerik iki sınıfta aynı (hayvan 4, insan 5, konuşan kişi 7, sokak 4); filigran iki sınıfta 10 var / 10 yok; kodek iki sınıfta 18 H.264 / 2 VP9. Sahte üreticiler: Sora 5, Veo 3, Hailuo 2, Kling 2, DeepFaceLab 1, bilinmiyor 7. Kalan farklar: platform (TikTok'tan yalnızca gerçek; resmi üretici sayfaları yalnızca sahte; Commons yalnızca gerçek; YouTube 13 gerçek / 15 sahte) ve süre (ortanca 32 sn'ye 10 sn; model 2–4 sn'lik pencere aldığı ve sahtelerin hemen hepsi 4 sn'den uzun olduğu için etkisi küçük). Hedef 60–100 videoya zaman yetmedi; raporda sınırlılık
  - [x] Ön işleme hattı ve kapanış (21 Aralık, testli; 1–2 Ocak'ta gerçek videolarda çalıştırıldı):
    - Tabloya isteğe bağlı `aralik` sütunu (`12-20` ya da `0:12-0:20`): videonun yalnızca bir kısmı sahteyse kareler bu aralıktan alınır. Pencere aynı kuralla seçilir, aralığın içine sığdırılır; aralık yoksa sonuç eskisiyle aynı (`kareler.videonun_penceresi`)
    - Kontrol script'i hata yoksa ön işleme tablosunu yazar (`veri/ara/video/gercek_dunya_tablo.csv`; öteki veri setlerinin sütunları, bölüm `test`). `--kapat` bütün koşullar sağlanıyorsa kümeyi kapatır: tarih, satır sayısı ve tablonun SHA-256 özeti `veri/bolumler/gercek_dunya_kapanis.yaml`'a yazılır. Özet, tablonun dosyadan okunmuş hâlinden hesaplanır; ayırıcı (virgül, noktalı virgül) ve BOM özeti değiştirmez
    - `kare_cikar.py` ve `yuz_cikar.py`'ye `--veri-seti`: gerçek dünya ayrı işlenir, durumlar `kare_bilgileri_gercek_dunya.csv` ve `yuz_bilgileri_gercek_dunya.csv`'ye yazılır; Celeb-DF ve GenVideo'nun durum tablolarına dokunulmaz (sahte veriyle denendi, iki tablo bayt bayt aynı kaldı)
    - `clip_oznitelik_cikar.py --veri-seti gercek_dunya --test-kumeleri`: yalnızca küme kapatıldıysa ve tablo kapanıştaki hâliyle aynıysa çalışır
    - Adımlar yönergenin 6. ve 7. bölümünde
- [x] `veri_kontrol.py`'ye GenVideo klasörlerinin dosya sayıları eklendi (üretici başına 2.000, gerçek 10.000). Gerçek dünya kümesi eklendiğinde o da eklenecek (Deepfake-Eval çıkarıldı)

**4.2 Tablolar ✓** — `veri_isleme/video/tablo.py`, `araclar/video_hazirla.py`
- [x] İki veri seti aynı sütunlarda ayrı tablolara çevrilir (`veri/ara/video/celebdf_v2_tablo.csv`, `genvideo_tablo.csv`; ses tablolarındaki gibi): dosya kimliği, yol, kimlik, kaynak kimlik, alt küme, üretici, sahte türü (`yuz` / `uretilmis` / `gercek`), etiket, bölüm, veri seti; ayrıca her videonun biçim bilgileri (çözünürlük, kare hızı, kare sayısı, süre, kodek, boyut, bit hızı)
- [x] Celeb-DF'de kimlik dosya adından çıkarılır: `id0_0000` → id0; `id0_id16_0000` → id0 (videonun kişisi) ve id16 (yüzü kullanılan kişi); YouTube videolarında kişi bilinmediği için her video kendi kimliği. GenVideo'da kişi bilgisi yok; her video kendi kimliği
- [x] Celeb-DF test listesinde etiketler bizim sözleşmemizin tersi (1 gerçek, 0 sahte); her satır klasörüyle karşılaştırılır, çelişki ya da diskte olmayan video varsa script durur. Liste: 518 video (108 Celeb-real, 70 YouTube-real, 340 sahte)
- [x] `bolum`: "test" resmi test kümesi (Celeb-DF listesi, SEINE ve ZeroScope), "train" eğitim havuzu; havuz 4.5'te train/val/test'e bölünür (GenVideo gerçeklerinin bir kısmı da teste ayrılır)
- [x] Okunamayan videolar tabloya girmez, `veri/ara/video/okunamayan_videolar.csv`'ye yazılır. Testler: `testler/test_video_tablo.py`
- [x] `video_ozellikleri.py` artık tablolardan okuyor ve Celeb-DF'yi de özetliyor: `raporlar/metrikler/video_ozellik_ozeti.csv` (eski `genvideo_ozellik_ozeti.csv`'nin yerine)
- [x] `video_hazirla.py` çalıştırıldı: Celeb-DF 6.529 video (okunamayan yok), 359 kimlik (59 ünlü + 300 YouTube videosu); test 178 gerçek / 340 sahte, listeyle aynı. GenVideo 21.863 video (137 okunamayan tabloya alınmadı)
- [x] Celeb-DF'de biçim tuzağı yok denecek kadar az: Celeb-real ve Celeb-synthesis ikisi de 30 kare/sn, ortanca 11,8 ve 11,4 sn, 856x478 civarı, 955 ve 904 kbps. YouTube-real biraz farklı (ortanca 15,4 sn, çoğu 892x500, 1.181 kbps), ama yalnızca gerçek sınıfta. Celeb-real'de 1 karelik bir video var

**4.3 Kare örnekleme ✓** — `veri_isleme/video/kareler.py`, `araclar/kare_cikar.py`, `video_veri.yaml` (`kareler`)
- [x] Video başına 16 eşit aralıklı kare. Kareler, uzunluğu 2–4 sn arasından rastgele seçilen bir zaman penceresinden alınır; video daha kısaysa tamamı kullanılır. Kural etikete bakmaz: Celeb-DF'nin iki sınıfına ve GenVideo gerçeklerine aynı şekilde uygulanır; GenVideo sahteleri zaten 2–3,6 sn. Böylece kareler arası zaman farkı iki sınıfta benzer olur (`KARARLAR.md` 17). Pencere videonun kimliğine bağlı bir üreteçle seçilir; her çalıştırmada aynı
- [x] Bütün kaynaklarda aynı işlem: kısa kenar 224'e (küçültürken alan ortalaması, büyütürken kübik), ortadan 224×224 kırpma, JPEG kalitesi 90
- [x] Kareler videoda atlama (seek) yapılmadan baştan sırayla okunur; atlama bazı kodeklerde yanlış kareye gidiyor. Okunurken BGR, şerit okunurken RGB'ye çevrilir (`seridi_oku`)
- [x] Saklama: video başına bir JPEG şeridi (224 × 3.584, 16 kare yan yana), `veri/islenmis/video/kareler/<veri seti>/<dosya kimliği>.jpg`. ~455.000 ayrı dosya yerine ~28.000 dosya (OneDrive için). 224, 16'nın katı olduğu için JPEG her kareyi ayrı kaydedilmiş gibi sıkıştırır
- [x] Kısa kenarı 128 pikselden küçük (ZeroScope'taki 16x576'lar) ya da 8'den az karesi olan videolar atlanır; her videonun durumu ve penceresi `veri/ara/video/kare_bilgileri.csv`'de. Paralel çalışır (6 işlem), şeridi olan video atlanır. Testler: `testler/test_kareler.py`
- [x] `--sinir 200` denemesi: Celeb-DF'nin 200 videosu sorunsuz; ama GenVideo'nun gerçek videolarının %20'si başarısız (84'ten 17'si), sahtelerin hiçbiri. Sorun sınıfla ilişkili olduğu için atlamak yeni bir yanlılık olurdu; nedeni arandı
- [x] **Neden:** GenVideo'nun gerçek videoları ~10 sn uzunluğunda ve değişken kare hızlı (ör. 410 kare / 10,21 sn ≈ 40 kare/sn). OpenCV bu videolarda kare hızını 24 sanıyor ve yalnızca 242 kare (10 sn × 24) veriyor; tablodaki "10–20 sn, 24 kare/sn" de bu yüzden yanlıştı. Videolar sağlam, hatalı olan OpenCV'nin okuması
- [x] **Çözüm:** Video okuma PyAV'a geçirildi (`av`, requirements.txt). Kare sayısı akıştaki paketler sayılarak, süre akıştan okunur; kare hızı ortalamadır. Bilgi okunurken ilk kare de çözülür; çözülemeyen video baştan ayrılır. Kareler zamana göre seçilir: pencere saniye cinsinden belirlenir, 16 eşit parçaya bölünür, her parçanın ortasında ekranda olan kare alınır; değişken kare hızında da doğru. OpenCV yalnızca boyutlandırma ve JPEG için kullanılıyor. Testlere değişken kare hızlı video eklendi
- [x] `video_hazirla.py` ve `video_ozellikleri.py` PyAV ile yeniden çalıştırıldı (12,7 dk); biçim özeti ve `KARARLAR.md` 17 düzeltildi. Okunamayan video sayısı değişmedi (137)
- [x] `--sinir 200` denemesi tekrarlandı: GenVideo'nun 84 gerçek videosunun hepsi `tamam`
- [x] Tam çıkarma (18 Aralık, 6 işlem, ~16 dk, video başına ~34 ms):
  - Celeb-DF: 6.528 şerit; 1 video atlandı (tek kareli Celeb-real videosu)
  - GenVideo: 21.491 şerit (10.000 gerçek, 11.491 sahte); 372 ZeroScope videosu atlandı (16x576). ZeroScope'ta 1.619 test videosu kalıyor
- [x] Şeritlere gözle bakıldı (`04_video_kesif.ipynb`, her gruptan 2 video): kareler doğru anlardan, zaman soldan sağa ilerliyor. Pencere bazen bir sahne geçişine denk geliyor; kural etikete bakmadığı için iki sınıfta da olabilir

**4.4 Yüz kırpma ✓** — `veri_isleme/video/yuzler.py`, `araclar/yuz_cikar.py`, `video_veri.yaml` (`yuzler`)
- [x] Yüzler, kare şeritleriyle **aynı 16 andan** (aynı pencere ve hedef zamanlar) ama kırpılmamış karelerden alınır; şeritteki 224'lük orta kırpımda yüz kesilmiş olabilir. Yüz şeridindeki k. kare, kare şeridindeki k. kareyle aynı an
- [x] Yüz tespiti OpenCV YuNet (2023mar); kare, uzun kenarı 640'ı geçmeyecek şekilde küçültülüp aranır. Güveni 0,9'un altındaki ve kenarı 40 pikselden küçük yüzler sayılmaz; birden fazla yüz varsa en büyüğü
- [x] Kırpma: yüz kutusunun uzun kenarının 1,3 katı kare alan, 224×224, JPEG 90. Karenin dışına taşan kısım siyahla doldurulur; yüz hep ortada
- [x] Yüz bulunamayan karede en yakın yüzlü karenin kutusu kullanılır. 16 karenin en az 8'inde yüz yoksa video yüzsüz sayılır, yüz şeridi çıkarılmaz; yüzsüz video yalnızca tam kare dalıyla değerlendirilir
- [x] Model ilk çalıştırmada `modeller/yuz/`'a indirilir (Git LFS'teki asıl dosya `media.githubusercontent.com`'dan; GitHub'ın "raw" adresi yalnızca işaretçi dosyasını veriyor) ve SHA-256 özeti kontrol edilir
- [x] Her videonun durumu, yüzlü kare sayısı, ortalama güveni ve yüzün karenin kısa kenarına oranı `veri/ara/video/yuz_bilgileri.csv`'de; özet yüz bulunma oranını alt küme ve etiket başına verir. Yüzün olup olmaması da sınıfla ilişkili olabilir (GenVideo'da gerçeklerin çoğunda insan var, üretilmişlerde olmayabilir); bu yüzden yüz dalı Celeb-DF ile eğitilecek (Faz 5)
- [x] Testler (`testler/test_yuzler.py`): geometri sahte bir bulucuyla doğrulanır, model testlerde indirilmez
- [x] `--sinir 200` denemesi: Celeb-DF'nin 200 videosunun hepsinde yüz bulundu; bir şeride gözle bakıldı (yüz ortada, saç ve çene kadrajda, kareler farklı anlardan)
- [x] Tam çıkarma (18 Aralık, ~75 dk; Celeb-DF video başına 220 ms, denemede 111 ms. Muhtemel neden: OpenCV her işlemde kendi iş parçacıklarını açıyor, 6 işlem çekirdekler için yarışıyor; sonraki uzun işlerde işlem başına tek iş parçacığı denenecek):
  - Celeb-DF: 6.527 yüz şeridi (1 YouTube videosunda yeterli yüz yok). Yüz, karenin kısa kenarının ~%38'i; gerçek, sahte ve YouTube'da aynı (0,381 / 0,378 / 0,379), yani yüz boyutu sınıf ipucu değil
  - GenVideo: 5.067 yüz şeridi. Yüzlü pay gerçeklerde %29, sahtelerde %11–23 (SEINE %11, SVD %12, ZeroScope %22, Latte, OpenSora ve pika %23). Fark var ama uç değil; yüz dalı yalnızca Celeb-DF ile eğitileceği için etkisi yok (`KARARLAR.md` 18)
- [x] Rastgele 50 kırpıntı gözle kontrol edildi; hepsi doğru, yüz ortada. **Plandan sapma:** ayrı bir `05_yuz_kontrol.ipynb` yerine `04_video_kesif.ipynb`'de (aynı videolar). Celeb-DF videolarının %98'inde 16 karenin hepsinde yüz var; en kötüsü 8/16. Zayıf nokta: sahne geçişinde doldurulan kutu yanlış yere düşebiliyor (YouTube 00124); 12 ya da daha az yüzlü karesi olan yalnızca 13 video var

**4.5 Bölme ✓** — `veri_isleme/video/bolme.py`, `araclar/video_bol.py`, `video_veri.yaml` (`bolme`)
- [x] Celeb-DF: kişi bazlı train/val; resmi test listesi değişmez. Sahte video iki kişiye bağlı (`id0_id16_0000`: id0'ın videosuna id16'nın yüzü). Ünlülerin ve YouTube videolarının (her biri kendi kişisi) ayrı ayrı %20'si val'e ayrılır; tek havuzdan seçilse sayıca çok olan YouTube videoları ağır basar, val'e az sahte düşerdi. Videonun bütün kişileri val'deyse val, hiçbiri değilse train; iki kişisi farklı taraflara düşen sahte **dışarıda bırakılır** (sızıntının bedeli; sayısı raporlanır)
- [x] Script train ile val'in ortak kişisi olmadığını denetler, varsa durur. Resmi test kümesinin kişilerinin train'de de geçtiği raporlanır (Celeb-DF'nin resmi testi kişi bazlı ayrılmamış; literatürle karşılaştırılabilir olsun diye listeye dokunulmuyor)
- [x] GenVideo: kişi bilgisi yok, video bazında rastgele. SEINE ve ZeroScope testte; eğitim üreticilerinin %15'i val; gerçeklerin %15'i val, %15'i test (test üreticilerinin karşısında gerçek video olsun diye). Gerçek videoların hangi kaynak klipten kesildiği bilinmiyor; aynı klipten iki parça farklı bölümlere düşebilir, raporda sınırlılık olarak yazılacak
- [x] Liste `veri/bolumler/video_bolumleri.csv` (git'te): dosya kimliği, veri seti, üretici, etiket, bölüm (train, val, test, dislandi). Okunamayanlar hariç bütün videolar; kare ya da yüz şeridi olmayanlar eğitimde ayrıca elenir. Testler: `testler/test_video_bolme.py`
- [x] `video_bol.py` çalıştırıldı (train ile val'in ortak kişisi 0):

  | | Celeb-DF gerçek | Celeb-DF sahte | GenVideo gerçek | GenVideo sahte |
  |---|---|---|---|---|
  | train | 567 | 3.276 | 7.000 | 6.730 |
  | val | 145 | 165 | 1.500 | 1.188 |
  | test | 178 | 340 | 1.500 | 3.945 |
  | dışarıda | 0 | 1.858 | 0 | 0 |

- Celeb-DF'de havuzdaki sahtelerin %35'i dışarıda kaldı (kişiler karışık eşleşmiş). Kabul edildi: kaybedilen yalnızca sahte (train'de hâlâ gerçeklerin ~6 katı), SBI gerçeklerden ek sahte üretecek; val oranını düşürmek val'deki sahteleri de azaltırdı (`KARARLAR.md` 18)
- Resmi test kümesindeki 56 ünlünün 45'i train'de de var (Celeb-DF'nin kendi protokolü); raporda "aynı kişiler, farklı videolar" diye belirtilecek

**4.6 Keşif ✓** — `defterler/04_video_kesif.ipynb`, `06_video_frekans_analizi.ipynb`, `oznitelikler/video_oznitelik.py`
- [x] Süre, çözünürlük, FPS dağılımları; gerçek ve sahte arasında bu açılardan fark var mı (kısayol kontrolü). Biçim özeti `KARARLAR.md` 17'de; şeritlere gözle bakıldı
- [x] Filigran kontrolü: her grubun ortalama karesi ve ortalamanın keskin ayrıntısı (kırpılmış karelerde, modelin gördüğü hâliyle). **pika'nın 768x768 videolarında sağ altta "PIKA LABS" filigranı var:** 1.963 videonun 325'i (%16,6); öteki çözünürlüklerde kırpma logoyu kesiyor, öteki gruplarda filigran yok. Karar: bütün videolarda sağ alt 40x40 piksel maskelenir (`KARARLAR.md` 22). Maskenin filigranı kapsadığı defterde ölçüldü (gereken kenar 38 piksel)
- [x] Siyah bantlar (üstte ya da altta en az 4 koyu satır): Celeb-DF'de %10–15 (gerçek ve sahtede benzer), GenVideo gerçeklerinde %11, üreticilerde %0–22. En sık ve en kalın Latte'de (%22, ~27 satır). Maskelenmiyor; Faz 6'daki biçim modeline eklenecek (`KARARLAR.md` 22)
- [x] ZeroScope'un 16x576 videoları (372): eksenleri karışmış kaydedilmiş, geri çevrilince gri ve renkleri ters bir görüntü çıkıyor. Kullanılmıyor; ZeroScope'ta 1.619 test videosu kalıyor (`KARARLAR.md` 23)
- Not: Üretilmiş videoların bir kısmı çizgi film ya da grafik; bu bir içerik farkı, ön işlemeyle kapanmaz. Faz 6'nın hata analizinde bakılacak
- [x] Gerçek ve sahte karelerin ortalama frekans spektrumu, Celeb-DF ve GenVideo için ayrı ayrı (`06_video_frekans_analizi.ipynb`). Yalnızca train ve val videoları, grup başına 300; kareler modelin göreceği hâliyle (maskeli). Spektrum ve halka ortalaması fonksiyonları 5.1'de kullanılmak üzere `oznitelikler/video_oznitelik.py`'de (Hann penceresi, log güç, halka ortalaması; testli). Sonuçlar (`KARARLAR.md` 24):
  - Izgara biçiminde üretici izi görünmüyor; farklar spektrumun geneline yayılmış (küçültme ve JPEG ince izleri silmiş olabilir)
  - Celeb-DF'de sahteler yüksek frekansta biraz daha zayıf (~−0,17); YouTube-real ise Celeb-real'den daha keskin (+0,3), yalnızca gerçek sınıfta olduğu için küçük bir ipucu
  - GenVideo'da farkların önemli bir kısmı orijinal çözünürlükten geliyor: pika'nın kendi çözünürlükleri arasındaki fark (−0,85 ile +1,5), sahte–gerçek farkından (+0,2 ile +0,8) büyük. Latte açık ara en farklı (yüksek frekansta ~−2)
  - Yüksek frekans enerjisiyle tek başına ayrım (train/val, AUC): Celeb-synthesis 0,44, SVD 0,63, OpenSora 0,60, pika 0,56, Latte 0,18 (ters yönde 0,82)

**Faz 4 bitti sayılır:** Tablo tamam ve eksik dosya 0; her video için 16 tam kare ve (varsa) yüz kırpıntıları hazır; bölmeler yazılmış; frekans analizi grafikleri var; gerçek dünya test kümesinde en az 40 video toplanmış.

### Faz 5 — Video modelleri

**Amaç:** Tek bir CLIP omurgası üzerinde iki dallı bir tespit sistemi kurmak ve basit bir baseline'la karşılaştırmak.

```
video ──► 16 kare ──┬─► yüz kırpıntıları ─► CLIP ─► yüz başlığı ──┐
                    │                                              ├─► son skor P(sahte)
                    └─► tam kareler ───────► CLIP ─► kare başlığı ─┘
```

**5.1 FFT baseline ✓** — `oznitelikler/video_oznitelik.py`, `araclar/video_oznitelik_cikar.py`, `araclar/video_klasik_egit.py`, `ayarlar/video_klasik.yaml`
- [x] Öznitelik: karelerin log güç spektrumunun halka ortalaması (112 boyut), 16 karenin ortalaması. Kareler okunurken sağ alt köşe maskelenir (`kose_maskele`, `KARARLAR.md` 22). Her (veri seti, bölüm) ayrı dosyada: `veri/islenmis/video/fft/<veri seti>_<bölüm>_X.npy` ve aynı sıradaki `_bilgi.csv` (dosya kimliği, etiket, alt küme, üretici, çözünürlük). Test bölümleri yalnızca `--test-kumeleri` ile çıkarılır
- [x] Eğitim: her veri seti için ayrı model (Celeb-DF ve GenVideo), Faz 2'deki dört klasik model, parametreler aynı (`klasik.py`). Val'de toplam metriklerin yanında alt kümeye ve çözünürlüğe göre EER ve AUC (`grup_metrikleri`, testli; `KARARLAR.md` 24): `raporlar/metrikler/video_fft_<veri seti>_<model>_val_gruplar.csv`
- [x] Sahte veriyle uçtan uca denendi (öznitelik çıkarma, dört model, iki veri seti)
- [x] Öznitelikler yerelde çıkarıldı (19 Aralık): 20.570 video, 7,5 dk (video başına ~22 ms, 6 işlem). Celeb-DF train 3.843 / val 309, GenVideo train 13.730 / val 2.688
- [x] Dört model × iki veri seti eğitildi. **Seçim kuralı (önceden):** her veri setinde val EER'ı en düşük model FFT baseline'ın son modeli; eşitlikte daha basit model
- **Sonuçlar (val EER %, AUC parantez içinde):**

  | Model | Celeb-DF | GenVideo |
  |---|---|---|
  | Lojistik regresyon | 45,95 (0,54) | 26,90 (0,80) |
  | **SVM** | **41,74** (0,59) | 25,52 (0,82) |
  | Random Forest | 43,35 (0,60) | 25,54 (0,83) |
  | **XGBoost** | 46,29 (0,55) | **24,97** (0,84) |

- **Son modeller: Celeb-DF'de SVM, GenVideo'da XGBoost.** GenVideo'da üç model arasındaki fark 0,6 puan; Celeb-DF'nin val kümesi küçük (309 video), oradaki 2–4 puanlık farklar da anlamlı değil
- Üreticilere göre (XGBoost, her üretici bütün val gerçekleriyle): SVD 20,07, Latte 19,48, OpenSora 22,47, pika 34,29. pika'nın çözünürlükleri çok çeşitli olduğu için en zoru
- Çözünürlüğe göre (en az 30 videosu olan gruplar): sahtelerde 256x256 %19,5, 1024x576 %23,5, 512x512 %25,1, 768x768 %27,7, 576x1024 %32,6, 1088x640 %36,8; gerçeklerde 640x360 %24,2 ve 360x640 %24,7. Gerçek ve sahte videoların çözünürlükleri GenVideo'da hiç örtüşmediği için bu tablo, modelin çözünürlüğü mü yoksa üretimin izini mi öğrendiğini ayıramıyor (`KARARLAR.md` 24). Tek videolu gruplar tabloda var ama yorumlanmaz
- Celeb-DF'de neredeyse şans: iki sınıfın biçimi aynıyken spektrum çok az bilgi taşıyor. Bu, GenVideo'daki %25'in bir kısmının biçim farkından gelebileceğine işaret ediyor; ayrım Faz 6'daki biçim modeliyle yapılacak
- Basit bir yöntemin nereye kadar gidebildiğini gösterir; 4.6'daki frekans analiziyle bağlantılı. Beklenti (`KARARLAR.md` 24): Celeb-DF'de zayıf, GenVideo'da Latte ve biçim farkları yüzünden daha iyi

**5.2 CLIP öznitelikleri** — `oznitelikler/clip_oznitelik.py`, `veri_isleme/video/veri_kumesi.py`, `araclar/clip_kontrol.py`, `araclar/clip_oznitelik_cikar.py`, `ayarlar/video_clip.yaml`
- [x] `open_clip_torch` 4.3.0 kuruldu (torch değişmedi; bağımlılığı timm de `requirements.txt`'de, 5.7'de doğrudan kullanılacak)
- [x] Model: ViT-B/16, OpenAI ağırlıkları, yalnızca görüntü kodlayıcısı (86,2 M parametre, 512 boyut), GPU'da fp16. Yapı adı `ViT-B-16-quickgelu`: OpenAI ağırlıkları QuickGELU aktivasyonuyla eğitildi; düz `ViT-B-16` standart GELU kurup uyarı veriyordu (ilk kontrolde yakalandı)
- [x] `clip_kontrol.py` (RTX 3050, 4 GB, QuickGELU düzeltmesinden sonra): fp16 ile işlemcideki fp32 sonucunun kosinüs benzerliği 0,99999; kare başına 4,0 ms (batch 64; batch 16'da 4,5), GPU belleği 485 MB. Düzeltmeden önce 5,6 ms'ydi; QuickGELU daha basit bir hesap
- [x] Çıkarma: her videonun 16 karesi ayrı ayrı saklanır (video skoru 5.5'te birleştirilecek): `veri/islenmis/video/clip/<kare|yuz>/<veri seti>_<bölüm>_X.npy` (video, 16, 512) float16 ve aynı sıradaki `_bilgi.csv`. Şeritler DataLoader işçileriyle okunur (`SeritVeriKumesi`, testli); GPU'ya bir seferde 4 video (64 kare). Tam karelerde sağ alt köşe maskelenir (`KARARLAR.md` 22); yüz kırpıntılarında maske yok. Test bölümleri yalnızca `--test-kumeleri` ile. Sahte veriyle uçtan uca denendi
- [x] Öznitelikler yerelde çıkarıldı (19 Aralık, ~36 dk; uzun parçalarda kare başına ~4,1 ms, yani GPU hızında; her parçanın başında okuma işçilerinin açılışı ~30 sn). Tam kareler: Celeb-DF train 3.843 / val 309, GenVideo train 13.730 / val 2.688. Yüzler: Celeb-DF 3.843 / 309, GenVideo 3.373 / 698
- Omurga eğitilmediği için bu iş yerelde, 4 GB VRAM'le yapılır; sonraki eğitimler saniyeler/dakikalar sürer
- **Bozulmalı kopyalar** — `veri_isleme/video/bozulmalar.py`, `clip_oznitelik_cikar.py --bozulmali`, `clip_baslik_egit.py --bozulmali`, `video_birlestir.py --bozulmali-val`, `video_clip.yaml` (`bozulma`)
  - Amaç: sosyal medya videolarının hâlini (küçültme, yeniden sıkıştırma, bulanıklık) taklit etmek. Faz 3'teki ses deneyiyle aynı fikir (`KARARLAR.md` 16)
  - [x] Üç bozulma: küçültüp yeniden büyütme (oran 0,4–0,8), Gauss bulanıklığı (σ 0,5–3), JPEG (kalite 30–100). Her biri %50 olasılıkla; bulanıklık ve JPEG değerleri Wang vd.'nin (2020) kullandıklarına yakın. Değerler val sonuçlarına bakılarak ayarlanmadı ve bu adımdan sonra değiştirilmeyecek
  - [x] Bir videonun 16 karesine aynı parametreler uygulanır (gerçek bir yükleme bütün videoyu aynı bozar). Parametreler videonun kimliğine ve kopya numarasına bağlı üreteçle seçilir; her çalıştırmada aynı. Etikete bakılmaz. Sıra: küçültme, bulanıklık, JPEG; köşe maskesi bozulmadan sonra (köşe hep tam siyah). Her videonun parametreleri bilgi tablosuna yazılıyor. Testli
  - [x] Çıkarılanlar: train'in bir bozulmalı kopyası (`train_bozulmali1`, kare ve yüz) ve val'in bir bozulmalı kopyası (`val_bozulmali1`); sağlamlık val'in kopyasında ölçülür. Sahte veriyle denendi
  - **Sınırlılık:** Bozulmalar 224x224'lük kırpılmış karelere uygulanıyor; asıl videonun H.264 ile yeniden sıkıştırılmasının yaklaşık bir taklidi
  - [x] Öznitelikler yerelde çıkarıldı (20 Aralık, ~55 dk). Kare başına ~6,4 ms (temizde ~4,1); bozulmalar işlemcide yapıldığı için okuma işçileri yavaşlıyor
  - [x] İki başlık (yüz ve kare, ikisi de iki veri setiyle MLP) temiz train + bozulmalı kopyayla yeniden eğitildi (`--bozulmali`; kare 327 sn, yüz 114 sn; train iki katı)
  - [x] İki sistem karşılaştırıldı: şimdiki başlıklar ve bozulmalı başlıklar; ikisi de medyan + öğrenilen birleştirme. Her birinde eşik temiz val'de 5.5c'nin kuralıyla seçilir, bozulmalı val'e değiştirilmeden uygulanır (sistem bozulmayı görmeden kurulup bozulmuş videolarda çalıştırılıyor). Öğrenilen birleştirici temiz val'in tamamıyla eğitilen model; bozulmalı val'deki videolar temiz val'in aynı videoları olduğu için bunda küçük bir sızıntı var (birleştiricinin 4 parametresi var, etkisi önemsiz)
  - **Seçim kuralı (önceden):** Temiz val'deki eşikli dengeli hata (çapraz doğrulamayla, 5.5d) ile bozulmalı val'deki dengeli hatanın ortalaması (`temiz_bozuk_ortalama`, öğrenilen birleştirme satırı) düşük olan sistem; eşitlikte şimdiki (bozulmasız) sistem. Dal yöntemi yeniden seçilmiyor
  - **Sonuçlar (val, %; medyan + öğrenilen birleştirme):**

    | | Bozulmasız başlıklar | Bozulmalı başlıklar |
    |---|---|---|
    | Temiz val, eşikli dengeli hata (çapraz doğrulama) | **11,05** | 11,36 |
    | ↳ Celeb-DF / GenVideo | 20,15 / 1,96 | 20,72 / 1,99 |
    | Bozulmalı val, dengeli hata (temiz val'in eşiğiyle) | 19,77 | **13,57** |
    | ↳ Celeb-DF / GenVideo | 27,48 / 12,07 | 22,41 / 4,72 |
    | Bozulmalı val, EER Celeb-DF / GenVideo | 28,18 / 11,94 | 22,97 / 4,20 |
    | Bozulmalı val, yüzlü GenVideo sahtelerinden yakalanan | 92,47 | 89,12 |
    | **Ortalama (seçim ölçütü)** | 15,41 | **12,46** |

  - **Seçilen: bozulmalı başlıklar** (`video_clip.yaml`: `yuz_birlesik_bozulmali_mlp`, `kare_birlesik_bozulmali_mlp`)
  - **Bulgular:**
    - Bozulmasız sistem bozulmuş videolarda belirgin kötüleşiyor: GenVideo'da dengeli hata %2,0'dan %12,1'e, EER %1,2'den %11,9'a. Üretilmiş videoların ayırt edici izlerinin bir kısmı küçültme, bulanıklık ve sıkıştırmayla siliniyor
    - Bozulmalı eğitim bunun çoğunu geri alıyor (GenVideo'da %4,7, Celeb-DF'de %27,5 → %22,4); temiz videolardaki bedeli küçük (11,05 → 11,36)
    - Yalnızca yüzlü GenVideo sahtelerinde bozulmalı val'de yakalama biraz düştü (%92,5 → %89,1)
    - Eşikler temiz val'de seçildi; bozulmalı val'de yeniden seçilmedi. Gerçek dünyada da eşik bozulmayı bilmeden uygulanacak
  - [x] Seçilen sistemin eşiği yeniden seçildi (`video_esik_sec.py`, 5.5c'nin kuralıyla): **logit 0,68 (olasılık 0,66).** Katların eşikleri 0,43–0,93; öncekinden (0,98–1,15) daha geniş
  - **Sonuçlar (%):**

    | | Celeb-DF yanlış alarm | Celeb-DF yakalanan | GenVideo yanlış alarm | GenVideo yakalanan | Ortalama dengeli hata |
    |---|---|---|---|---|---|
    | Temiz val, aynı val'de seçilen eşik | 18,75 | 80,00 | 0,87 | 96,97 | 10,66 |
    | Temiz val, çapraz doğrulama | 20,83 | 79,39 | 0,87 | 96,89 | 11,36 |
    | Bozulmalı val, temiz val'in eşiği | 23,61 | 78,79 | 1,53 | 92,09 | 13,57 |

  - Celeb-real'de yanlış alarm %25,5, YouTube-real'de %4,4. Üreticilerde yakalanan %93–100, yüzü olan ve olmayan videolarda benzer
  - Önceki sisteme göre (5.5e, çapraz doğrulama): Celeb-DF'de yanlış alarm %11,8'den %20,8'e çıktı, yakalanan %71,5'ten %79,4'e çıktı; GenVideo aynı. Eşik daha düşük (0,68 ve 1,09), Celeb-DF'de iki hata türü yer değiştirdi
  - `KARARLAR.md` 28

**5.3 SBI ✓** — `veri_isleme/video/sbi.py`, `clip_oznitelik_cikar.py --sbi`, `clip_baslik_egit.py --sbi`, `araclar/sbi_ornekleri.py`, `video_clip.yaml` (`sbi`)
- Model belirli bir deepfake yazılımının izini değil, "yüzün çevresindeki birleşme sınırını" öğrensin diye (Shiohara ve Yamasaki, 2022). 5.5e'den sonra Celeb-DF sahtelerinin ~%20'si kaçıyor, yanlış alarm da ~%21
- [x] Yöntem: Celeb-DF train'indeki gerçek bir videonun yüz kareleri, hafifçe bozulmuş kendi kopyalarıyla yumuşak bir maske içinde harmanlanır; sonuç sahte örnek. Kopyaya uygulananlar: renk kayması (±20), parlaklık ve kontrast (±%10), küçültüp büyütme (0,25–0,5) ya da keskinleştirme, küçük ölçek (±%5) ve kayma (±%3). Harmanlama oranı {0,25; 0,5; 0,75; 1; 1; 1} arasından. Değerler asıl yöntemdekilere yakın; val sonuçlarına bakılarak ayarlanmadı
- [x] **Uyarlama:** Asıl yöntem 81 yüz noktasından maske çıkarıyor; bizde yalnızca yüz kırpıntıları var. Yüz kutusu kırpıntının ortasında olduğu için maske ortada bir elips (yarı eksenler kırpıntı kenarının 0,24–0,32 ve 0,30–0,38'i, konum ±%3, açı ±10°, kenarı bulanık). Bir videonun 16 karesine aynı parametreler; yüz değiştirme de bütün videoda aynı yapılır. Testli
- [x] Celeb-DF train'indeki her gerçek video için iki SBI kopyası (567 × 2); ikinci kopya ayrıca bozuluyor (5.2'nin ayarlarıyla), böylece SBI örnekleri de temiz ve bozulmuş yarı yarıya. Etiketleri sahte, alt kümeleri `sbi`. Yalnızca yüz dalına ekleniyor. Sahte veriyle denendi
- [x] Örnekler gözle kontrol edildi (`sbi_ornekleri.py`, `raporlar/grafikler/sbi_ornekleri.png`, 6 video). Maske gözleri, burnu ve ağzı kapsıyor, kenarı yanak ve çenede; bir örnekte kenarda saça hafifçe değiyor. Kopyanın ölçek ve kayması yüz hatlarında çift kenar bırakıyor (amaçlanan uyumsuzluk); renk kayması bazı örneklerde açıkça görülüyor, oran 0,25'te neredeyse görünmüyor. Uygulama beklendiği gibi çalışıyor
- [x] Öznitelikler yerelde çıkarıldı (20 Aralık; iki kopya ~2 dk). Yüz başlığı SBI kopyaları da eklenerek yeniden eğitildi (112 sn; train 15.566 video)
- [x] İki sistem karşılaştırıldı: şimdiki (5.2) ve yüz dalı SBI'lı olan; kare dalı aynı
- **Sonuçlar (val, %; medyan + öğrenilen birleştirme):**

  | | Şimdiki (5.2) | Yüz dalı SBI'lı |
  |---|---|---|
  | **Seçim ölçütü** (temiz + bozuk ortalaması) | **12,46** | 13,27 |
  | Temiz val, eşikli dengeli hata (çapraz doğrulama) | 11,36 | 12,13 |
  | Bozulmalı val, dengeli hata | 13,57 | 14,41 |
  | Celeb-DF EER | 19,37 | 22,02 |
  | Celeb-DF dengeli hata, temiz / bozuk | 20,72 / 22,41 | 22,23 / 24,55 |
  | Yüz dalı tek başına, Celeb-DF EER (ortalama) | 21,67 | 24,92 |
  | GenVideo dengeli hata, temiz / bozuk | 1,99 / 4,72 | 2,02 / 4,28 |

- **SBI seçilmedi**; son sistem 5.2'deki gibi kalıyor (`video_clip.yaml` değişmedi)
- **Yorum:** SBI, hedeflediği Celeb-DF'de de 2–3 puan kötüleştirdi. Val'deki sahteler eğitimdeki sahtelerle aynı yöntemle yapılmış; gerçek sahteleri zaten gören bir modele yapay sahte eklemek, bu yöntemin kendi izlerine olan odağı dağıtmış olabilir. SBI'ın literatürdeki kazancı görülmemiş yüz değiştirme yöntemlerinde; bunu val ölçemiyor. Maskenin yüz hatlarını izlemeyen bir elips olması da etkili olabilir (asıl yöntem yüz noktalarını kullanıyor). Raporda "denendi, bu düzende işe yaramadı" olarak yazılacak; `KARARLAR.md` 29
- **Seçim kuralı (önceden):** 5.2'nin kuralı: öğrenilen birleştirme satırında `temiz_bozuk_ortalama` düşük olan; eşitlikte SBI'sız sistem. SBI'ın asıl amacı Celeb-DF'de iyileşme olduğu için Celeb-DF'nin satırları ayrıca raporlanır, ama seçimi değiştirmez
- **Beklenti ve sınırlılık:** SBI'ın literatürdeki kazancı görülmemiş yüz değiştirme yöntemlerinde. Bizim val'imizdeki (ve Celeb-DF testindeki) sahteler eğitimdekilerle aynı yöntemle yapılmış; kazanç burada görünmeyebilir. Görülmemiş yöntemlerdeki etkiyi ancak gerçek dünya kümesi gösterebilir
- Seçilmediği için eşik değişmedi (logit 0,68)

**5.4 Başlıklar ✓** — `mimariler/video_baslik.py`, `degerlendirme/birlestirme.py`, `araclar/clip_baslik_egit.py`, `video_clip.yaml` (`basliklar`)
- [x] Başlıklar: lojistik regresyon ve tek gizli katmanlı MLP (256), ikisi de ölçekleyiciyle. Sınıf dengesizliğine karşı lojistik regresyonda sınıf ağırlıkları, MLP'de örnek ağırlıkları (testli)
- [x] Her kare ayrı bir örnek (etiketi videonun etiketi). Val'de video skoru kare skorlarının ortalaması; kare skorları da saklanıyor (`_val_kare_skorlari.npy`), birleştirme yöntemleri 5.5'te yeniden eğitmeden karşılaştırılacak (`birlestirme.py`: ortalama, medyan, en yüksek, en yüksek k; testli)
- [x] Eğitilen çiftler: yüz × Celeb-DF (yüz dalı, `KARARLAR.md` 18), kare × Celeb-DF ve kare × GenVideo (FFT baseline'la karşılaştırılabilsin diye ayrı ayrı). Val'de toplam, alt kümeye ve çözünürlüğe göre EER ve AUC; `deney_gunlugu.md`'ye yazılıyor
- [x] Sahte veriyle uçtan uca denendi
- [x] Öznitelik dosyalarını okuyan fonksiyon iki script'te kullanıldığı için `oznitelik_parcasi_oku` olarak `video_oznitelik.py`'ye taşındı (testli)
- [x] İki başlık × üç çift eğitildi (19 Aralık; en uzunu GenVideo'da MLP, 69 sn). **Seçim kuralı (önceden):** her çiftte val EER'ı (video düzeyinde, ortalama) düşük olan başlık; eşitlikte lojistik regresyon
- **Sonuçlar (val EER %, video düzeyinde; AUC parantez içinde):**

  | Çift | Lojistik regresyon | MLP | FFT baseline (5.1) |
  |---|---|---|---|
  | Yüz × Celeb-DF | **20,42** (0,884) | 22,02 (0,871) | — |
  | Kare × Celeb-DF | **20,72** (0,840) | 22,63 (0,826) | 41,74 |
  | Kare × GenVideo | 2,09 (0,997) | **1,05** (0,998) | 24,97 |

- **Seçilen başlıklar:** yüz × Celeb-DF ve kare × Celeb-DF'de lojistik regresyon, kare × GenVideo'da MLP
- Celeb-DF'de CLIP, FFT'nin hatasını yarıya indirdi (%41,7 → %20,4). Yüz ve tam kare dalları neredeyse aynı; yüz karenin önemli bir kısmını kapladığı için (kısa kenarın ~%38'i) tam kare de yüzü görüyor. Gerçek alt kümelerine bakınca fark çıkıyor: Celeb-real'e karşı yüz %21,0, kare %24,4
- YouTube-real her iki dalda da en kolay grup (%12–17). YouTube-real yalnızca gerçek sınıfta ve daha keskin (`KARARLAR.md` 24); model bunu kullanıyor olabilir. Asıl karşılaştırma Celeb-real'e karşı olan sonuç
- **GenVideo'da %1–2 şüphe edilecek kadar iyi.** Val'deki üreticiler eğitimdekilerle aynı. CLIP içeriği de çok iyi kodluyor: üretilmiş videoların bir kısmı çizgi film ya da grafik (`04_video_kesif.ipynb`), çözünürlük ve bant farkları da var. Görülmemiş üreticilerdeki (SEINE, ZeroScope) başarı ayrı bir soru; test kümesine dokunmadan bunu tahmin etmek için bir üreticiyi dışarıda bırakan değerlendirme yapılacak (5.4b)

**5.4b Görülmemiş üreticilere genelleme (test kümesine dokunmadan) ✓** — `araclar/clip_uretici_disarida.py`
- GenVideo val'indeki üreticiler eğitimdekilerle aynı; %1–2'lik val sonucu görülmemiş bir üreticide ne olacağını söylemez (`KARARLAR.md` 25)
- [x] Eğitim üreticilerinden (SVD, OpenSora, Latte, pika) biri sırayla dışarıda bırakılır; başlık train gerçekleri ve kalan üç üreticiyle eğitilir. "Görülmemiş" ölçüm: dışarıdaki üreticinin bütün train ve val videoları, val gerçeklerine karşı. "Görülmüş" ölçüm: kalan üreticilerin val videoları, aynı gerçeklere karşı. EER, AUC ve 0,5 eşiğinde yakalanan sahte payı. SEINE ve ZeroScope hiç kullanılmaz. Sahte veriyle denendi
- [x] Kare başına satıra açma fonksiyonu iki script'te kullanıldığı için `karelere_ac` olarak `video_baslik.py`'ye taşındı (testli)
- [x] İki başlıkla çalıştırıldı (19 Aralık; lojistik regresyon ~20 sn, MLP ~9 dk)
- **Sonuçlar (EER %; parantez içinde 0,5 eşiğinde yakalanan sahte payı):**

  | Dışarıdaki üretici | Lojistik regresyon, görülmemiş | MLP, görülmemiş | Görülmüş (iki başlık) |
  |---|---|---|---|
  | Latte | 19,52 (%30) | 18,54 (%23) | 1,0–1,5 |
  | OpenSora | 7,90 (%75) | 7,11 (%71) | 0,8–1,2 |
  | pika | 7,73 (%83) | 8,08 (%79) | 1,2–1,5 |
  | SVD | 1,54 (%99) | 1,23 (%99) | 1,4–2,5 |
  | **Ortalama** | **9,2** | **8,7** | ~1,4 |

- **Bulgular:**
  - Görülmemiş bir üreticide hata ortalama ~%9; görülmüşlerde ~%1,4. Val'deki %1–2 ezberin de payını taşıyor. Görülmemiş üreticiler (SEINE, ZeroScope) için gerçekçi beklenti %5–20
  - Üreticiye göre çok değişiyor: SVD neredeyse hiç fark etmiyor (öteki üreticilerden öğrenilenler ona da geçiyor), Latte en zoru (%19). Latte 4.6'da da en farklı üreticiydi (bulanık, yüksek frekansı düşük, kalın siyah bantlı; `KARARLAR.md` 22 ve 24)
  - AUC görülmemişlerde de yüksek (0,89–0,998): sıralama büyük ölçüde korunuyor, ama 0,5 eşiği kayıyor. Görülmemiş Latte videolarının yalnızca %23–30'u "sahte" deniyor. Yani sorunun bir kısmı eşikte; demoda eşik seçiminde bu akılda tutulmalı (5.5)
  - İki başlık görülmemişlerde de neredeyse aynı (ortalama 9,2 ve 8,7). MLP'nin üstünlüğü küçük, eğitimi ~30 kat uzun

**5.5 Birleştirme ✓** — `degerlendirme/birlestirme.py`, `araclar/video_birlestir.py`, `video_clip.yaml` (`birlestirme`)
- [x] Kare skorları → video skoru (ortalama / medyan / en yüksek / en yüksek 4 karenin ortalaması). 5.4'te kaydedilen kare skorlarıyla, yeniden eğitim yok. **Seçim kuralı (önceden):** seçilen üç başlığın ortalama val EER'ı en düşük yöntem; eşitlikte ortalama. Tek bir yöntem bütün başlıklar için seçiliyor; Celeb-DF'nin val kümesi küçük olduğu için başlık başına seçim val'e aşırı uyardı
- [x] Son sistemin iki dalı: yüz dalı Celeb-DF ile eğitilen başlık (lojistik regresyon), kare dalı GenVideo ile eğitilen başlık (MLP). Celeb-DF'nin sahteleri yalnızca yüzü değiştirdiği için onları yüz dalının yakalaması bekleniyor. Celeb-DF ve GenVideo'nun bütün val videoları iki daldan da geçiriliyor (yüz dalı yalnızca yüzü olanlarda)
- [x] İki dal → son skor: yalnızca kare, ikisinin büyüğü, ikisinin ortalaması ve val'de 5 katlı çapraz doğrulamayla öğrenilen bir lojistik regresyon (girdiler: iki skorun logit'i ve yüz var mı) karşılaştırılıyor. Yüz bulunamayan videoda yalnızca kare dalı kullanılıyor (`dallari_birlestir`, testli). **Seçim kuralı (önceden):** iki veri setinin val EER'larının ortalaması en düşük yöntem; eşitlikte daha basit olan (yalnızca kare < büyüğü < ortalaması < öğrenilen). Tek eşikle ölçülen birleşik EER ve 0,5 eşiğindeki yanlış alarm ve yakalama oranları da yazılıyor
- [x] Sahte veriyle uçtan uca denendi
- [x] Yerelde çalıştırıldı (19 Aralık)
- **Kare → video (val EER %):**

  | Yöntem | Yüz × Celeb-DF | Kare × Celeb-DF | Kare × GenVideo | Ortalama |
  |---|---|---|---|---|
  | ortalama | 20,42 | 20,72 | 1,05 | 14,06 |
  | **medyan** | 19,12 | 20,72 | 1,11 | **13,65** |
  | en yüksek | 16,86 | 25,57 | 1,53 | 14,66 |
  | en yüksek 4 | 18,12 | 24,27 | 1,30 | 14,56 |

  Kurala göre **medyan** seçildi; ortalamadan farkı 0,4 puan, anlamlı değil. Yüz dalında en yüksek skor en iyisi (%16,9): yüz değiştirmenin izi bazı karelerde daha belirgin olabilir
- **Dal birleştirme (val, medyan; kare dalı GenVideo ile eğitilen MLP):**

  | | Yalnızca kare | Büyüğü | Ortalaması | Öğrenilen |
  |---|---|---|---|---|
  | Celeb-DF EER | 40,79 | 40,44 | **22,97** | 33,03 |
  | Celeb-DF yanlış alarm (0,5) | %68 | %74 | %59 | %56 |
  | GenVideo EER | 1,11 | 1,45 | 1,22 | 1,11 |
  | Birleşik EER (tek eşik) | 5,08 | 4,80 | 5,80 | 4,54 |
  | Ortalama EER | 20,95 | 20,95 | **12,10** | 17,07 |

  Kurala göre **ortalaması** seçildi. Ama tablo asıl bir sorunu gösteriyor: **GenVideo ile eğitilen kare dalı, Celeb-DF'nin gerçek videolarının %68'ine "sahte" diyor.** Hiç görmediği bir kaynaktan gelen gerçek videoları gerçek saymıyor. GenVideo'nun gerçek videoları biçim olarak çok tek düze (hepsi ~10 sn, çoğu 640x360; `KARARLAR.md` 17); model "gerçek"i bu tür videoların görüntüsü olarak öğrenmiş olabilir. Bu, ses tarafında ASVspoof'un tek stüdyolu gerçekleriyle yaşadığımız sorunun aynısı (`KARARLAR.md` 15). Gerçek dünyada da yanlış alarm demek. Birleştirme bu yüzden Celeb-DF'de yüz dalının tek başına sonucunu (%19,1) bozuyor (%23,0)

**5.5b Kare dalı iki veri setiyle ✓** — `clip_baslik_egit.py --veri-seti birlesik`, `video_birlestir.py --kare-basligi`
- **Dürüstlük notu:** Bu deney 5.5'in val sonucu görüldükten sonra tasarlandı. Test kümesine dokunulmuyor; ama val'de yapılan seçim sayısı artıyor, raporda belirtilecek
- [x] Kare başlığı Celeb-DF ve GenVideo'nun train videolarıyla birlikte eğitilir; gerçek sınıfı iki farklı kaynaktan gelir. Val sonuçları veri setlerine göre de ayrılır. Sahte veriyle denendi
- [x] Lojistik regresyon ve MLP eğitilir; ikisi de kare dalı olarak `video_birlestir.py`'de denenir. **Seçim kuralı (önceden):** üç kare başlığı (GenVideo MLP, birleşik lojistik regresyon, birleşik MLP) × dört dal yöntemi arasından iki veri setinin ortalama val EER'ı en düşük olan; eşitlikte daha basit olan
- [x] Çalıştırıldı (19 Aralık; lojistik regresyon 10 sn, MLP 158 sn). Train 17.573 video, val 2.997
- **Kare başlığı tek başına (val EER %, kare skorlarının ortalaması; AUC parantez içinde):**

  | Kare başlığı | Celeb-DF | GenVideo |
  |---|---|---|
  | Yalnızca Celeb-DF ile, lojistik regresyon (5.4) | 20,72 (0,840) | — |
  | Yalnızca GenVideo ile, MLP (5.4) | — | 1,05 (0,998) |
  | İki veri setiyle, lojistik regresyon | 32,03 (0,733) | 2,24 (0,996) |
  | İki veri setiyle, MLP | 25,57 (0,833) | 1,34 (0,998) |

  Birleşik eğitimde alt küme satırları (`_val_gruplar.csv`) öteki sınıfın **iki veri setindeki** bütün videolarıyla karşılaştırılıyor; 5.4'teki alt küme sonuçlarıyla karşılaştırılamaz. Karşılaştırılabilir olanlar veri seti satırları
- **Dal birleştirme (val, medyan; ortalama EER %):**

  | Kare dalı | Yalnızca kare | Büyüğü | Ortalaması | Öğrenilen |
  |---|---|---|---|---|
  | Yalnızca GenVideo, MLP (5.5) | 20,95 | 20,95 | 12,10 | 17,07 |
  | İki veri seti, lojistik regresyon | 16,52 | 12,94 | 12,61 | 16,71 |
  | **İki veri seti, MLP** | 11,95 | 12,51 | **11,11** | 12,48 |

- **Seçilen: iki veri setiyle eğitilen MLP kare dalı + iki dalın ortalaması** (`video_clip.yaml`'da `kare_basligi: kare_birlesik_mlp`). Val'de Celeb-DF %20,37, GenVideo %1,85 (`KARARLAR.md` 26)
- **Bulgular:**
  - Birleşik eğitim sorunu büyük ölçüde çözdü. Kare dalı tek başına Celeb-DF'de %40,79'dan %22,67'ye indi (medyanla); GenVideo'da bedeli küçük (%1,11 → %1,23)
  - Doğrusal başlık iki veri setini birlikte ayıramıyor (Celeb-DF %32); MLP gerekiyor. 5.4'te başlıklar arasında fark yoktu, burada açık fark var
  - Son sistem Celeb-DF'de yüz dalının tek başına sonucundan hâlâ biraz kötü (%20,37 ve %19,12); 309 videoda bu fark anlamlı değil. GenVideo'da yüz dalı biraz bozuyor (%1,23 → %1,85)
  - Öğrenilen birleştirme hiçbir kare dalında kazanmadı; 309 Celeb-DF videosu öğrenmek için az
  - **Eşik hâlâ sorun:** 0,5 eşiğinde Celeb-DF gerçeklerinin %48,6'sına yanlış alarm (GenVideo'da %0,8). EER %20 iken bu kadar yanlış alarm, skorların Celeb-DF'de sahte tarafına kaydığını gösteriyor. Muhtemel neden: birleşik eğitimde gerçek sınıfın yalnızca %7,5'i Celeb-DF'den (567 / 7.567), sahtelerin %33'ü (3.276 / 10.006); Celeb-DF biçimindeki videolar sahteye yakın öğreniliyor olabilir
- Demo için eşik ayrı bir adımda seçiliyor (5.5c)

**5.5c Karar eşiği ✓** — `degerlendirme/esik.py`, `araclar/video_esik_sec.py`, `video_clip.yaml` (`birlestirme.kare_yontemi`, `birlestirme.dal_yontemi`, `esik`)
- EER sıralamanın kalitesini ölçer; demoda bir videoya "sahte" ya da "gerçek" demek için eşik gerekiyor. 0,5'te Celeb-DF gerçeklerinin %48,6'sına yanlış alarm var, GenVideo'da %0,8 (5.5b)
- [x] `video_birlestir.py` her val videosunun iki dal skorunu da kaydediyor (`video_dal_skorlari_<kare başlığı>.csv`); eşik bu tablodan seçiliyor, model yeniden çalıştırılmıyor. Son sistemin yöntemleri (`medyan`, `ortalama`) `video_clip.yaml`'a yazıldı; tablo başka bir kare yöntemiyle hesaplanmışsa script duruyor
- [x] **Seçim kuralı (önceden):** iki veri setinin dengeli hatalarının ((yanlış alarm + kaçırılan) / 2) ortalamasını en aza indiren eşik. Aday eşikler sıralı skorların ardışık ortaları; birden fazla aday eşitse ortadaki. Skoru eşikten büyük video "sahte" sayılıyor
  - Gerekçe: iki veri seti eşit ağırlıkta; tek havuzda eşiği GenVideo belirlerdi (val'in 2.688 / 2.997'si). Yanlış alarm ve kaçırma da eşit ağırlıkta; demoda hangisinin daha pahalı olduğuna dair veriye dayalı bir gerekçemiz yok
  - Karşılaştırma için 0,5 ve tek havuzdaki EER noktasının eşiği de ölçülüyor; seçimi değiştirmiyor
- [x] Eşik aynı val kümesinde hem seçilip hem ölçüldüğü için sonuç iyimser. Ne kadar iyimser olduğu 5 katlı çapraz doğrulamayla tahmin ediliyor: her video, kendisini görmeden seçilen bir eşikle karar alıyor
- [x] Seçilen eşikte alt küme başına "sahte" denilen pay (yüzü olan ve olmayan videolar ayrı): `video_esik_alt_kumeler.csv`. Seçilen eşik ve val oranları `raporlar/metrikler/video_esik.yaml`'a yazılıyor; demo ve Faz 6 bunu okuyacak. **Eşik Faz 6'da test kümelerinde değiştirilmeden kullanılır**
- [x] Fonksiyonlar testli (`testler/test_esik.py`); sahte veriyle uçtan uca denendi
- [x] Yerelde çalıştırıldı (19 Aralık)
- **Sonuçlar (val, %):**

  | Eşik | Değer | Celeb-DF yanlış alarm | Celeb-DF yakalanan | GenVideo yanlış alarm | GenVideo yakalanan | Ortalama dengeli hata |
  |---|---|---|---|---|---|---|
  | 0,5 | 0,50 | 48,61 | 95,15 | 0,80 | 97,39 | 14,22 |
  | Tek havuzda EER | 0,50 | 48,61 | 95,15 | 0,80 | 97,47 | 14,20 |
  | **Dengeli (seçilen)** | **0,73** | 20,14 | 84,24 | 0,80 | 80,05 | 14,16 |
  | Dengeli, çapraz doğrulama | 0,50–0,81 | 36,11 | 85,45 | 0,80 | 86,20 | 16,32 |

- Kurala göre eşik **0,73**. Ama bu eşik demo için kullanılmayacak:
  - **Kazanç yok:** Dengeli eşiğin hatası 0,5'tekiyle aynı (14,16 ve 14,22); çapraz doğrulamada daha kötü (16,32). Katların eşikleri 0,50 ile 0,81 arasında değişiyor; seçim kararsız
  - **Asıl sorun:** 0,73'te yüzü olan GenVideo sahtelerinin yalnızca %6–11'i yakalanıyor; yüzü olmayanların %96–100'ü (`video_esik_alt_kumeler.csv`). Yüz dalı yalnızca Celeb-DF'nin yüz değiştirme sahtelerini gördü; üretilmiş bir yüze "gerçek" diyor ve ortalama, kare dalının yüksek skorunu 0,5 civarına çekiyor. 0,5'te bu videolar sınırda yakalanıyordu, eşik yükselince kaçıyor. Projenin hedeflediği türden videolar (ör. bir siyasetçiye halay çektirilen video) tam bu grupta
  - EER her veri setinde eşikten bağımsız olduğu için bu sorun 5.5'te görünmedi (GenVideo EER %1,85)
  - Celeb-DF'de 0,73'te yanlış alarm Celeb-real'de %24,5, YouTube-real'de %10,9
- Düzeltme 5.5d'de
- **Sınırlılık:** Val'deki üreticiler eğitimdekilerle aynı. 5.4b'de görülmemiş üreticilerde skorların aşağı kaydığı görüldü (Latte'nin yalnızca %23–30'u yakalandı); bu eşik görülmemiş üreticilerde de daha az sahte yakalayabilir

**5.5d Yüz dalı iki veri setiyle ve eşikli seçim ✓** — `clip_baslik_egit.py --veri-seti birlesik --kaynak yuz`, `video_birlestir.py --yuz-basligi`, `degerlendirme/esik.py` (`capraz_esikler`, `grup_hata_oranlari`)
- **Dürüstlük notu:** 5.5c'nin sonucu görüldükten sonra tasarlandı. Test kümelerine dokunulmuyor; val'de yapılan seçim sayısı artıyor, raporda belirtilecek
- Fikir 5.5b'dekiyle aynı: yüz dalı yalnızca yüz değiştirme sahtelerini gördüğü için üretilmiş yüzleri tanımıyor. GenVideo train'de 3.373 yüzlü video var; yüz dalı Celeb-DF ve GenVideo'nun yüzleriyle birlikte eğitilir. `KARARLAR.md` 18'deki kaygı (GenVideo'da yüzün olup olmaması sınıfla ilişkili) yüz dalını etkilemiyor: yüz dalı yalnızca yüzü olan videolara uygulanıyor, yüz var mı yok mu bilgisini görmüyor
- [x] `video_birlestir.py`: `--yuz-basligi` seçeneği; tablo adlarında iki başlık da var (eski tabloların adları da buna göre değiştirildi). Yeni ölçüt: eşik her video için çapraz doğrulamayla, o videoyu görmeden seçildiğinde iki veri setinin ortalama dengeli hatası (`ortalama_capraz_dengeli_hata`). Ayrıca yüzü olan GenVideo sahtelerinden yakalanan pay. Çapraz doğrulama fonksiyonları iki script'te kullanıldığı için `esik.py`'ye taşındı (testli). Sahte veriyle denendi
- **Neden yeni ölçüt:** EER her veri setinde eşikten bağımsız; 5.5c'deki sorun ancak tek bir eşik konunca görünüyor. Yeni ölçüt, gerçekte kullanılacak tek eşiği seçimin içine alıyor; eşik çapraz doğrulamayla seçildiği için de iyimser değil
- [x] Yüz başlığı birleşik veriyle eğitilir (lojistik regresyon 8 sn, MLP 96 sn; train 7.216 video, val 1.007)
- [x] `video_birlestir.py` üç yüz başlığıyla çalıştırılır; kare dalı iki veri setiyle eğitilen MLP (5.5b), sabit
- **Yüz başlığı tek başına (val EER %, kare skorlarının ortalaması):** birleşik lojistik regresyon Celeb-DF 25,57, GenVideo yüzleri 3,31; birleşik MLP 22,97 ve 0,85. Yalnızca Celeb-DF ile eğitilen lojistik regresyon Celeb-DF'de 20,42'ydi
- **Eşikli dengeli hata (val %, ortalama; eşik çapraz doğrulamayla):**

  | Yüz dalı | Yalnızca kare | Büyüğü | Ortalaması | Öğrenilen |
  |---|---|---|---|---|
  | Yalnızca Celeb-DF, lojistik regresyon | 12,66 | 13,35 | 16,32 | 12,30 |
  | İki veri seti, lojistik regresyon | 12,66 | 12,66 | 13,64 | 13,09 |
  | **İki veri seti, MLP** | 12,66 | **11,30** | 12,50 | 13,34 |

- **Yüzü olan GenVideo sahtelerinden yakalanan (%, aynı eşiklerle):**

  | Yüz dalı | Yalnızca kare | Büyüğü | Ortalaması | Öğrenilen |
  |---|---|---|---|---|
  | Yalnızca Celeb-DF, lojistik regresyon | 94,98 | 94,98 | **38,91** | 94,56 |
  | İki veri seti, lojistik regresyon | 94,98 | 94,98 | 90,38 | 92,05 |
  | İki veri seti, MLP | 94,98 | 97,91 | 94,14 | 95,40 |

- **Seçilen (olasılıklarla; 5.5e'de logit'le yeniden hesaplandı): yüz dalı iki veri setiyle eğitilen MLP, dallar büyüğüyle birleştiriliyor** (`video_clip.yaml`: `yuz_basligi: yuz_birlesik_mlp`, `dal_yontemi: en_yuksek`). Val'de EER Celeb-DF %17,47, GenVideo %1,26; eşikli dengeli hata Celeb-DF %18,81, GenVideo %3,79
- **Bulgular:**
  - 5.5c'deki sistem (Celeb-DF'li yüz dalı + ortalama) 12 seçeneğin en kötüsü (16,32); yüzlü üretilmiş videoların yalnızca %39'unu yakalıyor. Yeni ölçüt sorunu açıkça gösteriyor
  - İki dal da iki tür sahteyi tanıyınca "büyüğü" mantıklı hâle geliyor: dallardan biri "sahte" derse yeterli. Yüz dalı yalnızca yüz değiştirmeyi bilirken büyüğü almak işe yaramıyordu (13,35)
  - Celeb-DF'de EER %17,47; yalnızca Celeb-DF ile eğitilen yüz dalı aynı kare yöntemiyle (medyan) %19,12'ydi. İki dal Celeb-DF'de birbirini tamamlıyor (yüz dalı karelerin en yüksek skoruyla tek başına %16,86'ya iniyordu, 5.5; ama kare yöntemi bütün başlıklar için tek seçildi)
  - Seçilenle sonraki seçenekler arasındaki fark ~1 puan (11,30; 12,30; 12,50); 309 Celeb-DF videosunda anlamlı olmayabilir
  - Büyüğü alındığı için skorlar yukarı kayıyor: 0,5'te Celeb-DF gerçeklerinin %67'sine alarm. Eşik bu yüzden yeniden seçilmeli
- **Seçim kuralı (önceden):** 3 yüz başlığı (yalnızca Celeb-DF ile lojistik regresyon, birleşik lojistik regresyon, birleşik MLP) × 4 dal yöntemi arasından `ortalama_capraz_dengeli_hata`'sı en düşük olan. Eşitlikte önce daha basit dal yöntemi (yalnızca kare < büyüğü < ortalaması < öğrenilen), sonra daha basit yüz başlığı (sıra yukarıdaki gibi)
- [x] Seçilen sistem `video_clip.yaml`'a yazılır; eşik 5.5c'deki kuralla yeniden seçilir (`video_esik_sec.py`). Eşik 0,9999995 çıktı; nedeni ve düzeltmesi 5.5e'de

**5.5e Skor ölçeği: logit ✓** — `mimariler/video_baslik.py` (`ham_skor_hesapla`), `video_birlestir.py`, `video_esik_sec.py`
- **Bulgu:** 5.5d'deki sistemin dengeli eşiği 0,9999995 (1 − 5·10⁻⁷) çıktı. Başlıkların olasılıkları float32'de hesaplanıyor; 1'e bu kadar yakın yalnızca birkaç farklı değer var. Skoru **tam 1,0** olan videolar: GenVideo sahtelerinin 1.082 / 1.188'i, Celeb-DF sahtelerinin 121 / 165'i, Celeb-DF gerçeklerinin 14 / 144'ü, GenVideo gerçeklerinin 2 / 1.500'ü. Bu videolar birbirinden ayrılamıyor; eşik sıralamayı değil yuvarlamayı ölçüyordu. Celeb-DF gerçeklerinin ortanca skoru 0,995: MLP başlıkları Celeb-DF biçimindeki videolarda aşırı emin
- [x] **Düzeltme:** Başlıkların olasılığı yerine logit'i (log(p / (1 − p))) float64'te hesaplanıyor. Lojistik regresyonda `decision_function`; MLP'de scikit-learn'ün ileri yayılımı son sigmoid'den önce durduruluyor. Logit'in sigmoid'i olasılığı veriyor ve olasılık 1,0'a yapıştığında logit sıralamayı koruyor (testli)
- [x] `video_birlestir.py`'nin ikinci bölümü ve `video_esik_sec.py` logit'e geçti. Medyan ve büyüğü aynı anlamda; "ortalama" artık logitlerin ortalaması; öğrenilen birleştirme logitleri doğrudan kullanıyor (eskiden 10⁻⁶'da kırpılıyordu). 0,5 olasılığı logit'te 0. Eşik logit olarak seçiliyor, olasılık karşılığıyla yazılıyor. Olasılıkla yazılmış eski skor tabloları reddediliyor. Sahte veriyle denendi
- Bu bir ölçüm düzeltmesi, yeni bir seçenek değil: 5.5d'nin seçim kuralı aynen yeniden uygulanıyor. 5.4, 5.5'in birinci bölümü (kare → video) ve 5.5b'nin tabloları olasılıkla kaldı; oralarda da eşitlikler var (EER'ı biraz etkileyebilir), ama seçimler logit'e taşınan ikinci bölümde yapılıyor
- [x] `video_birlestir.py` üç yüz başlığıyla yeniden çalıştırıldı (19 Aralık)
- **Eşikli dengeli hata (val %, ortalama; logit):**

  | Yüz dalı | Yalnızca kare | Büyüğü | Ortalaması | Öğrenilen |
  |---|---|---|---|---|
  | Yalnızca Celeb-DF, lojistik regresyon | 13,37 | 14,01 | 11,96 | 13,41 |
  | İki veri seti, lojistik regresyon | 13,37 | 13,37 | 11,80 | 11,82 |
  | İki veri seti, MLP | 13,37 | 11,30 | 11,14 | **11,05** |

- **Seçilen (5.5d'nin kuralıyla): yüz dalı iki veri setiyle eğitilen MLP + öğrenilen birleştirme** (`video_clip.yaml`: `dal_yontemi: ogrenilen`). Val EER Celeb-DF %19,42, GenVideo %1,20; eşikli dengeli hata Celeb-DF %20,15, GenVideo %1,96; yüzlü GenVideo sahtelerinin %96,2'si yakalanıyor
- **Dürüst not:** İlk üç seçenek arasındaki fark 0,25 puan (11,05; 11,14; 11,30); val'in gürültüsü içinde. Kural öğreneni seçti, ama "büyüğü" ya da "ortalaması" da aynı derecede iyi sayılmalı. Öğrenilen birleştirme Celeb-DF'de EER bakımından daha kötü (%19,4; büyüğünde %17,5), GenVideo'da daha iyi (dengeli hata %2,0 ve %3,8)
- [x] Öğrenilen birleştirici val'in tamamıyla eğitilip kaydediliyor (`modeller/video_dal_birlestirici_<yüz>_<kare>.joblib`); test kümelerinde ve demoda bu model kullanılacak. Eşik ise çapraz doğrulama skorlarıyla seçiliyor: her video kendisini görmeyen bir modelden skor alıyor. Girdileri hazırlayan fonksiyon `birlestirme.py`'ye taşındı (`ogrenilen_oznitelikler`, testli)
- **Logit'in etkisi:** Celeb-DF'li yüz dalıyla ortalama, olasılıkta 16,32'ydi (yüzlü üretilmiş videoların %39'u yakalanıyordu), logit'te 11,96 (%84). Logitlerin ortalamasında çok emin olan dal baskın çıkıyor; yöntemlerin anlamı skor ölçeğine bağlı
- [x] Eşik yeniden seçildi (`video_esik_sec.py`, 5.5c'nin kuralıyla). **Logit 1,09 (olasılık 0,75).** Katların eşikleri 0,98–1,15; seçim kararlı
- **Sonuçlar (val, %):**

  | Eşik | Logit | Celeb-DF yanlış alarm | Celeb-DF yakalanan | GenVideo yanlış alarm | GenVideo yakalanan | Ortalama dengeli hata |
  |---|---|---|---|---|---|---|
  | 0,5 | 0,00 | 33,33 | 88,48 | 1,07 | 98,48 | 11,86 |
  | Tek havuzda EER | 0,35 | 28,47 | 85,45 | 0,87 | 98,23 | 11,41 |
  | **Dengeli (seçilen)** | **1,09** | 9,03 | 72,73 | 0,80 | 96,89 | 10,05 |
  | Dengeli, çapraz doğrulama | 0,98–1,15 | 11,81 | 71,52 | 0,80 | 96,89 | 11,05 |

- Bu eşikte Celeb-real'de yanlış alarm %12,2, YouTube-real'de %2,2; GenVideo gerçeklerinde %0–1,2. Üreticilerde yakalanan %94–100, yüzü olan ve olmayan videolarda benzer
- Seçilen eşiğin aynı val'deki sonucu çapraz doğrulamadakinden 1 puan iyimser (10,05 ve 11,05). Raporda çapraz doğrulama satırı kullanılacak
- **Takas:** Eşik iki veri setinde de yanlış alarmı düşük tutuyor, ama Celeb-DF sahtelerinin ~%28'i kaçıyor (0,5'te %12). Yanlış alarm ve kaçırmanın eşit ağırlıkta olması kuralın kendisinden geliyor (5.5c)
- `KARARLAR.md` 27
- **Not:** Logit, MLP'lerin aşırı eminliğini düzeltmiyor; yalnızca sıralamayı koruyor. Eşiğin gerçek dünyada ne kadar sağlam olduğu Faz 6'da görülecek

**5.6 İnce ayar (Colab, zaman kalırsa)**
- [ ] CLIP'in yalnızca LayerNorm parametrelerinin eğitilmesi (GenD yaklaşımı); dondurulmuş sonuçla karşılaştırılır

**5.7 EfficientNet karşılaştırması** — `mimariler/video_cnn.py`, `araclar/efficientnet_egit.py`, `ayarlar/video_cnn.yaml`
- Soru: deepfake tespitindeki standart yöntem (ImageNet ağırlıklı evrişimli bir ağın bütün katmanlarını eğitmek) kendi veri setinde iyi ama başka veride düşüyor mu, dondurulmuş CLIP temsiliyle karşılaştırınca?
- Kurgu (ölçümden önce yazıldı):
  - EfficientNet-B0 (timm, ImageNet ağırlıkları), bütün katmanlar Celeb-DF train'in yüz kırpıntılarıyla eğitilir. Her epoch'ta video başına ortalama 4 kare (rastgele, tekrarsız; şeritteki 16 kare birbirine çok benzediği için), yatay çevirme, AdamW (öğrenme oranı 1e-4), karışık hassasiyet, en fazla 15 epoch. Erken durdurma Celeb-DF val'de kare EER'ıyla (sabır 4); ses CNN'inin eğitim döngüsü (`egitim/egitici.py`)
  - Karşılaştırma: Celeb-DF val (kendi veri seti) ve GenVideo val (yüzü olan videolar; eğitimde görülmedi). Video skoru 16 kare logit'inin medyanı. CLIP tarafında aynı veriyle eğitilen başlıklar (`yuz_celebdf_v2_lojistik_regresyon`, `yuz_celebdf_v2_mlp`) ve referans olarak son sistemin yüz dalı (`yuz_birlesik_bozulmali_mlp`; GenVideo'yla da eğitildi, GenVideo onun için görülmemiş değil). Bütün modeller aynı videolarda ölçülür
  - Bozulmalı eğitim ve SBI yok: standart yöntemin en yalın hâli. Seçim Celeb-DF val'de yapıldığı için oradaki sonuç biraz iyimser; GenVideo val'e eğitimde ve seçimde hiç bakılmıyor
  - Beklenti: Celeb-DF val'de CLIP başlıklarına yakın ya da daha iyi; GenVideo val'de belirgin biçimde kötü
- [x] Kod: `KareSiniflandirici` (timm omurgası, tek logit), `KareVeriKumesi` (şeritlerin karelerini tek tek veriyor), `egitici.logitleri_hesapla` (olasılık yerine logit, float64), şeridi olan videoların tablosu ortak modüle taşındı (`veri_isleme/video/serit_tablosu.py`; `clip_oznitelik_cikar.py` de onu kullanıyor, sahte veride eski fonksiyonla aynı tablo). Testli (`test_video_cnn.py`); sahte veride rastgele ağırlıklarla uçtan uca denendi
- [x] Yerelde eğitim ve karşılaştırma (`efficientnet_egit.py`, 24 Aralık, RTX 3050): 15 epoch, epoch başına 2,1–3,6 dk (toplam ~42 dk). En iyi epoch 12 (Celeb-DF val kare EER %3,54). Model `modeller/video_efficientnet_b0_celebdf_v2.pt`, epoch günlüğü `video_efficientnet_epochlari.csv`
- **Sonuçlar (video EER %, AUC parantez içinde; aynı videolar: Celeb-DF val 309 video / 165 sahte, GenVideo val yüzlü 698 / 239):**

  | Model | Eğitim verisi | Celeb-DF val | GenVideo val |
  |---|---|---|---|
  | **EfficientNet-B0 (bütün katmanlar)** | Celeb-DF yüzleri | **2,25** (0,996) | 49,73 (0,493) |
  | CLIP + lojistik regresyon | Celeb-DF yüzleri | 19,12 (0,881) | 46,53 (0,564) |
  | CLIP + MLP | Celeb-DF yüzleri | 19,42 (0,877) | 47,28 (0,554) |
  | *Son sistemin yüz dalı (CLIP + MLP)* | *Celeb-DF ve GenVideo, bozulmalı* | *21,98 (0,864)* | *0,64 (0,999)* |

- **Bulgular:**
  - Kendi veri setinde EfficientNet açık ara önde (%19'a karşı %2,25). Beklentim "CLIP'e yakın" idi; fark çok büyük. Celeb-DF'teki zayıflığın nedeni dondurulmuş temsil: yüz değiştirmenin ince izlerini baştan sona eğitilen ağ yakalıyor, CLIP yakalamıyor. Seçim Celeb-DF val'de yapıldığı için %2,25 biraz iyimser; ama 17 puanlık fark bununla açıklanamaz
  - GenVideo'da yalnızca Celeb-DF ile eğitilen bütün yüz modelleri şans düzeyinde (%46–50). "EfficientNet CLIP'ten belirgin biçimde kötü olur" beklentisi de tutmadı; bu deneyde CLIP'in genelleme üstünlüğü görünmedi. Buradaki geçiş başka bir sahte türüne (yüz değiştirmeden tamamen üretilmiş videoya); Ojha vd.'nin bulgusu aynı türün farklı üreticileri arasında. Yüz değiştirmeyi öğrenen hiçbir model görmediği üretilmiş yüzleri tanımıyor
  - Son sistemi iki veri setiyle eğitme kararı (KARARLAR.md 26, 27) bu sonuçla destekleniyor
  - Sınırlılık: aynı türdeki veri setleri arası genelleme (Celeb-DF'ten başka bir yüz değiştirme veri setine) ölçülmedi; literatürde Celeb-DF ya da FF++ ile eğitilen CNN'ler burada sert düşüyor. Bunu ancak gerçek dünya kümesindeki yüz manipülasyonları gösterebilir
- Sonuç: EfficientNet son sisteme eklenmedi, karşılaştırma olarak raporlanıyor (`KARARLAR.md` 30). Üçüncü dal olarak eklenmesi "zaman kalırsa" listesinde 1. sıraya çıktı
- 5.6 (CLIP'in LayerNorm parametrelerinin eğitilmesi) bundan sonra; bu sonuçtan sonra daha da anlamlı (dondurulmuş temsilin sınırı görüldü)

**5.8 GenVideo: görülmemiş üreticilere genelleme (analiz ve deney planı, 24 Aralık)** — `KARARLAR.md` 31
- Soru: GenVideo tarafındaki sonuçlar nasıl yükseltilir? Önce sorunun nerede olduğunu ayırdım, sonra deneyleri ve seçim kurallarını ölçümden önce yazdım
- **Sorun nerede değil:** 5.7 tablosundaki %46–50 yalnızca Celeb-DF ile eğitilen yüz modellerine ait; başka bir sahte türünü hiç görmeyen modelin şans düzeyinde kalması beklenen bir sonuç. Son sistem GenVideo val'de iyi: yüz dalı EER %0,64; sistem çapraz doğrulamada yanlış alarm %0,9, yakalanan %96,9
- **Sorun nerede:** Val'deki üreticiler eğitimdekilerle aynı. Görülmemiş bir üreticide durum çok farklı (5.4b):
  - EER ortalama ~%9 (görülmüşlerde ~%1,4); Latte'de %19
  - AUC yüksek kalıyor (0,89–0,998), ama 0,5 eşiğinde görülmemiş Latte videolarının yalnızca %23–30'u, OpenSora'nın %71–75'i yakalanıyor. Son sistemin eşiği 0,5'ten yüksek (olasılık 0,66); görülmemiş üreticilerde yakalanan pay büyük ihtimalle daha da düşük
  - Gerçek dünyadaki videoların hemen hepsi görülmemiş üreticilerden (Veo, Sora, Kling gibi). Asıl iyileştirilmesi gereken sayı bu
- **Teşhis (kök nedenler):**
  1. **Az üretici:** Eğitimde 4 üretici var. Model "bu dört üreticinin görüntüsü"nü öğreniyor, "üretilmiş video"yu değil. SVD dışarıda bırakılınca neredeyse hiç fark etmemesi (%1,2–1,5), Latte'nin ise %19'a çıkması bunu gösteriyor: Latte ötekilere benzemiyor (bulanık, yüksek frekansı düşük; `KARARLAR.md` 24). GenVideo'yu tanıtan çalışmada (Chen vd., 2024) eğitimde 10 üretici var; bizde 4
  2. **Yalnızca son katman, yalnızca anlam:** Dondurulmuş CLIP'in son katmanı daha çok içeriği ve anlamı kodluyor. Kareler 224'e küçültülüp JPEG'lendiği için ince üretim izlerinin bir kısmı zaten siliniyor (`KARARLAR.md` 24). Model, görülmemiş üreticide işe yaramayan ipuçlarına (stil, çizgi film görüntüsü, renk) dayanıyor olabilir. Ses tarafında aynı sorun XLS-R'ın orta katmanlarıyla çözülmüştü (`KARARLAR.md` 20); görüntüde de ara katmanların düşük düzeyli bilgi taşıdığı ve görülmemiş üreticilere daha iyi genellediği gösterilmiş (Koutlis ve Papadopoulos, 2024)
  3. **Zaman bilgisi yok:** Her kare ayrı skorlanıyor, kareler arasındaki ilişkiye hiç bakılmıyor. Üretilmiş videoların hareketi gerçekten daha düzgün (Zheng vd., 2025: kareler arası farkların farkı). Chen vd.'nin (2024) görülmemiş üretici deneyinde en iyi sonuç zamanı modelleyen bir yöntemden geliyor; ama ince ayarlı CLIP de güçlü bir rakip, yani kazanç garanti değil. Ama bizde bu bilgi CLIP özniteliklerinde zaten var ve kullanılmıyor
  4. **Eşik görülmüş üreticilere göre seçiliyor:** Eşik, sahtelerin hepsi görülmüş üreticilerden olan val'de seçildi. Görülmemiş üreticinin skorları daha düşük; sıralama korunsa da eşiğin altında kalıyorlar
  5. **5.4b eski kurgudaydı:** Görülmemiş üretici ölçümü yalnızca GenVideo ile eğitilen, bozulmasız kare başlığıyla yapıldı. Son sistem (iki veri seti, bozulmalı MLP, iki dal, öğrenilen birleştirici, eşik) bu protokolle hiç ölçülmedi. Yani şu an elimizde iyileştirmeleri karşılaştıracağımız doğru bir başlangıç sayısı yok
- **Ölçüt ve seçim kuralı (ölçümden önce):**
  - Birincil ölçüt: son sistemin bütün parçalarıyla (iki dal, birleştirici) yapılan "üretici dışarıda" ölçümünde (5.8a) dört üreticinin ortalama görülmemiş EER'ı
  - Bir değişiklik ancak bu ortalamayı en az 1 puan düşürürse alınır. Dört katlı bir ölçümde daha küçük farklar gürültü sayılır. Eşitlikte daha basit olan
  - Koruma: Celeb-DF val dengeli hatası (çapraz doğrulama) 2 puandan, GenVideo görülmüş val dengeli hatası 1 puandan fazla kötüleşirse değişiklik alınmaz
  - Her değişiklik önce tek başına bugünkü sisteme karşı ölçülür; kazandıranlar sonunda bir kez birlikte ölçülür
  - Raporda ikincil olarak seçilen eşikte görülmemiş üreticilerden yakalanan pay ve AUC verilir
  - **Ek (25 Aralık, 5.8a'dan sonra, hiçbir aday ölçülmeden önce):** İkinci bir koruma ölçütü: görülmemiş sahtelerin **Celeb-DF val gerçeklerine karşı** ortalama EER'ı (5.8a'da %32,2). Bir değişiklik bunu 2 puandan fazla kötüleştirirse alınmaz. Neden: GenVideo'nun gerçekleri modelin çok iyi tanıdığı tek bir kaynaktan geliyor; birincil ölçüt bu kaynağı tanımayı da ödüllendiriyor (5.8a'nın bulguları). Kural, hiçbir aday ölçülmeden eklendi
  - SEINE ve ZeroScope (GenVideo testi) Faz 6'ya kadar açılmaz. Val'de yapılan seçim sayısı artıyor; raporda yazılır
- **Adımlar (sıra maliyete ve beklenen kazanca göre; kazançlar tahmin, ölçüm değil):**
  - [x] **5.8a Başlangıç ölçümü: son sistemle üretici dışarıda.** Her katta bir üretici (SVD, OpenSora, Latte, pika) dışarıda bırakılır. Yüz ve kare dalları train'in geri kalanıyla (Celeb-DF dahil, bozulmalı kopyalarla) eğitilir; birleştirici val'in geri kalanıyla eğitilir. Dışarıdaki üreticinin bütün train ve val videoları skorlanır (yüzü olanlar iki dalla, olmayanlar kare dalıyla, son sistemdeki gibi). Görülmemiş ve görülmüş EER, AUC ve iki eşikte (0,5 ve son sistemin eşiği) yakalanan pay. Kat başına iki MLP eğitimi; tahmini çalışma ~40–60 dk. Bu sayı sonraki bütün adımların karşılaştırma noktası. Kazancı yok, ama olmadan hiçbir iyileştirme seçilemez
    - [x] Kod: `araclar/video_uretici_disarida.py`, `video_clip.yaml` (`uretici_disarida`). Kat başlıkları son sistemin başlıklarıyla aynı kurguda olmalı (adlarından denetleniyor). Ölçümler: görülmemiş, görülmüş ve Celeb-DF val; EER, AUC, kare dalının tek başına EER'ı, 0'da ve son sistemin eşiğinde yakalanan pay ve yanlış alarm. Video başına dal ve son skorlar `video_uretici_disarida_skorlar.csv`'ye yazılıyor (5.8b bunlarla yapılacak). `--ureticiler` ile tek kat (çıktılar `_kismi`)
    - [x] İki script'te kullanılan fonksiyonlar `kaynak/`'a taşındı: `veri_setlerini_oku` ve `egitim_bolumleri` (`video_oznitelik.py`), `birlestirici_olustur` ve `birlestirici_egit` (`birlestirme.py`); testli. Sahte veride `clip_baslik_egit.py` ve `video_birlestir.py` taşımadan önceki çıktıların birebir aynısını üretti
    - [x] Sahte veriyle denendi. Hiçbir üretici dışarıda bırakılmayınca kat başlıkları kayıtlı son sistem başlıklarıyla tam aynı skorları veriyor (fark 0,0): eğitim kurgusu son sistemle aynı
    - [x] Yerelde çalıştırıldı (24 Aralık; dört kat ~81 dk, kat başına 12–38 dk). Tahminim (30–40 dk) yanlıştı
    - **Sonuçlar (%; AUC hariç; eşik: son sistemin eşiği, logit 0,6849):**

      | Dışarıdaki | 5.4b görülmemiş EER (MLP) | Görülmemiş EER | AUC | Kare dalı tek başına | Yakalanan (0) | Yakalanan (eşik) | Görülmüş EER | Celeb-DF EER |
      |---|---|---|---|---|---|---|---|---|
      | Latte | 18,54 | 16,40 | 0,912 | 17,50 | 17,5 | 11,8 | 1,47 | 14,87 |
      | OpenSora | 7,11 | 5,87 | 0,986 | 6,25 | 71,8 | 63,7 | 1,29 | 17,47 |
      | pika | 8,08 | 6,61 | 0,985 | 7,13 | 76,7 | 69,9 | 1,51 | 22,32 |
      | SVD | 1,23 | 1,26 | 0,999 | 1,34 | 99,1 | 98,4 | 1,97 | 19,07 |
      | **Ortalama** | 8,7 | **7,54** | 0,970 | 8,06 | 66,3 | **61,0** | 1,56 | 18,43 |

      Gerçekler her katta GenVideo val'in 1.500 gerçek videosu; yanlış alarm eşikte %0,5–1,1. Celeb-DF val'de yanlış alarm eşikte %20–26 (son sistem çapraz doğrulamada %20,8), yakalanan %80–87
    - **Bulgular:**
      - **Başlangıç sayısı: görülmemiş üretici ortalaması %7,54.** 5.8'deki bütün iyileştirmeler bununla karşılaştırılır
      - Son sistem eski kurgudan biraz daha iyi genelliyor (8,7 → 7,54); SVD dışındaki her üreticide 1–2 puan. İki veri setiyle ve bozulmalı kopyalarla eğitmenin etkisi olabilir
      - **Eşik sorunu beklediğimden büyük.** Sıralama iyi (AUC 0,91–0,999), ama son sistemin eşiğinde görülmemiş Latte videolarının yalnızca %11,8'i yakalanıyor; ortalama %61. EER noktasında Latte'nin ~%84'ü yakalanırdı
      - Takas: Eşiğin altında kalan sahteler GenVideo gerçeklerinden yine de yukarıda (yanlış alarm %0,8). Ama eşik iki veri seti için ortak ve Celeb-DF gerçeklerinde yanlış alarm zaten %24. Eşiği düşürmek Celeb-DF'te yanlış alarmı artırır; 5.8b'nin asıl sorusu bu
      - Katın sistemi son sisteme yakın (Celeb-DF EER ve yanlış alarm benzer); son sistemin eşiğini katlara uygulamak makul bir yaklaşım
      - Celeb-DF EER'ı katlar arasında 14,9–22,3; 309 videoda bu oynama gürültü. Hiçbir kat Celeb-DF'i bozmuyor
      - Kare dalı tek başına birleşik sistemden biraz kötü (8,06 ve 7,54): yüz dalı ve birleştirici görülmemiş üreticide de küçük bir katkı veriyor
    - **Skorların incelenmesi (25 Aralık, `video_uretici_disarida_skorlar.csv`):**
      - **Model "gerçek" sınıfını büyük ölçüde "GenVideo'nun gerçek videosu" olarak öğrenmiş.** Val'de kare dalı logit'lerinin ortancası GenVideo gerçeklerinde −90,6, Celeb-DF gerçeklerinde +1,5; son skorda −11,2 ve −0,5. GenVideo sahtelerinde +54,3, Celeb-DF sahtelerinde +19,0
      - Görülmemiş sahteler başka bir kaynaktan gelen gerçeklere (Celeb-DF val'in 144 gerçeği) karşı çok daha zor ayrılıyor:

        | Görülmemiş üretici | GenVideo gerçeklerine karşı EER / AUC | Celeb-DF gerçeklerine karşı EER / AUC |
        |---|---|---|
        | Latte | 16,4 / 0,912 | 61,7 / 0,324 |
        | OpenSora | 5,9 / 0,985 | 32,5 / 0,757 |
        | pika | 6,6 / 0,985 | 29,1 / 0,781 |
        | SVD | 1,3 / 0,999 | 5,5 / 0,985 |
        | **Ortalama** | **7,5 / 0,970** | **32,2 / 0,712** |

      - İçerik farkı (Celeb-DF'de hep yüz var) bunu açıklamıyor: yalnızca yüzü olan görülmemiş sahtelerle de aynı sonuç (Latte: yüzlü GenVideo gerçeklerine karşı AUC 0,991, Celeb-DF gerçeklerine karşı 0,397)
      - Sonuç: %7,54 iyimser. Gerçek dünyadaki gerçek videolar büyük ihtimalle GenVideo gerçeklerine değil, Celeb-DF gerçeklerine daha çok benzeyecek. Biçim tuzağının (`KARARLAR.md` 17) içerik ve kaynak düzeyindeki hâli: ön işleme çözünürlüğü ve süreyi eşitliyor, ama kaynağın görüntüsünü eşitlemiyor
  - [x] **5.8b Eşik ve kalibrasyon — iptal (25 Aralık).** 5.8a'nın skorlarıyla incelendi, bir şey kazandırmıyor:
    - Eşik kuralı (iki veri setinin dengeli hatasının ortalaması) GenVideo sahteleri yerine görülmemiş skorlarla çalıştırılınca eşik logit 0,95 çıkıyor (bugünkü 0,68). Eşiği Celeb-DF belirliyor; görülmemiş skorlar seçimi değiştirmiyor
    - Eşiği düşürmenin bedeli çok yüksek (katların ortalaması): eşik 0'da Celeb-DF yanlış alarm %24,0 → %39,4, görülmemiş yakalanan %60,9 → %66,3; eşik −2'de %70,7 ve %79,9
    - Dal başına Platt ölçeklemesi işe yaramaz: öğrenilen birleştirici dalların logit'leri üzerinde doğrusal bir model; her dala önce doğrusal bir ölçekleme uygulamak birleştiricinin öğreneceği ağırlıkları değiştirir, kararı değil. Yanlış bir öneriydi
    - Yüzü olan ve olmayan videolar için ayrı eşik de çözmüyor: yüzsüz videolarda eşik −2'de GenVideo yüzsüz gerçeklerde yanlış alarm %5,6, görülmemiş yüzsüz sahtelerde yakalanan %79,9 (Latte %38,7)
    - Asıl darboğaz eşik değil, Celeb-DF gerçeklerinin yüksek skorları (ortanca −0,5, eşiğin hemen altı). Celeb-DF'te gerçekle sahteyi daha iyi ayıran bir yüz dalı (ör. "zaman kalırsa" listesinin 1. maddesi, EfficientNet) eşiği aşağı çekmeye izin verip GenVideo'da da yakalanan payı artırabilir
    - Aşağıdaki maddeler ilk plandı; yapılmadı:
    - Dalların logit'leri birleştirilmeden önce ayrı ayrı aynı ölçeğe getirilir (her dal için Platt ölçeklemesi; "zaman kalırsa" listesindeki 2. madde buraya alındı). Kare dalının logit aralığı yüz dalınınkinden çok geniş (7.2'deki pika videosu)
    - Eşik kuralı aynı kalır (iki veri setinin dengeli hatasının ortalaması), ama GenVideo sahtelerinin skorları görülmüş val yerine 5.8a'nın görülmemiş skorlarından alınır. Yani eşik "görülmemiş bir üreticiyle karşılaşınca" durumuna göre seçilir
    - EER'ı değiştirmez; eşikte yakalanan payı değiştirir. Bedeli büyük ihtimalle Celeb-DF'te biraz daha fazla yanlış alarm; ikisi de raporlanır. Süre 1–2 saat
  - [x] **5.8c CLIP ara katmanları (orta grup alındı, 28 Aralık).** Aynı ViT-B/16'nın birkaç ara bloğunun (ör. 4, 6, 8, 10 ve son blok) CLS çıktıları birlikte alınır; başlık bunların üstünde eğitilir (Koutlis ve Papadopoulos, 2024). Öznitelikler yeniden çıkarılır (temiz ve bozulmalı; önceki çıkarma ~36 dk sürmüştü). float16 ile 5 blok × 768 boyut × 16 kare × ~20.500 video ~2 GB. Ses tarafındaki orta katman bulgusuyla aynı fikir. Süre 3–4 saat. Beklenen: görülmemiş üretici ortalaması ~%9 → %5–7. Bence ilk denenecek model değişikliği bu
    - **Dikkat (5.8a'dan sonra):** Ara katmanlar düşük düzeyli izleri taşıyor; model GenVideo gerçeklerinin kaynağını (sıkıştırma, kamera, işleme) daha da iyi tanıyabilir. Birincil ölçüt iyileşip Celeb-DF gerçeklerine karşı ölçüt kötüleşirse bu olmuş demektir
    - **Tasarım (27 Aralık, ölçümden önce):**
      - Bellek: başlıklar her kareyi ayrı örnek olarak eğitiyor (kare dalında ~722.000 satır). 5 bloğu yan yana koymak (3.840 boyut) yalnızca bu tabloyu float32'de ~11 GB yapıyor; kopyalarıyla 16 GB'a sığmıyor. Bu yüzden ses tarafındaki gibi blok gruplarının ortalaması alınıyor (`KARARLAR.md` 20)
      - ViT-B/16'nın 12 bloğu üç gruba ayrılıyor: **alt (1–4), orta (5–8), üst (9–12)**. Her bloğun CLS çıktısı (768 boyut, son katman normalizasyonundan ve izdüşümden önce) önce kendi içinde normalize ediliyor (öğrenilen ölçek ve kayma olmadan katman normalizasyonu; bloklar arasında ölçek farkı var, son bloklar ortalamaya baskın çıkmasın diye), sonra grubun ortalaması alınıyor. Grup başına 768 boyut (bugünkü öznitelik 512). Kare dalının eğitim tablosu ~2,2 GB
      - Üç grup tek geçişte çıkarılıyor (`clip_oznitelik_cikar.py --ara-katmanlar`): Celeb-DF ve GenVideo'nun train, val ve bozulmalı kopyaları; MSR-VTT. Klasörler `veri/islenmis/video/clip_ara_<grup>/`. Kodlayıcının ileri yayılımı adım adım tekrarlanıyor; son çıktının kodlayıcının kendi çıktısıyla aynı olduğu testli
      - Her aday bir sistem: iki dal da (yüz ve kare) aynı grubu kullanıyor; başlıklar, kare yöntemi, birleştirici ve eşik kurgusu aynı. Ölçüm: `video_uretici_disarida.py --ureticiler Latte OpenSora SVD pika --dis-gercek msrvtt --ad yeni_ureticiler --oznitelik clip_ara_<grup>`; karşılaştırma noktası `video_uretici_disarida_yeni_ureticiler.csv`
      - Adaylar: üç grubun üçü de ölçülür (3 karşılaştırma)
    - **Seçim kuralı (27 Aralık, ölçümden önce; 5.8'in kuralının yerine, bundan sonraki adımlar için de):**
      - Birincil ölçüt: görülmemiş sahtelerin **üç gerçek kaynağa karşı** EER'larının ortalaması: GenVideo gerçekleri, Celeb-DF val gerçekleri ve MSR-VTT gerçekleri. Başlangıç (yeni üreticilerle): (7,24 + 25,57 + 19,07) / 3 = **17,29**. Gerekçe: yeni üreticilerin ölçümü (5.8e) eski birincil ölçütün tek başına yanıltıcı olabildiğini gösterdi; bir değişiklik bir gerçek kaynağı daha iyi tanıyarak kazanmamalı
      - Alınır, eğer birincil ölçüt en az 1 puan iyileşirse (**≤ 16,29**) ve üç ölçümden hiçbiri 2 puandan fazla kötüleşmezse (GenVideo ≤ 9,24; Celeb-DF gerçekleri ≤ 27,57; MSR-VTT ≤ 21,07)
      - Korumalar: Celeb-DF EER ≤ 20,84 (18,84 + 2); görülmüş ≤ 2,07 (1,07 + 1)
      - Birden fazla aday kuralı geçerse birincil ölçütü en iyi olan alınır; ikisi arasındaki fark 0,5 puandan küçükse orta grup tercih edilir (ses tarafındaki bulgu ve Koutlis ve Papadopoulos, 2024)
      - İkincil olarak raporlanır: eşikte yakalanan görülmemiş sahte, eşikteki yanlış alarmlar, AUC. MSR-VTT zaten val sayılıyor
    - [x] Kod (27 Aralık, testli, sahte veriyle denendi): `clip_oznitelik.py` (`blok_ciktilari`, `grup_ortalamalari`, `clip_ara_oznitelikleri`, `gruplari_denetle`), `clip_oznitelik_cikar.py --ara-katmanlar`, `video_clip.yaml` (`ara_katmanlar`), `video_uretici_disarida.py --oznitelik`. Denemeler:
      - Adım adım ileri yayılımın son çıktısı kodlayıcının kendi çıktısıyla birebir aynı (fark 0)
      - Saklanan grup öznitelikleri bağımsız bir hesapla aynı (fark yalnızca float16 yuvarlaması, en çok 0,001); bilgi tabloları ve bozulma parametreleri son çıktının tablolarıyla birebir aynı; tekrar çalıştırınca parçalar atlanıyor
      - `--ara-katmanlar` olmadan çıkarma ve `--oznitelik` olmadan ölçüm eskisiyle bayt bayt aynı. Son çıktının birebir kopyası olan bir klasörle ölçüm aynı sonucu, gürültüden oluşan bir klasörle her ölçümde şans düzeyini verdi (EER %45–52): hiçbir okuma son çıktının klasörüne kaçmıyor
      - Bellek tahmini: kare dalında float32 tablonun her kopyası ~2,2 GB (Kinetics ölçümünde 1,9 GB'tı ve sığdı); en yüksek kullanım ~9–10 GB
    - [x] Üç grubun öznitelikleri çıkarılır (temiz, bozulmalı, MSR-VTT); üç ölçüm; seçim kuralı uygulanır
      - Çıkarma (27–28 Aralık gecesi): temiz ~43 dk, bozulmalı ~44 dk, MSR-VTT ~13 dk; kare başına ~4,2 ms (son çıktıyla aynı hız). Ölçümler: alt ~228 dk, orta ~117 dk, üst ~83 dk (katlar arasında 9–96 dk; MLP'nin erken durdurması)
      - **Sonuçlar (katların ortalaması, %):**

        | Öznitelik | Görülmemiş, GenVideo gerçeklerine karşı | Celeb-DF gerçeklerine karşı | MSR-VTT'ye karşı | **Birincil (ortalama)** | Celeb-DF EER | Görülmüş |
        |---|---|---|---|---|---|---|
        | Son çıktı (başlangıç, 5.8e) | 7,24 | 25,57 | 19,07 | 17,29 | 18,84 | 1,07 |
        | alt (1–4) | 8,89 | 26,07 | 15,06 | 16,67 | 23,14 | 1,74 |
        | **orta (5–8)** | **5,55** | **21,22** | **10,65** | **12,47** | **12,92** | **0,50** |
        | üst (9–12) | 5,37 | 22,75 | 15,50 | 14,54 | 14,07 | 0,53 |

      - Kural: alt geçmedi (birincil 16,67 > 16,29; Celeb-DF koruması da aşıldı: 23,14 > 20,84). Orta ve üst geçti (tek tek sınırlar ve korumalar içinde). Birincil ölçütü en iyi olan orta; üstle farkı 2,07 puan (eşitlik payı 0,5). **Seçilen: orta grup (5–8. bloklar)**
      - Orta grupla ikincil ölçümler (son çıktıya göre): eşikte yakalanan görülmemiş sahte %66,7 → %72,1; eşikte yanlış alarm Celeb-DF gerçeklerinde %13,9 → %5,6, MSR-VTT'de %8,2 → %2,2, GenVideo'da %0,58 → %0,42; görülmemiş AUC 0,970 → 0,976. Eşik son sistemin eski eşiği; yeniden kurulurken yeniden seçilecek
      - Katlar (orta, son çıktıya göre): Latte GenVideo gerçeklerine karşı 18,72 → 16,52, Celeb-DF gerçeklerine karşı 59,69 → 60,36 (değişmedi), MSR-VTT'ye karşı 40,20 → 27,74; OpenSora 4,98 → 3,90; SVD 0,52 → 0,26; pika 4,74 → 1,51. Latte hâlâ en zor üretici; özellikle Celeb-DF gerçeklerine karşı
      - Yorum: orta bloklar en iyisi; ses tarafındaki bulguyla (XLS-R'da orta katmanlar, `KARARLAR.md` 20) ve Koutlis ve Papadopoulos'un (2024) bulgusuyla uyumlu. Alt bloklar fazla düşük düzeyli (Celeb-DF kötüleşti). 5.8c'deki dikkat notunun (ara katmanlar kaynağı daha iyi tanır) karşılığı görülmedi: kaynaktan bağımsız iki ölçüm de iyileşti. Celeb-DF'teki kazanç (18,84 → 12,92) şimdiye kadarki en büyük Celeb-DF iyileşmesi; kare dalı tek başına Celeb-DF'te de iyileşti (25,55 → 23,54)
      - [ ] Son sistem orta grupla yeniden kurulur (5.8'in son maddesi)
        - [x] Kod (28 Aralık, testli, sahte veriyle denendi): sistemin özniteliği `video_clip.yaml`'da tek anahtar (`birlestirme.oznitelik: clip_ara_orta`); eşik kaydına da yazılıyor ve `sistem_oku` ikisini karşılaştırıyor (anahtar yoksa son çıktı, eski kayıtlar aynen okunuyor; son çıktıyı kullanan sistemin adı değişmiyor). `clip_baslik_egit.py --oznitelik` (başlık adının sonuna `_clip_ara_orta`; eski başlıkların üzerine yazılmıyor), `video_birlestir.py`, `video_esik_sec.py`, `video_test_degerlendir.py` ve tahminci (`VideoTahminci`, demo, `tahmin_kontrol.py`, ısı haritaları) klasörü sistemden alıyor. `video_uretici_disarida.py`'de `--oznitelik`'in varsayılanı artık son sistemin özniteliği. Ortak yardımcılar `video_sistemi.py`'de (`oznitelik_klasoru`, `oznitelik_eki`, `oznitelik_secenekleri`, `ara_grubu`, `sistem_degeri`)
        - Sahte veride: öznitelik klasörü son çıktının birebir kopyası olunca eski ayarla (son çıktı, eski adlar) ve yeni ayarla kurulan sistemin dal skorları, kare skorları, eşik ve eşik tabloları bayt bayt aynı; kayıtlarda yalnızca başlık adları ve öznitelik farklı. Üretici dışarıda ölçümü de aynı. Tahmincinin ara katman yolu ayrı testte (küçük, rastgele ağırlıklı CLIP)
        - Kurgu yeniden seçilmiyor (5.8a'daki gibi): kare yöntemi medyan, dal yöntemi öğrenilen birleştirici; `video_birlestir.py`'nin yazdırdığı karşılaştırma yalnızca raporlanır. Eşik 5.5c'nin kuralıyla yeniden seçilir
        - [x] Bilgisayarda (28 Aralık, ~35 dk): iki başlık, birleştirici (`--bozulmali-val`), eşik, `tahmin_kontrol.py` (kabul ölçütü aynı: en büyük fark 0,05 logit'ten küçük, karar uyuşmazlığı 0)
          - Başlıklar tek başına (val EER, video): yüz dalı Celeb-DF %11,96 (eski yüz dalı %21,98), GenVideo yüzleri %0,11; kare dalı Celeb-DF %24,92, GenVideo %0,50. Kare başlığının eğitimi 23 dk (öncekinde 5,5 dk; 768 boyut ve yedi üretici)
          - Birleştirici: kare yöntemi yine medyan seçildi; dal yöntemlerinin üç kuralı da (ortalama EER, eşikli dengeli hata, temiz ve bozulmalı ortalaması) öğreneni seçti, kurgu aynı kaldı. Celeb-DF EER %11,66 (eski sistemde %19,37), GenVideo %0,60
          - **Yeni eşik: logit 0,1848 (olasılık 0,546)**; eskisi 0,6849. Çapraz doğrulamada katların eşikleri −0,016–0,185
          - **Sonuçlar (val, %):**

            | | Eski sistem (5.2) | Yeni sistem |
            |---|---|---|
            | Ortalama dengeli hata, eşik çapraz doğrulamayla | 11,36 | **6,71** |
            | Celeb-DF yanlış alarm / yakalanan (çapraz doğrulama) | 20,83 / 79,39 | **13,19 / 87,27** |
            | GenVideo yanlış alarm / yakalanan (çapraz doğrulama) | 0,87 / 96,89 | **0,53 / 99,61** |
            | Bozulmalı val, ortalama dengeli hata (temiz val'in eşiğiyle) | 13,57 | **11,38** |
            | Bozulmalı val, Celeb-DF / GenVideo dengeli hata | 22,41 / 4,72 | 19,73 / 3,04 |

          - Seçilen eşikte Celeb-real'de yanlış alarm %11,2, YouTube-real'de %4,4; GenVideo gerçeklerinde %0–0,8; üreticilerde yakalanan %98,3–100
          - `tahmin_kontrol.py`: **uyumlu**; üç farkın üçü de 0,0 logit (eski sistemde ~0,002), yüz bulunma ve karar uyuşmazlığı 0, video başına 0,41 sn. Tahminim: ara katmanlarda her blok normalize edilip sonuç float16'ya yuvarlandığı için GPU'daki küçük hesap farkları kayboluyor
          - [x] Demo elle (28 Aralık; sonuçlar 7.4'te)
  - [ ] **5.8d Zamansal başlık (eldeki özniteliklerle) — ertelendi.** Videonun 16 kare özniteliğinden zaman bilgisi: ardışık karelerin farkları (birinci ve ikinci dereceden, Zheng vd., 2025) ya da 16 kare üstünde küçük bir dizi modeli (1B evrişim). Öznitelikler yeniden çıkarılmıyor. Süre ~3 saat. Beklenen: 0–3 puan, belirsiz. **Önce iki kontrol (biçim tuzağı):**
    - GenVideo sahtelerinin çoğu 7–8 kare/sn ve 2–3,6 sn. 16 kare bu videoların tamamından alınıyor; kaynak kare sayısı 16'dan azsa aynı kare iki kez seçiliyor (`kareleri_oku` "ekrandaki kare"yi alıyor). Gerçekler ~29 kare/sn olduğu için onlarda bu olmaz. Aynı iki ardışık kare (fark sıfır) yalnızca sahtelerde olursa model "fark sıfırsa sahte" diye öğrenir; bu gerçek dünyada işe yaramaz. Şeritlerdeki tekrar eden kare sayısı sınıfa ve üreticiye göre sayılır; tekrarlar varsa fark hesaplanırken çıkarılır
    - Karıştırma kontrolü: kareler rastgele sıraya sokulunca zamansal başlığın sonucu düşmüyorsa başlık zamanı kullanmıyor demektir
    - **Ertelendi (26 Aralık).** Kare tekrarı kontrolü (5.8e) tekrarın sınıfla güçlü ilişkili olduğunu gösterdi: SD'nin %97'sinde var, gerçeklerin %5'inde. Ayrıca kareler arasındaki süre de sınıfla ilişkili: pencere 2–4 sn ama video kısaysa videonun tamamı; GenVideo gerçeklerinde pencere 2,7–3,9 sn, üreticilerde videonun tamamı (çoğu ~2 sn; `04_video_kesif.ipynb`). Yani ardışık iki kare arası gerçeklerde ~0,2 sn, sahtelerde ~0,13 sn. Kareler arası farklara bakan bir başlık "değişim büyükse gerçek" kısayolunu öğrenebilir; tekrar eden kareleri çıkarmak bunu çözmez. Karıştırma kontrolü de yakalamaz, çünkü karıştırma bu farkı da bozar
    - Düzgün çözüm, zamansal başlık için şeritleri sabit zaman aralığıyla (ör. 8 kare/sn) yeniden çıkarmak; o zaman 5.8d'nin asıl avantajı (yeniden çıkarma yok) kalmıyor. Beklenen kazanç da küçük ve belirsiz. Zaman kalırsa bu yolla yapılır
  - [x] **5.8e Daha fazla üretici (alındı, 27 Aralık; kuralın sınırında, plandan sapma aşağıda).** GenVideo-100K'nın indirilmeyen üreticileri: VideoCrafter (15,4 GB), DynamiCrafter (16,6 GB), SD (16,1 GB); en sonda, gerekirse I2VGen-XL (3 parça, 64,8 GB). Her birinden 2.000 video, ötekilerle aynı kurallarla (`genvideo_ayikla.py`, aynı bölme oranları). Arşivler ayıklandıktan sonra silinebilir. Eğitim üreticisi 4'ten 7'ye çıkar
    - **Sıra değişti (25 Aralık):** 5.8b iptal edildi ve arşivler indi; 5.8e, 5.8c ve 5.8d'den önce yapılıyor
    - **Sıra yine değişti (26 Aralık):** 5.8g'nin teşhis adımı da 5.8c ve 5.8d'den önce. 5.8a'nın skor incelemesi asıl darboğazın gerçek videoların kaynağı olduğunu gösterdi; 5.8c bu sorunu büyütebilir (5.8c'deki dikkat notu), 5.8g doğrudan onu hedefliyor
    - 5.8g bitti (26 Aralık, Kinetics alınmadı). Sıradaki: yeni üreticilerle ölçüm (aşağıda), sonra 5.8c
    - Yeni üreticilerle ölçüm yapıldı ve alındı (27 Aralık). Sıradaki: 5.8c'nin seçim kuralı, sonra 5.8c
    - 5.8c bitti (28 Aralık, orta grup alındı). Sıradaki: 5.8f'nin kararı ve son sistemin yeniden kurulması
    - [x] Arşivler indi (VideoCrafter 15,44 GB, DynamicCrafter 16,62 GB, SD 16,12 GB; sayfadakilerle aynı). `video_veri.yaml`'a eklendi (klasör adı `DynamiCrafter`, modelin doğru adı; arşivin adı veri setinde `DynamicCrafter.tar.gz`). Her birinden 2.000 video çıkarıldı (~5 dk). SD arşivinde 10.000 değil 8.169 video var. SD videoları çok küçük (2.000 video 1,13 GB; ötekiler 3,1–3,4 GB); biçimi ayrıca kontrol edilecek
    - [x] **Bölme düzeltmesi** (`bolme.genvideo_yenileri_bol`, `video_bol.py`; testli): `genvideo_bol` eğitim sahtelerinin val'ini bütün üreticilerin ortak havuzundan seçiyor. Yeni üreticilerle baştan bölünseydi eski 21.863 GenVideo videosundan 2.020'sinin yeri değişecekti (gerçek liste ve sahte tabloyla denendi); 5.8a'nın sonuçları ve son sistemin eşiği karşılaştırılamaz olurdu. Artık bölme listesi varsa eski videoların bölümü korunuyor, yalnızca listede olmayanlar bölünüyor: üretici başına %15'i val (yeni üreticilerde 300'er). Listede olmayan gerçek video varsa ya da eski bir video tablodan kaybolduysa script duruyor; Celeb-DF'nin bölümleri önceki listeyle aynı çıkmazsa da duruyor. Aynı denemede eski 28.392 satırın hiçbiri yer değiştirmedi
    - [x] Tablolar (`video_hazirla.py`, 23,6 dk) ve biçim özeti (`video_ozellikleri.py`). Okunamayan yeni video: VideoCrafter 70, DynamiCrafter 36 (eski 137 aynı); tabloya 5.894 yeni video girdi. Dosya adları `<üretici>_<numara>.mp4` (DynamiCrafter'da arşivdeki gibi `DynamicCrafter_...`); çakışma yok. Biçim (gerçekler çoğu 640x360, 29 kare/sn, ~10 sn, 669 kbps):

      | Üretici | Çözünürlük | Kare/sn | Süre | Kare | Bit hızı (ortanca) |
      |---|---|---|---|---|---|
      | VideoCrafter | 1024x576 | 10 | 1,6 sn | 16 | 7.840 kbps |
      | DynamiCrafter | 1024x576 | 8 | 2,0 sn | 16 | 6.486 kbps |
      | SD | 512x512 | 4 | 6 sn (2–6) | 24 (8–24) | 903 kbps |

      - SD'nin küçük olmasının nedeni saniyede 4 kare. Kareler 2–4 sn'lik pencereden alındığı için SD şeritlerinde aynı kare çok tekrar edecek (5.8d'nin kare tekrarı kontrolü). En az 8 kare kuralını hepsi geçiyor
      - **Yeni risk:** 1024x576 artık dört sahte üreticide (SVD, VideoCrafter, DynamiCrafter ve test üreticisi SEINE), gerçeklerde hiç yok. 224'e küçültürken bu videolar 640x360'lıklardan çok daha fazla küçülüyor (0,39'a karşı 0,62). Model küçültmenin izini öğrenirse SEINE'deki test sonucu olduğundan iyi görünür. Faz 6'da çözünürlüğe göre sonuçlar ve biçim modeliyle ölçülecek (`KARARLAR.md` 17)
      - Bit hızlarının yüksek olması kareleri etkilemiyor: bütün kareler 224'e küçültülüp aynı JPEG kalitesiyle kaydediliyor
    - [x] Bölme (`video_bol.py`): eski 21.863 GenVideo videosunun bölümü korundu, Celeb-DF önceki listeyle aynı; eski üreticilerin sayıları değişmedi. 5.894 yeni videonun %15'i val: VideoCrafter 1.640 / 290, DynamiCrafter 1.669 / 295, SD 1.700 / 300 (train / val). GenVideo artık train 7.000 gerçek / 11.739 sahte, val 1.500 / 2.073
    - [x] Kare ve yüz şeritleri (`kare_cikar.py`, `yuz_cikar.py`). Kare: yalnızca 5.894 yeni video işlendi (3,7 dk), hepsi tamam. Yüz: yüzü bulunmamış eski videolar da yeniden tarandı (26,6 dk); eski oranlar aynen çıktı (gerçekler %29,1, SEINE %10,6). Yeni üreticilerde yüzlü pay: SD %42,2, VideoCrafter %18,1, DynamiCrafter %9,6 (gerçeklerde %29,1)
    - [x] **Hata ve düzeltme (`yuz_cikar.py`, testli):** Script şeridi olan videoları atlarken durum tablosuna yalnızca "tamam" yazıyordu; yüzlü kare sayısı, ortalama güven ve yüz oranı yeni tabloya taşınmıyordu. Bu çalıştırmada eski ~11.600 yüzlü videonun bu bilgileri `yuz_bilgileri.csv`'den silindi (defterin 12. hücresi bu yüzden hata verdi). Modelleri etkilemiyor: CLIP çıkarma ve demo yalnızca durum sütununu ve şeritleri kullanıyor. Düzeltme: önceki satırında bilgileri olan videolar yeniden işlenmiyor, satırları taşınıyor (yüzsüz videolar da; her çalıştırmadaki gereksiz tarama da kalktı). Şeridi olup bilgisi eksik olan videolar yeniden işleniyor; yeni şerit geçici klasöre yazılıp diskteki şeritle bayt bayt karşılaştırılıyor, üzerine yazılmıyor. Tek bir şerit bile farklıysa tablo yazılmadan script duruyor. Sahte videolarla denendi (bilgisi silinmiş tablo, bozulmuş şerit, hiçbir şeyin eksik olmadığı tekrar)
    - [x] `yuz_cikar.py` düzeltilmiş hâliyle yeniden çalıştırıldı (9,1 + 6,2 dk). Bilgisi eksik olan şeritler yeniden çıkarıldı ve diskteki şeritlerle bayt bayt karşılaştırıldı: Celeb-DF'nin 6.527 ve GenVideo'nun 5.067 şeridinin hepsi aynı çıktı. Celeb-DF'nin yüz oranları (0,381 / 0,378 / 0,379) eski değerlerle aynı. GenVideo'nun durumları: tamam 6.447, yuz_yok 20.938, kare_yok 372
    - [x] Filigran, siyah bant ve kare tekrarı kontrolü (`04_video_kesif.ipynb`, son bölüm; her gruptan 300 video):
      - Yeni üç üreticide logo ya da yazı yok; köşelerin ayrıntısı gerçeklerinkine yakın. Yeni maske gerekmiyor
      - Siyah bant: VideoCrafter %0, DynamiCrafter %8,3, SD %1,7 (gerçeklerde %10,7)
      - **Kare tekrarı (5.8d'nin ilk kontrolü):** SD'nin %97'sinde şeritte aynı kare art arda geliyor (ortalama 15 çiftin 5,9'u; SD saniyede 4 kare, 2 sn'lik pencerede 8 farklı kare). VideoCrafter ve DynamiCrafter'da hiç yok (videoları tam 16 kare). Eski gruplarda: SVD %10,3 (7 kare/sn), OpenSora %17,7 (kare hızından değil, hiç kıpırdamayan videolardan: 6 videoda 15 çiftin hepsi aynı), gerçekler %5,3, Celeb-DF %0,7–3. Tekrar sınıfla güçlü ilişkili; 5.8d'de tekrar eden kareler farklar hesaplanmadan önce çıkarılacak. Bugünkü sistem kareleri tek tek skorladığı için etkilenmiyor
    - [x] CLIP öznitelikleri: script dosyası olan parçayı atladığı için GenVideo'nun train ve val parçaları (temiz ve bozulmalı) baştan çıkarıldı (~75 dk). Eski parçalar silinmedi, `veri/islenmis/video/clip_yedek_5_8e/` altına taşındı; eski videoların yeni öznitelikleri yedekteki hâlleriyle karşılaştırıldı (`araclar/oznitelik_karsilastir.py`: kaybolan ve bilgisi değişen video 0, en büyük fark 0,01'den küçük, kosinüs benzerliği 0,9999'dan büyük olmalı; sahte parçalarla denendi)
      - Sonuç: uyumlu. Sekiz parçanın hepsinde kaybolan ve bilgisi değişen video 0, en düşük kosinüs benzerliği 1,0, en büyük fark kare parçalarında 0,0005, yüz parçalarında 0,002. Her parçada bir video bayt bayt aynı değil; fark GPU hesabındaki küçük kayan nokta farklarından. Yeni videolar: kare train 5.009 (1.640 + 1.669 + 1.700, bölmeyle aynı), val 885; yüz train 1.187, val 193
    - [x] **Yeni başlangıç sayısı:** öznitelik dosyalarının satır sırası değiştiği için (MLP'nin eğitimi örnek sırasına bağlı) 5.8a yeni dosyalarla, yeni üreticiler hariç tutularak yeniden çalıştırılır (`--haric VideoCrafter DynamiCrafter SD`). %7,54'e yakın çıkmalı; yeni üreticilerin kazancı bu sayıyla karşılaştırılır
      - **Sonuç (26 Aralık, ~77 dk): görülmemiş üretici ortalaması %7,98** (5.8a'da %7,54). Latte 17,71 (16,40), OpenSora 6,25 (5,87), SVD 1,34 (1,26), pika 6,61 (6,61); AUC 0,968; eşikte yakalanan %59,6; görülmüş %1,48; Celeb-DF %20,47; görülmemiş sahteler Celeb-DF gerçeklerine karşı %33,67 (32,2). Yeni üreticilerin kazancı %7,98 ile karşılaştırılır
      - pika katı her ölçümde 5.8a ile birebir aynı, öteki katlar biraz farklı. CLIP karşılaştırmasında her parçada bir video bayt bayt farklıydı; tahminim bu videoların pika videoları olduğu (pika dışarıdayken eğitim verisi eskisiyle tam aynı). Kontrol edilmedi. Doğruysa tek bir videodaki çok küçük bir öznitelik farkı bir katın sonucunu 1,3 puana kadar oynatabiliyor (Latte); ortalamadaki oynama 0,44 puan. 5.8'in "en az 1 puan" kuralı bu gürültünün üstünde
      - MSR-VTT'nin öznitelikleri hazır olunca `--dis-gercek msrvtt` ile yeniden çalıştırılır (5.8g); eğitim aynı olduğu için ilk dört ölçüm birebir aynı çıkmalı (sahte veride öyle çıktı)
    - [x] Yeni üreticilerle ölçüm: `--ureticiler Latte OpenSora SVD pika --dis-gercek msrvtt --ad yeni_ureticiler`. Seçim 5.8'in kurallarıyla; MSR-VTT ölçümleri de raporlanır (seçimi değiştirmez)
      - Süre ~79 dk (27 Aralık). Script'in yazdırdığı eğitim video sayıları (16.806 / 45.164) `--haric` ölçümündekiyle aynı; bu sayı hariç tutulan üreticiler çıkarılmadan önce yazdırılıyor. Yeni üreticilerin eğitime girdiği görülmüş sahte sayısından belli (879 → 1.764)
      - **Birincil ölçüt: görülmemiş üretici ortalaması %7,98 → %7,24** (0,74 puan; kural en az 1 puan istiyordu). Latte 17,71 → 18,72, OpenSora 6,25 → 4,98, SVD 1,34 → 0,52, pika 6,61 → 4,74. AUC 0,968 → 0,970. Kurala göre alınmamalıydı
      - Korumalar: hiçbiri aşılmadı, hepsi iyileşti. Celeb-DF %20,47 → %18,84; görülmüş %1,48 → %1,07 (görülmüş sahteler artık yeni üreticileri de içeriyor, tam karşılaştırılabilir değil); görülmemiş sahteler Celeb-DF gerçeklerine karşı %33,67 → **%25,57**
      - Seçimi değiştirmeyen ölçümler: görülmemiş sahteler MSR-VTT gerçeklerine karşı %23,82 → **%19,07** (AUC 0,817 → 0,864); eşikte yakalanan görülmemiş sahte %59,6 → %66,7; eşikte yanlış alarm Celeb-DF gerçeklerinde %27,1 → %13,9, MSR-VTT'de %11,5 → %8,2, GenVideo'da %0,77 → %0,58. Görülmüş sahteler MSR-VTT'ye karşı %5,55 → %3,77
      - Celeb-DF ve MSR-VTT gerçeklerine karşı ölçümler dört katın dördünde de iyileşti (Celeb-DF gerçekleri: Latte 63,0 → 59,7, OpenSora 35,4 → 22,5, SVD 7,2 → 2,1, pika 29,1 → 18,1; MSR-VTT: 44,4 → 40,2, 23,9 → 18,0, 6,4 → 3,1, 20,6 → 15,0). Farklar katlar arası oynamanın (0,44 puan) çok üstünde
      - **Karar (27 Aralık): yeni üreticiler alındı. Plandan sapma:** birincil ölçüt 1 puanlık kuralın altında kaldı; karar sonuçlar görüldükten sonra, ikincil ölçütlere bakılarak verildi. Gerekçe: 5.8a ve 5.8g birincil ölçütün GenVideo gerçeklerinin kaynağını tanımayı da ödüllendirdiğini gösterdi; kaynaktan bağımsız iki ölçüm (Celeb-DF ve MSR-VTT gerçekleri) her katta 3–13 puan iyileşti. Val'de bir seçim daha yapılmış oldu; raporda böyle yazılır. Test kümelerine dokunulmadı
      - **Bundan sonraki adımların (5.8c, 5.8f) karşılaştırma noktası bu ölçüm.** Seçim kuralı 5.8c ölçülmeden önce gözden geçirilip yazılır (birincil ölçütün kaynaktan bağımsız ölçümleri de kapsaması düşünülüyor)
    - Üretici aileleri: VideoCrafter ve DynamiCrafter aynı ekipten (Tencent; DynamiCrafter VideoCrafter üstüne kurulu), test üreticileriyle (SEINE: Shanghai AI Lab, LaVie üstüne; ZeroScope: ModelScope'un ince ayarı) doğrudan akrabalığı bilinmiyor. SD'nin hangi yöntem olduğu GenVideo'nun makalesinde ayrıca kontrol edilecek. **Kontrol edildi (27 Aralık):** makalenin veri tablosu SD satırını PIA'ya bağlıyor (Zhang vd., 2023b: Stable Diffusion'a takılan bir hareket modülüyle görüntüden video; Shanghai AI Lab ve OpenMMLab). Metin ise SD'yi yalnızca görüntü üreten bir model olarak anıyor ("I2V üreticileri T2I üreticilerinin görüntülerini kullanıyor"). Atıf tutarsız; SD'nin tam olarak hangi araç olduğu kesin değil. PIA ne SEINE'nin (LaVie üstüne) ne de ZeroScope'un (ModelScope'un ince ayarı) ince ayarı ya da sürümü; yukarıdaki tanıma göre akrabalık yok. SEINE ile aynı kurumdan olması raporda sınırlılık olarak yazılır Bugünkü video modellerinin çoğu Stable Diffusion'ın ağırlıklarıyla başladığı için bu ortaklık tek başına akrabalık sayılmıyor; doğrudan ince ayar ya da aynı modelin sürümü akrabalık sayılıyor
    - Karşılaştırma adil olsun diye eski dört kat aynen kullanılır: yeni üreticiler her katta eğitimde, dışarıdaki üretici yine SVD, OpenSora, Latte ya da pika. Sistemin yeni hâli bu dört katta eskisiyle karşılaştırılır
    - Dikkat: test üreticileriyle aynı temel modelden türeyen bir üretici eğitime girerse test "görülmemiş" olmaktan çıkar. ZeroScope, ModelScope'un metinden video modelinin ince ayarlı sürümü; I2VGen-XL de aynı ekipten (Alibaba). Bu yüzden I2VGen-XL en sona bırakıldı; eklenirse raporda yazılır. Öteki üreticilerin de aileleri eklemeden önce kontrol edilir
    - En pahalısı (indirme ~48 GB, sonra kare çıkarma, CLIP, eğitim; 4–6 saat iş) ama gerçek dünya için en etkili olanı. İndirme uzun sürdüğü için 5.8a–5.8d yapılırken paralel başlatılır. Beklenen: ~%9 → %4–6
  - [ ] **5.8f ViT-L/14** ("zaman kalırsa" listesinin 3. maddesi buraya alındı). 5.8c'nin ara katmanlarıyla birlikte denenebilir. 4 GB kartta yarım hassasiyetle, ~2–3 kat yavaş. Süre 3–5 saat
  - [x] **5.8g Farklı kaynaklardan gerçek videolar (25 Aralık'ta fikir, 26 Aralık'ta plan ve sonuç: teşhis doğrulandı, Kinetics alınmadı).** Gerçek sınıfı şu an iki kaynaktan geliyor (GenVideo'nun gerçekleri ve Celeb-DF); model GenVideo gerçeklerini kaynağından tanıyor (5.8a). Başka kaynaklardan gerçek videolar eğitime eklenirse "gerçek" kavramı genişler. Gerçek dünya kümesindeki videolar **eklenmez** (test kümesi)
    - Kaynaklar: GenVideo'nun gerçekleri Youku-mPLUG, Kinetics-400 ve MSR-VTT'den geliyor; MSR-VTT orada test gerçeği (Chen vd., 2024). Bizdeki gerçekler (`Real_part_aa`, ~10 sn, Çince altyazılı videolar) büyük ihtimalle Youku-mPLUG'dan. MSR-VTT: YouTube'dan 10.000 klip (10–32 sn, 20 kategori: haber, spor, müzik, oyun, animasyon vb.), Hugging Face'te `friedrichor/MSR-VTT`, tek arşiv (`MSRVTT_Videos.zip`, 2,19 GB). GenVideo-100K'nın kendi MSR-VTT kopyası 3 kare/sn'ye düşürülmüş, kullanılmıyor. Kinetics-400: YouTube'dan insan hareketi klipleri (~10 sn), CVDF'nin arşivlerinde (val 20 parça, train 240'tan fazla parça)
    - **Adım 1, teşhis (eğitim yok):** MSR-VTT ayrı bir veri seti olarak işlenir (tablo, kare, yüz, CLIP; bütün videoları val bölümünde). Eğitime ve birleştiriciye girmez. `video_uretici_disarida.py --dis-gercek msrvtt` 5.8a'nın katlarıyla iki ölçüm ekler: görülmemiş sahteler MSR-VTT gerçeklerine karşı ve görülmüş sahteler MSR-VTT gerçeklerine karşı (EER, AUC); ayrıca MSR-VTT gerçeklerinde son sistemin eşiğindeki yanlış alarm. Bu, "hiç görmediği bir kaynaktan gelen gerçek video" sorusunun, gerçek dünya kümesine dokunmadan ölçülebilen ilk cevabı
    - **Karar kuralı (ölçümden önce):** Adım 2'ye geçilir, eğer (a) görülmemiş sahtelerin MSR-VTT gerçeklerine karşı ortalama EER'ı GenVideo gerçeklerine karşı olandan en az 5 puan kötüyse, ya da (b) MSR-VTT gerçeklerinde son sistemin eşiğinde yanlış alarm %10'dan fazlaysa. İkisi de değilse 5.8g burada biter; sorun Celeb-DF'ye özgü sayılır
    - **Adım 2, eğitime yeni bir gerçek kaynak (adım 2'ye geçilirse):** Kinetics-400'den gerçek videolar her iki dalın eğitim verisine (train ve bozulmalı kopyası) eklenir. Kaç video ve hangi parçalar, adım 1'den sonra ama ölçümden önce yazılır. MSR-VTT eğitime hiç girmez
    - **Seçim kuralı (adım 2, ölçümden önce):** Birincil ölçüt görülmemiş sahtelerin MSR-VTT gerçeklerine karşı ortalama EER'ı. Değişiklik bunu en az 2 puan iyileştirirse alınır. Korumalar 5.8'deki gibi (Celeb-DF val dengeli hatası 2 puan, görülmüş GenVideo dengeli hatası 1 puan, görülmemiş sahtelerin Celeb-DF gerçeklerine karşı EER'ı 2 puan); ek olarak 5.8a'nın birincil ölçütü (görülmemiş, GenVideo gerçeklerine karşı) 2 puandan fazla kötüleşmemeli. MSR-VTT'deki eşikli yanlış alarm ikincil olarak raporlanır
    - **Sınırlılıklar:** MSR-VTT ve Kinetics ikisi de YouTube'dan; MSR-VTT'deki kazancın bir kısmı "YouTube görüntüsünü" tanımaktan gelebilir. MSR-VTT seçimde kullanıldığı için val sayılır, raporda böyle yazılır. MSR-VTT'nin bir kısmı oyun ve animasyon (kamera görüntüsü değil); yanlış alarmın bir kısmı buradan gelebilir, gerekirse kategoriye göre bakılır (seçimi değiştirmez). Asıl ölçüm yine gerçek dünya kümesi
    - [x] Kod (26 Aralık, testli, sahte veriyle denendi): `tablo.msrvtt_tablosu` (alt klasörleri tarıyor, macOS'un `._` dosyalarını almıyor), `video_hazirla.py --veri-seti msrvtt`, ayrı işlenen veri setleri tek listede (`serit_tablosu.AYRI_VERI_SETLERI`: gerçek dünya ve MSR-VTT; `kare_cikar.py`, `yuz_cikar.py`, `clip_oznitelik_cikar.py` `--veri-seti msrvtt` kabul ediyor), `veri_kontrol.py`'ye MSR-VTT (10.000), `video_uretici_disarida.py --dis-gercek`. Sahte veride `--dis-gercek` ile ve olmadan ilk dört ölçüm ve bütün skorlar birebir aynı çıktı
    - [x] MSR-VTT indirilir, açılır ve işlenir; `--haric` ölçümü `--dis-gercek msrvtt` ile yeniden çalıştırılır; karar kuralı uygulanır
      - İşleme (26 Aralık): 10.000 videonun hepsi okunabildi; kare şeridi 10.000, yüz 1.205 (%12; 8.795 videoda yüz yok). CLIP: kare 681 sn, yüz 89 sn. `veri_kontrol.py` bütün sayılar tamam
      - **Sonuç (26 Aralık, ~76 dk; `raporlar/metrikler/video_uretici_disarida_haric_msrvtt.csv`):** İlk dört ölçüm sabahki `--haric` ölçümüyle birebir aynı. **Görülmemiş sahteler MSR-VTT gerçeklerine karşı ortalama %23,82 EER** (AUC 0,817); GenVideo gerçeklerine karşı %7,98. Fark 15,8 puan, kural (a) tetiklendi. **MSR-VTT'de eşikte yanlış alarm %11,53** (katlarda 7,9–16,7; eşik 0'da %17,2), kural (b) de tetiklendi. **Adım 2'ye geçiliyor**
      - Katlar: Latte 44,36 (AUC 0,565, neredeyse rastgele), OpenSora 23,94, pika 20,63, SVD 6,35. Görülmüş sahteler bile MSR-VTT'ye karşı %5,55 (GenVideo gerçeklerine karşı %1,48)
      - Yorum: MSR-VTT, Celeb-DF gerçekleri (%33,67) ile GenVideo gerçekleri (%7,98) arasında kalıyor. Eşikteki yanlış alarm da öyle: GenVideo %0,8, MSR-VTT %11,5, Celeb-DF %27,1. Model "gerçek" sınıfını büyük ölçüde GenVideo gerçeklerinin kaynağı olarak öğrenmiş; bu, Celeb-DF'ye özgü bir sorun değil
      - Not: Eşikli yanlış alarm katların modelleriyle ve son sistemin eşiğiyle (logit 0,6849) ölçülüyor. Katların modelleri son sistemden biraz farklı eğitildiği için bu sayı yaklaşık. Kural (a) ise eşikten bağımsız ve tek başına yetiyor
    - **Adım 2'nin verisi ve kuralları (26 Aralık, adım 1'den sonra, ölçümden önce):**
      - Parçalar: Kinetics-400 train arşivlerinden `part_0`–`part_6` (CVDF, `s3.amazonaws.com/kinetics/400/train/`; 26 Aralık'ta IDM ile indirildi, ~10,1 GB). Bu yedi parçadaki **okunabilen bütün klipler** kullanılır; içerikten, sınıftan ya da sonuçtan bakarak seçim yapılmaz. Sayı açıldıktan sonra buraya ve `veri_kontrol.py`'ye yazılır (beklenen ~7.000). **Açıldı (26 Aralık): 7.000 klip**, `veri/ham/kinetics/` altında
      - Bölme: YouTube videolarının %15'i val (`kinetics_val_orani`), kalanı train ve bozulmalı kopyası. Val birleştiriciye girer
      - Ölçüm: aynı dört kat, `--haric VideoCrafter DynamiCrafter SD --dis-gercek msrvtt --ek-gercek kinetics`. Karşılaştırma bugünkü `_haric_msrvtt` ölçümüyle
      - Alınır, eğer görülmemiş sahtelerin MSR-VTT'ye karşı ortalama EER'ı **%21,82 ya da daha iyi** olursa (23,82 − 2) ve korumaların hiçbiri aşılmazsa: Celeb-DF %22,47'den, görülmüş %2,48'den, görülmemiş sahteler Celeb-DF gerçeklerine karşı %35,67'den, görülmemiş (GenVideo gerçeklerine karşı) %9,98'den kötü olmamalı
      - MSR-VTT'deki eşikli yanlış alarm ikincil olarak raporlanır; Kinetics alınırsa eşik son sistem yeniden kurulurken 5.5c–5.5e'nin kurallarıyla yeniden seçilir
    - [x] Kinetics açılır ve işlenir (tablo, kare, yüz, CLIP temiz ve bozulmalı)
      - Tablo (4,2 dk): 7.000 klipten 6.957'si okunabildi; 43'ü okunamıyor (`okunamayan_videolar_kinetics.csv`, tabloya girmedi). Kimlik sayısı video sayısına eşit (her YouTube videosundan tek klip). Bölme: train 5.913, val 1.044 (`veri/bolumler/kinetics_bolumleri.csv`)
      - Kare (10 dk): 6.937 şerit; 20 video kısa kenarı 128 pikselden küçük olduğu için atlandı
      - Yüz (11,6 dk): yalnızca 887 videoda yüz var (%12,8; MSR-VTT'de %12). Daha yüksek bekliyordum; insanlar çoğunlukla uzaktan ve hareket hâlinde. Kinetics daha çok kare dalını besliyor
      - CLIP: kare train 5.895 / val 1.042, yüz train 760 / val 127; temiz ve bozulmalı kopyalar (her biri ~9 dk)
    - [x] Adım 2'nin ölçümü (`video_uretici_disarida_haric_ek_kinetics_msrvtt.csv`); seçim kuralı uygulanır
      - Eğitim videoları: yüz 18.326, kare 56.954 (Kinetics'siz 16.806 ve 45.164). Süre ~117 dk
      - **Sonuç (26 Aralık): Kinetics alınmadı.** Birincil ölçüt %23,82'den yalnızca %23,18'e indi (0,64 puan; gereken %21,82). Bu fark katlar arası oynama düzeyinde (0,44 puan). Korumalardan ikisi de aşıldı: görülmemiş, GenVideo gerçeklerine karşı %7,98 → **%10,87** (sınır 9,98); görülmemiş, Celeb-DF gerçeklerine karşı %33,67 → **%41,57** (sınır 35,67). Celeb-DF (%20,47 → %20,80) ve görülmüş (%1,48 → %1,71) sınırların içinde
      - Katlar, MSR-VTT'ye karşı: Latte 44,36 → 47,74, OpenSora 23,94 → 23,36, SVD 6,35 → 4,66, pika 20,63 → 16,97. GenVideo gerçeklerine karşı en büyük kötüleşme Latte'de: 17,71 → 26,32 (AUC 0,906 → 0,798)
      - Gerçek videolarda eşikteki yanlış alarm: MSR-VTT %11,53 → %5,53 (yarıya indi), Celeb-DF %27,08 → %38,89 (arttı), GenVideo %0,77 → %0,93. Görülmüş sahteler MSR-VTT'ye karşı %5,55 → %4,65. Eşikte yakalanan görülmemiş sahte %59,6 → %55,2
      - Yorum: Kinetics MSR-VTT gerçeklerini daha "gerçek" gösterdi, ama görülmemiş sahteler de gerçek tarafına kaydı; ayrım iyileşmedi. Model bu kez Kinetics'in görüntüsünü de "gerçek" diye öğrenmiş olabilir. Latte'deki düşüş bununla uyumlu: Latte bulanık ve yüksek frekansı düşük (`KARARLAR.md` 24); tahminim Kinetics'in eski, düşük kaliteli YouTube kliplerine benzediği. Kontrol edilmedi
      - Celeb-DF gerçeklerinde yanlış alarmın artması için tahminim: birleştirici val'deki 1.044 Kinetics gerçeğiyle de eğitiliyor ve bunların %88'inde yüz yok; birleştiricinin "yüz var" girdisi sahte yönüne kaymış olabilir (Celeb-DF videolarının hepsinde yüz var). Celeb-DF'nin EER'ı neredeyse aynı; değişen, skorların eşiğe göre konumu. Kontrol edilmedi
      - **5.8g burada biter; son sistem Kinetics'siz kalır.** Raporda sınırlılık olarak yazılır: model gerçek videoların kaynağını tanıyor; tek bir yeni gerçek kaynak eklemek bunu düzeltmedi. Başka bir kaynağı denemek bu sonuçtan sonra tasarlanmış olur; şimdilik yapılmıyor. MSR-VTT ve Kinetics seçimde kullanıldığı için val sayılır
      - Kinetics'in arşivleri, videoları, şeritleri ve öznitelikleri 27 Aralık'ta disk yeri için silindi (~20 GB). Tablolar (`veri/ara/video/kinetics_tablo.csv` ve durum tabloları), bölme listesi (`veri/bolumler/kinetics_bolumleri.csv`, git'te) ve sonuçlar duruyor. Gerekirse aynı yedi parça CVDF'den yeniden indirilip aynı adımlarla işlenebilir. `--ek-gercek kinetics` silindikten sonra çalışmaz
    - [x] Adım 2'nin kodu da önceden hazırlandı (26 Aralık, testli, sahte veriyle denendi): `tablo.kinetics_tablosu` (kimlik YouTube kimliği: dosya adındaki başlangıç ve bitiş saniyesi atılıyor), `bolme.kinetics_bol` (YouTube videolarının %15'i val, `video_veri.yaml` → `kinetics_val_orani`; aynı videonun klipleri aynı tarafta, tablonun sırasından bağımsız), `video_hazirla.py --veri-seti kinetics` (bölme listesi `veri/bolumler/kinetics_bolumleri.csv`), `AYRI_VERI_SETLERI`'ne Kinetics, `video_uretici_disarida.py --ek-gercek kinetics` (Kinetics'in train ve bozulmalı kopyası iki dalın başlıklarına, val'i birleştiriciye; ölçümlerin tanımları aynı). Celeb-DF ölçümleri artık veri setinin adıyla seçiliyor (önce "GenVideo olmayan" diye seçiliyordu; Kinetics'in val gerçekleri Celeb-DF'nin gerçeklerine karışırdı). Sahte veride `--ek-gercek` olmadan bütün çıktılar öncekiyle birebir aynı çıktı
  - [x] Seçilen değişikliklerle son sistem yeniden kurulur (28 Aralık; 5.8c'nin altında): başlıklar, birleştirici, eşik (5.5c–5.5e'nin kurallarıyla), `tahmin_kontrol.py` ve demo
- **Yapılmayacaklar ve nedenleri:**
  - Kareleri küçültmeden, kendi çözünürlüğünde kırpmak: ince izleri korur, ama GenVideo'da gerçek ve sahte videoların çözünürlükleri hiç örtüşmüyor (`KARARLAR.md` 17, 24). Model çözünürlüğe özgü izleri öğrenir; val'de çok iyi, gerçek dünyada kötü görünür
  - FFT özniteliklerini sisteme eklemek: GenVideo'daki %25'lik başarısının önemli bir kısmı çözünürlük farkından geliyor (`KARARLAR.md` 24); görülmemiş üreticiye katkısı beklenmiyor
  - Aynı kaynaktan daha fazla gerçek video (`Real_part_ab`, `Real_part_ac`): aynı kaynaktan geldikleri için modelin "GenVideo gerçeği" ezberini azaltmaz. **Düzeltme (25 Aralık):** Bu maddede önce "daha fazla gerçek video görülmemiş sahteleri yakalamayı etkilemez" yazmıştım; 5.8a'nın skorları bunun yanlış olduğunu gösterdi. **Farklı kaynaklardan** gerçek videolar büyük ihtimalle çok işe yarar (5.8g)
  - Kendi gerçek dünya kümemizi eğitimde kullanmak: test kümesi; eğitimde kullanılmıyor (`GERCEK_DUNYA_KUMESI.md`)
- **Hepsi birlikte (iyimser tahmin):** görülmemiş üretici ortalaması ~%9 → %3–5; eşikte yakalanan pay belirgin biçimde yükselir. Bu sayı yine de yalnızca 2023–2024 üreticileri arasında; bugünkü üreticilerde ne olduğunu yalnızca gerçek dünya kümesi söyleyebilir (Faz 6; Deepfake-Eval çıkarıldı)
- **Zaman:** 5.8a–5.8d yaklaşık 1,5 gün; 5.8e indirmeyle 1–2 gün (indirme paralel). Gerçek dünya kümesinin toplanması bununla paralel sürer

**Faz 5 bitti sayılır:** FFT baseline ve CLIP iki dallı sistemin val sonuçları tabloda; en iyi birleştirme yöntemi seçilmiş; model kaydedilmiş.

### Faz 6 — Analiz

**6.1 Video test değerlendirmesi** — `araclar/video_test_degerlendir.py`, `degerlendirme/video_sistemi.py` (testli; 2 Ocak'ta test kümelerinde bir kez çalıştırıldı)
- [x] Dal skorlarının hesabı ortak modüle taşındı (`video_sistemi.py`): val'de karşılaştırma (`video_birlestir.py`) ve testteki ölçüm aynı fonksiyonları kullanıyor. Yeni sürüm sahte veride eski dal skoru tablosunu birebir aynı üretti
- **Testte hiçbir şey seçilmez.** Sistem (iki başlık, kare yöntemi, dal yöntemi, birleştirici) ve eşik val'de seçildi, `video_esik.yaml`'dan okunur. `video_clip.yaml`'daki sistem yaml'dakinden farklıysa script durur
- Ölçülenler (önceden belirlendi):
  - Veri seti başına (Celeb-DF test, GenVideo testi: SEINE, ZeroScope ve ayrılan gerçekler; gerçek dünya): EER ve AUC; val'de seçilen eşikte yanlış alarm, yakalanan ve dengeli hata
  - Ablasyon: yalnız kare dalı (bütün videolar), yalnız yüz dalı (yüzü olan videolar). Dalların val'de seçilmiş eşiği yok; yalnızca EER ve AUC
  - Alt gruplar: Celeb-DF alt kümeleri, GenVideo üreticileri; gerçek dünyada sahte türü, üretici, içerik, platform, filigran; her veri setinde yüz var/yok. Gerçek ve sahte sayısı, eşikte "sahte" denilen pay, EER ve AUC (tek sınıflı grup aynı veri setinin öteki sınıfıyla karşılaştırılır)
  - Eşikte en emin yanlışlar: en yüksek skorlu yanlış alarmlar ve en düşük skorlu kaçırılan sahteler, veri seti başına 10'ar (tek tek incelenecek)
- Tek kullanım: her veri setinin skorları ilk ölçümde `video_test_skorlari_<veri seti>.csv`'ye yazılır. Script yeniden çalışırsa model çalışmaz, raporlar bu skorlardan üretilir; skorlar başka bir sistemden ya da eşikten geldiyse durur. Yeniden hesaplamak için `--yeniden` gerekir ve raporda belirtilir
- Gerçek dünya kümesi kapanış kaydı olmadan ya da tablo kapanıştan sonra değiştiyse ölçülmez (kayıtlı skorlar okunurken de denetlenir)
- `--deneme`: aynı hesap val'de; çıktılar `_deneme` ekli. Öğrenilen birleştirici val'in tamamıyla eğitildiği için denemedeki son sistem sonuçları iyimser; yalnızca script'in çalıştığını göstermek için. Sahte veriyle uçtan uca denendi (şerit çıkarma, kapanış, öznitelikler, ölçüm, tekrar çalıştırma, kapanıştan sonra tabloyu değiştirme)
- [x] **Son ölçüm (2 Ocak, gece; bir kez).** Sistem ve eşik (logit 0,1848, olasılık 0,546) val'de seçildiği gibi, değiştirilmeden. Çıktılar `raporlar/metrikler/`: `video_test_ozet.csv`, `video_test_gruplar.csv`, `video_test_en_emin_yanlislar.csv`, `video_test_skorlari_<veri seti>.csv`

  | Veri seti | Gerçek / sahte | EER % | AUC | Yanlış alarm % | Yakalanan % | Dengeli hata % |
  |---|---|---|---|---|---|---|
  | Celeb-DF test | 178 / 340 | 17,38 | 0,909 | 21,9 | 89,4 | 16,2 |
  | GenVideo test (SEINE, ZeroScope) | 1.500 / 3.573 | 2,40 | 0,996 | 0,5 | 90,1 | 5,2 |
  | Gerçek dünya kümesi | 20 / 20 | 40,00 | 0,578 | 15,0 | 25,0 | 45,0 |

  - Ablasyon (EER %, yalnız kare / yalnız yüz): Celeb-DF 31,18 / 15,56; GenVideo 2,53 / 2,81 (yüzlü 996 video); gerçek dünya 37,50 / 27,92 (yüzlü 18 video; AUC 0,58 / 0,74)
  - GenVideo'nun 372 ZeroScope videosu (16x576, `KARARLAR.md` 23) şeridi olmadığı için ölçülmedi; beklenen
  - **Celeb-DF:** val'den (EER 11,66) kötü. Yanlış alarmların çoğu Celeb-real'de (%33,3; YouTube-real %4,3). Yüz dalı tek başına birleşik sistemden iyi (15,56'ya 17,38). Test kümesinin kişilerinin çoğu train'de de var (`KARARLAR.md` 18). Biçim modeli burada %40,5 (6.1b): çekince yok
  - **GenVideo:** SEINE 1,89, ZeroScope 3,11; eşikte yakalanan %95,6 ve %83,6. Biçim modeli testte de %0 (6.1b); yorum kuralına göre bu sonuç çekinceli
  - **Gerçek dünya:** şansa yakın. AUC için bootstrap %95 aralığı 0,39–0,76 (5.000 tekrar, sınıfların içinden yeniden örnekleme); şanstan farkı belirgin değil. Bölüm 7'deki beklenti (AUC 0,65–0,80) tutmadı
    - Üreticilerin resmi sayfalarından gelen 5 sahtenin 5'i yakalandı (son skor ortalaması +10,8). Sosyal medyadan (YouTube) gelen 15 sahtenin hiçbiri yakalanmadı (ortalama −8,6); bunlar bütün gerçeklere karşı AUC 0,46
    - Sora: 5 videonun hiçbiri yakalanmadı, AUC 0,27 (en düşük skorlu dört videodan üçü Sora). Yüz manipülasyonu: 5'in hiçbiri
    - Yanlış alarmlar: Commons'tan bir kedi (gd_015, VP9), TikTok'tan bir kedi (gd_010) ve bir insan videosu (gd_008)
    - Tahminim (kontrol edilmedi): model platform sıkıştırmasını (YouTube 360p) "gerçek" sınıfıyla ilişkilendiriyor. Eğitimdeki gerçek videolar video platformlarından, sahteler üreticilerin ham çıktılarından geliyor; bozulmalı eğitim bunu kapatmamış. 5.8a ve 5.8g'deki "model gerçek videoları kaynağından tanıyor" bulgusunun gerçek dünyadaki karşılığı. Kümede resmi sayfa ile sahte sınıfı, YouTube ile sosyal medya sahteleri örtüştüğü için platformun etkisi sahtelikten ayrılamıyor

**6.1b Biçim modeli** — `araclar/bicim_modeli.py`, `veri_isleme/video/bicim.py` (testli, sahte veriyle denendi)
- Amaç (`KARARLAR.md` 17, 22, 24'te verilen söz): yalnızca biçim bilgileriyle gerçek ve sahte ne kadar ayrılıyor, yani CLIP sisteminin kullanabileceği kısayol ne kadar büyük? En önemli soru 1024x576 (dört sahte üreticide var, gerçeklerde yok; test üreticisi SEINE de bu çözünürlükte; 5.8e)
- Öznitelikler: genişlik, yükseklik, kare hızı, süre, bit hızı (video tabloları); kare şeridinden üst ve alt siyah bant ve tekrar eden kare sayısı. Şerit ölçümleri `04_video_kesif.ipynb`'den `veri_isleme/video/bicim.py`'ye taşındı (defter artık oradan alıyor; hesap aynı). Kodek alınmadı (veri setlerinin içinde hemen hep aynı). Ölçümler bir kez hesaplanıp `veri/ara/video/bicim_olcumleri.csv`'ye yazılıyor
- Model: XGBoost (`video_klasik.yaml`'daki parametreler), her veri seti için ayrı, train'le eğitiliyor. Val'de toplam, alt kümeye ve çözünürlüğe göre EER ve AUC. Üretici dışarıda: son sistemin dört katı (yeni üreticiler eğitimde); görülmemiş sahteler üç gerçek kaynağa (GenVideo val, Celeb-DF val, MSR-VTT) karşı, son sistemin aynı ölçümleriyle (5.8e: 7,24 / 25,57 / 19,07) karşılaştırılıyor. `--test-kumeleri` ile Faz 6'da test kümelerinde de; test videolarının şerit ölçümleri yalnızca bu seçenekle hesaplanıyor
- Sahte veride denendi: test ve dışlanan videolar okunmuyor; ölçümler doğru (12 satırlık bantlar, çift kareli şeritte 8 tekrar); ikinci çalıştırmada önbellekten okunuyor ve sonuç bayt bayt aynı; biçim sınıftan bağımsızken bütün ölçümler şans düzeyinde (EER %46–54)
- Yorum kuralı (ölçümden önce): biçim modeli bir grupta EER %10'un altına iniyorsa o grupta biçim sınıfı neredeyse ele veriyor demektir; CLIP sisteminin o gruptaki sonucu raporda bu çekinceyle verilir. Biçim modeli hiçbir seçimde kullanılmaz
- [x] Val ölçümü (27 Aralık; şerit ölçümleri 36.464 video, ~17 dk; `bicim_modeli_val.csv`, `bicim_modeli_disarida.csv`)
  - **GenVideo: yalnızca biçimle val EER %0** (AUC 1,0); bütün üreticilerde ve bütün çözünürlüklerde. Beklenen bir sonuç: GenVideo'da gerçek ve sahte videoların çözünürlükleri hiç örtüşmüyor (5.1), kare hızları da çok farklı (sahteler 4–10, gerçekler ~29 kare/sn)
  - Üretici dışarıda: Latte, OpenSora ve SVD'de görülmemiş üretici de kusursuz ayrılıyor (GenVideo ve MSR-VTT gerçeklerine karşı %0, Celeb-DF gerçeklerine karşı %4,86). **pika'da çöküyor:** GenVideo gerçeklerine karşı %49,77, MSR-VTT'ye karşı %99,77 (tam ters). Ortalamalar: GenVideo 12,44, Celeb-DF 16,09, MSR-VTT 24,94. Tahminim (kontrol edilmedi): ayırıcı büyük ölçüde kare hızı; pika saniyede 24 kare (gerçeklere yakın), öteki üreticiler 4–10. Biçim kısayolu, eğitimdekilere biçimce benzeyen bir üreticide işe yarıyor, benzemeyende çöküyor
  - **Celeb-DF: EER %36,89** (AUC 0,71). Celeb-real sahtelere karşı %47,62 (biçim farkı yok), **YouTube-real %6,90** (biçimle neredeyse ayrılıyor; 5.4'teki "YouTube-real en kolay grup" şüphesini destekliyor)
  - **Yorum kuralının sonucu:** GenVideo'nun bütün grupları ve Celeb-DF'nin YouTube-real grubu çekinceli (EER < %10). CLIP sisteminin GenVideo'daki sonuçları, sistemin biçimi kullanmadığını göstermiyor; kaynaktan bağımsız ölçümler (MSR-VTT ve Celeb-DF gerçekleri, gerçek dünya kümesi) bu yüzden daha önemli
  - **Faz 6 için uyarı:** test üreticileri (SEINE ve ZeroScope) eğitimdeki üreticilerle aynı biçimde (1024x576, 8 kare/sn). Biçimi kullanabilen bir model GenVideo testinde olduğundan iyi görünür; GenVideo test sonucu bu çekinceyle raporlanır, asıl ölçüt gerçek dünya kümesi
  - CLIP kareleri tek tek görüyor; kare hızını ve süreyi doğrudan görmüyor, çözünürlüğü ise küçültmenin izinden ve bantlardan görebilir. Yani biçim modelinin bu sonucu CLIP'in aynı ipuçlarını kullandığını kanıtlamaz; kullanabileceği kısayolun üst sınırını gösterir
- [x] Test ölçümü (2 Ocak; `bicim_modeli_test.csv`; script'in son satırı test dosyasını yazmıyor ama dosya kaydediliyor)
  - **GenVideo test: EER %0** (SEINE, ZeroScope ve bütün çözünürlükler). Yorum kuralına göre CLIP sisteminin GenVideo test sonucu (EER %2,4) çekinceli: sistemin üretimi mi biçimi mi tanıdığı ayrılamıyor
  - **Celeb-DF test: EER %40,52** (val'de 36,89). Celeb-real %46,80; YouTube-real %27,25 (val'de 6,90). Hiçbir grup %10'un altında değil; Celeb-DF test sonucu çekincesiz
  - Gerçek dünya kümesinde biçim modeli çalıştırılmadı (script yalnızca Celeb-DF ve GenVideo'yu kapsıyor); kümenin biçim dengesi kontrol script'inin tablolarında

**6.2 Analizler**
- Test kümeleri burada, bir kez kullanılır: Celeb-DF test, GenVideo'nun görülmemiş üreticileri (SEINE, ZeroScope), kendi gerçek dünya kümemiz; ses için ASVspoof eval ve In-the-Wild
- Saldırı / üretici bazında EER; aynı dağılımdan gerçek dünyaya geçişte ne kadar düşüş olduğu
- En emin yanlış tahminlerin tek tek incelenmesi: model neye bakıp yanıldı?
- Isı haritası: karenin hangi bölgesinin kararı etkilediği (kareyi parça parça kapatıp skora bakma yöntemi)
- Ablasyonlar: yüz dalı / kare dalı / ikisi birlikte, SBI var/yok, bozulmalı veri var/yok, kare sayısı; ses için öznitelik tipi ve sessizlik

### Faz 7 — Demo ve rapor
- Gradio arayüzü: video yüklenir → son karar ve `P(sahte)`, iki dalın ayrı skorları, en şüpheli 3 kare ve ısı haritaları. Ses için aynı arayüzde ikinci sekme.

**7.1 Video tahmincisi** — `tahmin/video_tahminci.py`, `araclar/tahmin_kontrol.py`
- [x] Demo, test edilen sistemin aynısını çalıştırır; ön işleme yeniden yazılmadı. Şeritler eğitimdeki fonksiyonlarla çıkarılıp JPEG olarak kaydedilir ve geri okunur, tam karelerde köşe maskesi, CLIP, iki dalın başlıkları, medyan, birleştirici ve val'de seçilen eşik. Sistem ve eşik `video_esik.yaml`'dan okunur (`video_sistemi.sistem_oku`; son ölçüm script'i de aynı fonksiyonu kullanıyor)
- [x] Videodan tek pencere (16 kare) alınır. Dosya kimliği verilmezse dosyanın içeriğinin özetinden türetilir; aynı video, adı ne olursa olsun, aynı pencereyi ve sonucu verir. İsteğe bağlı aralık. Kare çıkarmadaki kurallar (kısa kenar en az 128 piksel, en az 8 kare) aynen uygulanır
- [x] Sonuç: kare başına iki dalın skorları, iki dalın video skorları, son skor, `P(sahte)`, eşik ve karar; modelin gördüğü kareler ve yüzler (en şüpheli kareler için)
- [x] Testler: sahte kodlayıcı, oyuncak başlıklar ve sahte yüz bulucuyla (`test_video_tahminci.py`). Sahte veride (rastgele ağırlıklı küçük CLIP, aynı tohum) tahmincinin skorları kayıtlı skorlarla birebir aynı çıktı (8 video, aralıklı ikisi dahil)
- [x] `tahmin_kontrol.py`: val'den 100 video (her veri setinden sınıf başına 25) ham dosyalarından baştan değerlendirilip kayıtlı val skorlarıyla karşılaştırılır. Kabul: dal ve son skorlarda en büyük fark 0,05 logit'ten küçük, yüz bulunma ve karar uyuşmazlığı 0
  - Sonuç (24 Aralık, RTX 3050): **uyumlu**. En büyük fark kare dalında 0,0020, yüz dalında 0,0027, son skorda 0,0002 logit (GPU'da yarım hassasiyetin yuvarlaması; öznitelikler 64'lük, demoda 16'lık batch'le hesaplanıyor). Yüz bulunma ve karar uyuşmazlığı 0. Video başına 0,51 sn. Video başına sonuçlar `raporlar/metrikler/tahmin_kontrolu.csv`

**7.2 Isı haritası** — `degerlendirme/isi_haritasi.py`, `VideoTahminci.isi_haritasi`, `araclar/isi_haritasi_ornekleri.py`, `ayarlar/demo.yaml`
- [x] Kapatma yöntemi (Zeiler ve Fergus, 2014): karenin 32x32 piksellik bir parçası CLIP'in normalizasyon ortalamasıyla (normalize girdide sıfır) kapatılır, skordaki (logit) düşüşe bakılır; parça 16 piksel adımla kaydırılır (kare başına 169 kopya). Bir pikselin değeri onu kapatan parçaların ortalama düşüşü: pozitif (kırmızı) sahte yönüne, negatif (mavi) gerçek yönüne itiyor. Gradyan gerekmiyor, model değişmiyor
- [x] Tam karelerde kapatma köşe maskesinden önce yapılır; maskelenen köşe haritada sıfır (model o bölgeyi görmüyor)
- Sınırlılık: model kararını bütün kareye yayılmış bir dokudan (ör. sıkıştırma izleri) veriyorsa hiçbir parça tek başına skoru belirgin değiştirmez, harita zayıf çıkar. Haritanın gücü ("en büyük etki") bu yüzden haritayla birlikte gösterilir
- Sınırlılık: mavi her zaman "bu bölge gerçek görünüyor" demek değil. Düz gri parçanın kendisi modele yapay görünüp skoru artırabilir; demoda Celeb-DF sahtesinde (id37_id17_0009, yüz skoru +44–47) yüzün çoğu maviydi, yalnızca burun ve yanak kırmızıydı. Haritalar raporda bu çekinceyle yorumlanacak
- [x] Testler: yalnızca belli bir bölgeye bakan oyuncak modelde harita o bölgeyi gösteriyor, bölgeden uzakta tam sıfır (`test_isi_haritasi.py`); tahmincide maskeli köşe sıfır
- [x] `isi_haritasi_ornekleri.py`: val'den her veri setinde en emin doğru sahte, en emin yanlış alarm ve en emin kaçırılan sahte; en şüpheli kare ve yüz haritalarıyla (`raporlar/grafikler/isi_haritasi_ornekleri_val.png`). Video başına 1,7 sn (iki harita dahil). Tahminci değişikliğinden sonra `tahmin_kontrol.py` yeniden uyumlu çıktı
- **Gözlemler (6 örnek; kanıt değil, gözlem):**
  - Celeb-DF'de iki dalın haritası da yüzde. En emin doğru sahtede kırmızı bölge yüzün ortasında (burun, ağız, yanaklar); yüz değiştirmenin harmanlama izlerinin beklendiği yer
  - En emin yanlış alarmda (gerçek, P 0,986) de kırmızı bölge yüzde (ağız, çene). Model doğru da yanlış da yüze bakıyor: harita *nereye* baktığını gösteriyor, orada *ne gördüğünü* göstermiyor. Raporda sınırlılık olarak yazılacak
  - En emin kaçırılan sahtede tam karenin çoğu yazı ve grafik, kişi küçük; yüz dalı yüzü güçlü biçimde gerçek yönüne itiyor (göz çevresi mavi)
  - GenVideo'da SVD şişesinde (P 1,0) kırmızı bölge şişenin dibinde, gölgede ve sağ alttaki masa ile kapı kenarında (logit 177'nin 42'si). Yanlış alarm veren gerçek Coca-Cola şişesinde (P 0,988) kırmızı etiketin ve şişenin üstünde, beyaz fon mavi (gerçek yönüne). Commit `4270aef`'in mesajındaki "GenVideo'da zayıf ve kareye dağılmış" ifadesi küçültülmüş ekran görüntüsüne dayanıyordu; tam çözünürlükte doğru değil
  - Kaçırılan Pika videosunda (P 0,015) yüz dalı sahte diyor (logit +15,0, kırmızı ağız ve yanaklarda), tam kare dalı kesin biçimde gerçek diyor (−49,1, eski fotoğraf görünümünün her yeri mavi) ve son karar kare dalından yana. Kare dalının logit'leri yüz dalınınkinden çok daha geniş aralıkta (±177'ye karşı ±70); birleştirici büyük değerleri veren dala daha çok uyuyor olabilir. Faz 6'da birleştiricinin ağırlıklarıyla incelenecek; sistem değiştirilmedi (eşik bu sisteme göre seçildi)

**7.3 Ses tahmincisi** — `tahmin/ses_tahminci.py`, `araclar/ses_tahmin_kontrol.py`
- [x] Son ses sistemi (XLS-R orta katmanlar + SVM) In-the-Wild ölçümündeki gibi çalışır: 16 kHz, sessizlik kırpma, tepe normalizasyonu, 4 sn'lik pencereler 2 sn adımla; pencere temsillerinin ortalaması (float32'de alınıp float16 saklanıyor, temsil dosyalarındaki gibi) SVM'ye verilir. Eşik 0,5 (`KARARLAR.md` 21). Pencerelerin tek tek olasılıkları yalnızca gösterim için; başlangıçları sessizlik kırpıldıktan sonraki sinyale göre
- [x] Videonun sesi PyAV ile 16 kHz tek kanala çevrilip aynı yoldan değerlendirilir (`videonun_sesini_cikar`); ses akışı yoksa sonuç yok
- [x] Kayıtlı temsillerden skor hesaplama `degerlendir.py`'den ortak modüle taşındı (`ssl_oznitelik.parca_skorlari`); son ölçüm script'i de onu kullanıyor. Pencere başlangıçları `on_isleme.pencere_baslangiclari`'na ayrıldı (`pencerelere_bol` aynı sonucu veriyor)
- [x] Testler: küçük rastgele XLS-R ve oyuncak sınıflandırıcıyla adımların ölçümdekiyle aynı olduğu, kısa kayıt, videodan ses çıkarma, sessiz video (`test_ses_tahminci.py`)
- [x] `ses_tahmin_kontrol.py`: In-the-Wild geliştirme yarısından 40 kayıt (sınıf başına 20) ses dosyalarından baştan değerlendirilip kayıtlı temsillerden hesaplanan olasılıkla karşılaştırılır. Kabul: olasılıkta en büyük fark 0,01'den küçük, karar uyuşmazlığı 0 (geliştirme temsilleri Colab'de L4'te çıkarıldı; küçük yuvarlama farkları beklenir)
  - Sonuç (24 Aralık, RTX 3050): **uyumlu**. En büyük fark 0,0006, ortanca 0,0001; karar uyuşmazlığı 0; kayıt başına 0,1 sn (ortalama 2,3 pencere). `degerlendir.py --deneme --modeller xlsr_orta_svm` taşınan fonksiyonla aynı sonucu verdi (dev EER %0,37)

**7.4 Gradio arayüzü** — `araclar/demo.py`, `tahmin/sunum.py`, `ayarlar/demo.yaml`
- [x] Video sekmesi: karar ve sahte olasılığı (eşiğe 10 puandan yakınsa "güvenilmemeli" notu), değerlendirilen pencere, iki dalın skorları ve yüz bulunan kare sayısı, videonun biçimi; en şüpheli 3 tam kare ve 3 yüz ısı haritalarıyla. İsteğe bağlı aralık (gerçek dünya tablosundaki biçim: `12-20` ya da `0:12-0:20`). Videoda ses varsa ses sistemiyle ayrıca değerlendirilir
- [x] Ses sekmesi: karar ve olasılık, en şüpheli pencere, pencere tablosu
- [x] Dosyalar oynatıcı yerine dosya kutusuyla yükleniyor. İlk sürümde Gradio'nun video bileşeni Celeb-DF videosunda "video not playable" ve hata verdi: bileşen videoyu tarayıcıda oynatmaya, olmazsa ffmpeg ile dönüştürmeye çalışıyor (VS Code'un tarayıcısı H.264 oynatmıyor, ffmpeg kurulu değil). Sistem videoyu PyAV ile kendisi okuduğu için oynatıcıya gerek yok. Sesler de aynı nedenle dosya kutusuyla: WAV ve FLAC ölçümdeki gibi librosa ile, öteki biçimler (telefonun m4a'sı, mp3) PyAV ile 16 kHz WAV'a çevrilerek okunuyor (yeniden örnekleme farklı kütüphaneyle; sonuç ölçülen hesaptan çok az farklı olabilir)
- [x] Her sonucun altında sınırlılık notu (analiz aracı, kanıt değil). Arayüz yalnızca bu bilgisayarda açılıyor (127.0.0.1); Gradio'nun kullanım istatistiği kapalı (sahte veride denenirken dışarıya bağlantı denediği görüldü, kapatılınca denemedi)
- [x] Gösterilen metin ve görseller `sunum.py`'de, arayüzden bağımsız test ediliyor (`test_sunum.py`). Sahte veride uçtan uca denendi: video ve ses işlevleri, hatalı aralık, sunucunun açılması
- [x] Galeriler: her kare yanında ısı haritasıyla, üç çift tek satırda, görseller kesilmeden; açıklamalar kısa (kare, saniye, skor). Sahte veride tarayıcıda ekran görüntüsüyle kontrol edildi
- [x] Yerelde elle deneme: val'den birkaç video, gerçek dünya kümesinden olmayan bir video ve bir ses kaydı. Gerçek dünya kümesinin videoları demoda **açılmaz**: küme kapatılmadan model bu videolara bakmamalı
  - 24 Aralık: val'den 3 video, üçü de doğru. Celeb-DF sahte (id37_id17_0009) %97,8 sahte; Celeb-DF gerçek (id56_0007) %28,6, gerçek (tam kare dalı +3,4 ile hafifçe sahte yönünde, yüz dalı −2,9 ile gerçek yönünde; birleşik karar gerçek); GenVideo SVD (SVD_9688) %99,1 sahte
  - 28 Aralık, yeni sistemle (orta bloklar, yedi üretici, eşik logit 0,185): Celeb-DF gerçek (id56_0007) **gerçek**, %14,7 (eski sistemde %28,6; yüz dalı −10,6, eskiden −2,9; tam kare dalı +1,2, eskiden +3,4). Telefonla çekilmiş, WhatsApp'tan gelen bir video (gitar çalan kişi; 624x352, 60 kare/sn, 15 sn, H.264; eğitimde görülmemiş bir biçim) **gerçek**, %2,7 (tam kare dalı −19,0; yüz aşağı baktığı için bulunamadı, karar yalnızca tam kareden)
  - Ses: o videonun sesi (konuşma değil, gitar) sahte, %54,4; bir WhatsApp sesli mesajı (Opus, 4,6 sn) sahte, %56,4. İkisinde de demo "eşiğe yakın, güvenilmemeli" uyarısı verdi. Ses modeli yalnızca konuşmayla eğitildi (müzik görülmemiş alan); Opus kodeği eğitimdeki bozulmalarda yok (gürültü, yankı, bant sınırlaması, MP3). In-the-Wild'da da gerçeklerin ~%17'sine 0,5'te yanlış alarm vardı (KARARLAR.md 21). Raporda sınırlılık olarak: sesli mesaj ve müzik. Tek tek örnekler; kanıt değil, gözlem
- Rapor: giriş, GAN ve diğer üretim yöntemleri, ilgili çalışmalar, veri, yöntem, deney düzeni, sonuçlar, ablasyon, sınırlılıklar, sonuç

### Zaman kalırsa: metrikleri yükseltmek için fikirler

Zorunlu işler (gerçek dünya kümesi, Faz 6, rapor) bittikten sonra, zaman kalırsa. GenVideo'yla ilgili maddeler (2, 3, 6) artık zaman kalırsa değil; 5.8'de, Faz 6'dan önce yapılacak. Sıra beklenen kazanca ve maliyete göre. Tahminler ölçüm değil; literatüre ve kendi deneylerimize dayanıyor, gerçek kazanç daha az çıkabilir ve iyileştirmelerin etkileri üst üste toplanmaz.

**Kurallar:**
- Video test kümeleri henüz kullanılmadı. Video tarafındaki her iyileştirme val'de seçilir ve testte bir kez ölçülür. Son ölçümden önce yapılırsa sonuç temiz kalır; sonra yapılırsa raporda "test sonuçları görüldükten sonra" diye belirtilir.
- Ses test kümeleri (ASVspoof eval, In-the-Wild test yarısı) bir kez kullanıldı. Ses sistemindeki bir değişiklik aynı kümelerde yeniden ölçülürse raporda böyle belirtilir. Temiz bir ses ölçümü ancak Deepfake-Eval'in ses kısmıyla mümkün olurdu; erişim reddedildi (4.1). Seçim In-the-Wild geliştirme yarısında yapılır.
- Zaman önceliği: gerçek dünya kümesini tamamlamak bu listenin hepsinden önce gelir. Küme olmadan hangi iyileştirmenin gerçek dünyada işe yaradığı bilinemez.

**Video (şu an: Celeb-DF val EER ~%21; GenVideo'da görülmemiş üretici ~%9 (5.4b); gerçek dünya için beklenti AUC 0,65–0,80):**

| Sıra | Ne | Neden | Süre | Beklenen kazanç (tahmin) |
|---|---|---|---|---|
| 1 | EfficientNet-B0'ın son sisteme üçüncü dal olarak eklenmesi (yüzü olan videolarda; birleştirici üç dalla val'de yeniden eğitilir, eşik yeniden seçilir) | 5.7'de Celeb-DF val EER'ı %2,25 (CLIP yüz dalı ~%22). Çekince: Celeb-DF test kümesi aynı veri setinden, orada da çok iyi görünecek; asıl soru gerçek dünyadaki yüz manipülasyonları. Yalnızca Celeb-DF ile eğitildiği için GenVideo'da şans düzeyinde; birleştiricinin bunu öğrenmesi gerekir | 3–4 saat (val ve test videolarının skorları, birleştirici, eşik, tahminci ve demo) | Celeb-DF val'de büyük (ör. %21 → %5–10); gerçek dünyada belirsiz |
| 2 | **5.8b'ye alındı.** Birleştirici kalibrasyonu: dalların logit'leri birleştirilmeden önce val'de ayrı ayrı aynı ölçeğe getirilir (ör. her dal için Platt ölçeklemesi), sonra eşik yeniden seçilir | Kare dalının logit'leri yüz dalınınkinden çok daha geniş aralıkta (±177'ye karşı ±70); kaçırılan Pika videosunda yüz dalı doğruyken kare dalı kararı ezdi (7.2) | 1–2 saat | Celeb-DF'te 1–2 puan; ucuz ve yöntem olarak doğru |
| 3 | **5.8f'ye alındı.** Daha büyük CLIP: ViT-L/14 (Ojha vd., 2023'ün kullandığı model); öznitelikler yeniden çıkarılır, başlıklar, birleştirici ve eşik yeniden seçilir | Büyük modelin temsili veri setleri arasında daha iyi genelleşiyor; 4 GB kartta yarım hassasiyetle çalışır (~2–3 kat yavaş) | 3–5 saat | Celeb-DF %15–18, görülmemiş üretici %5–7, gerçek dünya +0,03–0,05 AUC. En umut verici olanı |
| 4 | 5.6: CLIP'in yalnızca LayerNorm parametrelerinin eğitilmesi (GenD; Yermakov vd., 2025) | Yüz değiştirmenin ince izleri dondurulmuş temsilde zayıf kalıyor; GenD veri setleri arasında büyük kazanç bildiriyor | yarım gün – 1 gün, büyük ihtimalle Colab | Celeb-DF %12–16 |
| 5 | Videodan birden fazla pencere (ör. üç pencere, skorların ortalaması ya da en yükseği) | Karar şu an tek bir 2–4 saniyelik pencereye bağlı; uzun ve kısmen sahte videolarda önemli | 4–6 saat (şeritler yeniden çıkarılır) | 1–3 puan |
| 6 | **5.8e'ye alındı.** Daha fazla ve daha yeni üreticiyle eğitim (GenVideo'nun öteki üreticileri ya da daha yeni veri setleri) | Eğitim verisi 2023–2024 üreticilerinden; bugünkü Veo, Sora, Kling videoları çok daha gerçekçi. Hiçbir model görmediği üretici türünü güvenilir biçimde yakalayamaz | 1–2 gün (indirmeler çok büyük) | Görülmemiş üretici %3–5, gerçek dünya +0,05–0,10 AUC. Gerçek dünya için en etkili olanı, en pahalısı |

Hepsi birlikte (iyimser): Celeb-DF ~%10–14, görülmemiş üretici ~%3–5, gerçek dünya AUC ~0,80–0,85. Celeb-DF'i asıl model iyileştirmeleri (1, 3, 4), gerçek dünyayı asıl veri (6) iyileştirir.

**Ses (şu an In-the-Wild test yarısı EER %12,6; literatür %7–11):**

| Sıra | Ne | Neden | Süre | Beklenen kazanç (tahmin) |
|---|---|---|---|---|
| 1 | XLS-R + SVM ile ince ayarlı modelin skorlarının birleştirilmesi | İkisi In-the-Wild'da neredeyse aynı (%12,6 ve %12,8) ama ASVspoof saldırılarında çok farklı yanılıyorlar (A10, A11); farklı hatalar birleşince azalabilir | 1–2 saat | %10–11 |
| 2 | Daha çeşitli bozulmalarla eğitim (telefon kodekleri, oda yankısı, gürültü türleri) | In-the-Wild'daki gerçeklerin ~%17'sine 0,5'te yanlış alarm; gerçek kayıtlarda skor gürültü tabanıyla artıyor (KARARLAR.md 21) | yarım gün (temsiller yeniden çıkarılır) | %9–10 |
| 3 | XLS-R üstünde AASIST başlığı (W2V2-AASIST referansıyla birlikte) | Literatürün en iyi sistemleri bu yapıda | 1 gün, Colab | %7–9 |

Ses tarafı zaten literatüre yakın; kalan kazanç birkaç puan ve temiz ölçmek için ayrı bir test kümesi yok (Deepfake-Eval'e erişim reddedildi). Bu yüzden önce video.

---

## 6. Kritik noktalar
- **Sızıntı:** Aynı videonun kareleri, aynı kişinin videoları veya aynı konuşmacının kayıtları hem train'de hem test'te olamaz. GenVideo'da test üreticileri eğitimde görülmez.
- **Sessizlik tuzağı:** ASVspoof 2019 LA'da baştaki sessizliğin süresi sınıfla ilişkili; model konuşma yerine sessizliği öğrenebilir (Müller vd., 2021).
- **Videodaki karşılığı — biçim tuzağı:** GenVideo'da gerçek ve sahte videolar farklı kaynaklardan geliyor; çözünürlük, FPS, süre, sıkıştırma ve filigran sınıfla ilişkili olabilir. Model sahteliği değil bunları öğrenebilir. Çözüm: bütün videoları aynı boyuta ve aynı sıkıştırmaya getirmek, 4.6'da bu farkları ölçmek, filigranlı videoları ayıklamak.
- **Yüzü olmayan videolar:** Tamamen üretilmiş videolarda yüz küçük, yan dönük veya hiç olmayabilir; bu yüzden tam kare dalı var.
- **Dengesizlik:** ASVspoof ~1:9, Celeb-DF ~1:6 (gerçek:sahte). Accuracy tek başına yanıltıcı; AUC ve EER esas alınır.
- **4 GB VRAM:** Ses tarafı rahat. Video tarafında omurga dondurulduğu için öznitelik çıkarma yerelde yapılır; omurganın eğitilmesi gerekirse Colab.
- **Yeni üreticiler:** Elimizdeki eğitim verisi 2023–2024 üreticilerinden. Bugün internette dolaşan videolar daha yeni araçlarla yapılıyor; gerçek dünya kümesindeki başarı bu yüzden düşük çıkabilir. Bu bir sınırlılık olarak raporlanır ve hangi videolarda neden yanıldığı incelenir.

## 7. Hoca görüşmesinden çıkan hedefler

| Hocanın söylediği | Plandaki karşılığı |
|---|---|
| "Generator ve discriminator birbirleriyle yarış halinde eğitiliyor." | Tespit modelimiz kavram olarak bir discriminator'dır; farkı, karşısında birlikte eğitilen bir generator olmaması. Projede GAN eğitilmiyor ama GAN'ın izleri inceleniyor: ses tarafında A07 saldırısı GAN kullanıyor (Faz 3'te ayrıca bakılır), video tarafında GAN ve yukarı örneklemenin frekans izleri 4.6'da gösteriliyor. Raporda GAN'dan bugünkü difüzyon modellerine geçiş ve bunun tespit için anlamı anlatılır. |
| "Benim derdim %95 doğruluktan ziyade anlaman." | Kısayol analizleri (sessizlik, video biçim tuzağı), ısı haritaları, en emin yanlışların incelenmesi ve ablasyonlar planın parçası. Sonuçlar dürüstçe, düştüğü yerle birlikte raporlanır. |
| "İnternetteki videoyu yüklediğimde fake mi değil mi söylesin." | Tamamen üretilmiş videolar için kare dalı ve GenVideo verisi; sosyal medya bozulmalarıyla eğitim; kendi gerçek dünya test kümemiz; Gradio demosu. |

**Beklenen sonuçlar (kaba tahmin):** Celeb-DF testinde AUC 0,85–0,95; GenVideo'nun görülmemiş üreticilerinde 0,75–0,90; kendi gerçek dünya kümemizde 0,65–0,80.

## Kaynaklar
- Wang vd., *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech*, 2020.
- Müller vd., *Does Audio Deepfake Detection Generalize?*, Interspeech 2022.
- Müller vd., *Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?*, 2021.
- Li vd., *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*, CVPR 2020.
- Rössler vd., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019.
- Goodfellow vd., *Generative Adversarial Nets*, NeurIPS 2014.
- Durall vd., *Unmasking DeepFakes with simple Features*, 2020.
- Radford vd., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
- Ojha vd., *Towards Universal Fake Image Detectors that Generalize Across Generative Models*, CVPR 2023.
- Shiohara ve Yamasaki, *Detecting Deepfakes with Self-Blended Images*, CVPR 2022.
- Wang vd., *CNN-generated images are surprisingly easy to spot... for now*, CVPR 2020.
- Yermakov vd., *Deepfake Detection that Generalizes Across Benchmarks* (GenD), 2025.
- Zeiler ve Fergus, *Visualizing and Understanding Convolutional Networks*, ECCV 2014.
- Tan ve Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019.
- Kundu vd., *Towards a Universal Synthetic Video Detector: From Face or Background Manipulations to Fully AI-Generated Content* (UNITE), CVPR 2025.
- Chen vd., *DeMamba: AI-Generated Video Detection on Million-Scale GenVideo Benchmark*, 2024.
- Zhang vd., *PIA: Your Personalized Image Animator via Plug-and-Play Modules in Text-to-Image Models*, 2023 (GenVideo'nun SD satırının kaynağı).
- Koutlis ve Papadopoulos, *Leveraging Representations from Intermediate Encoder-Blocks for Synthetic Image Detection* (RINE), ECCV 2024.
- Zheng vd., *D3: Training-Free AI-Generated Video Detection Using Second-Order Features*, ICCV 2025.
- Chandra vd., *Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes Circulated in 2024*, 2025.
