# Proje Planı — Deepfake Manipülasyon Tespiti

## 1. Hedef

Verilen bir ses kaydı veya video için `P(sahte)` olasılığı üreten ikili sınıflandırma sistemi.

- **Ses:** TTS ve ses dönüştürme (VC) ile üretilmiş sahte konuşma
- **Video:** Yüz değiştirme (face-swap) tipi deepfake'ler
- Her modalite için önce klasik ML, sonra derin öğrenme; ardından karşılaştırma ve genelleme testi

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
│   ├── video_veri.yaml
│   ├── video_klasik.yaml
│   └── video_cnn.yaml
│
├── araclar/                      # terminalden çalıştırılan script'ler
│   ├── pytorch_gpu_kontrol.py
│   ├── ses_hazirla.py
│   ├── video_hazirla.py
│   ├── oznitelik_cikar.py
│   ├── egit.py
│   ├── degerlendir.py
│   └── tahmin_et.py
│
├── veri/                         # git'e girmez (bolumler/ hariç)
│   ├── ham/                      # indirilen orijinal veri, dokunulmaz
│   ├── ara/                      # metadata tabloları, yüz kırpıntıları
│   ├── islenmis/                 # modele girecek son hali
│   └── bolumler/                 # train/val/test listeleri (git'te tutulur)
│
├── defterler/                    # sadece keşif (EDA)
│   ├── 01_ses_kesif.ipynb
│   ├── 02_ses_sessizlik_analizi.ipynb
│   ├── 03_video_kesif.ipynb
│   └── 04_yuz_kontrol.ipynb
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
│       │       ├── tablo.py
│       │       ├── kareler.py    # kare örnekleme
│       │       ├── yuzler.py     # yüz bulma ve kırpma
│       │       └── veri_kumesi.py
│       ├── oznitelikler/
│       │   ├── ses_oznitelik.py  # MFCC, LFCC, spektrogram
│       │   └── video_oznitelik.py
│       ├── mimariler/
│       │   ├── klasik.py         # SVM, XGBoost vb.
│       │   ├── ses_cnn.py
│       │   └── video_cnn.py
│       ├── egitim/
│       │   ├── egitici.py
│       │   └── erken_durdurma.py
│       ├── degerlendirme/
│       │   ├── metrikler.py      # AUC, EER
│       │   ├── birlestirme.py    # kare skorları → video skoru
│       │   └── grafikler.py
│       ├── tahmin/
│       │   └── tahminci.py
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
| Ana (eğitim + test) | ASVspoof 2019 LA — serbest, Edinburgh DataShare veya Zenodo | Celeb-DF v2 — form ile, bağlantılar form gönderilince geliyor |
| Genelleme testi | In-the-Wild — serbest, Hugging Face | FaceForensics++ c23 — form ile, opsiyonel |

- ASVspoof 2019 LA: resmi train/dev/eval bölünmesi var; eval'de eğitimde görülmemiş saldırılar (A07–A19). Train'de 2.580 gerçek / 22.800 sahte.
- Celeb-DF v2: 590 Celeb-real + 300 YouTube-real gerçek, 5.639 sahte video; resmi test listesi var.
- In-the-Wild: 31.779 kayıt, 54 konuşmacı (meta dosyasına göre), %63 gerçek / %37 sahte; yalnızca test için kullanılır.
- Eval/test kümeleri sadece en sonda, bir kez kullanılır.

## 4. Kütüphaneler

| Amaç | Kütüphane |
|---|---|
| Derin öğrenme | `torch`, `torchvision` (CUDA 13.2), `timm` |
| Klasik ML | `scikit-learn`, `xgboost` |
| Ses | `librosa`, `soundfile` |
| Video / görüntü | `opencv-python` |
| Veri / ayar | `numpy`, `pandas`, `pyyaml` |
| Görselleştirme | `matplotlib`, `tensorboard` |
| Test | `pytest` |

Her yeni paket kurulduğunda sürümüyle birlikte `requirements.txt`'ye elle eklenir. Sürümler `pip freeze | Select-String "^paket=="` ile ekranda görülüp kopyalanır; `pip freeze > requirements.txt` kullanılmaz (CUDA adresini kaybeder ve PowerShell dosyayı UTF-16 yazar).

---

## 5. Fazlar

| Faz | İçerik | Süre |
|---|---|---|
| **1** | Ortam, klasör yapısı + git, veri edinimi, ses verisini tanıma | ~1 hafta |
| **2** | Ses ön işleme, öznitelikler, metrikler, klasik ML baseline | ~1 hafta |
| **3** | Ses CNN, In-the-Wild ile genelleme testi | 1–2 hafta |
| **4** | Video veri hattı: kare örnekleme, yüz kırpma, kimlik bazlı split | 1–2 hafta |
| **5** | Video modelleri: FFT baseline, EfficientNet-B0, video düzeyinde skor | ~2 hafta |
| **6** | Ablasyonlar ve hata analizi | ~1 hafta |
| **7** | Demo ve rapor | ~1 hafta |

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

### Faz 2 — Ses: ön işleme ve klasik ML

**Amaç:** İlk çalışan modeli elde etmek. Ses dosyalarından öznitelik çıkarılır, klasik ML modelleri eğitilir ve dev kümesinde EER ile değerlendirilir.

**Kurulacak paketler:** `xgboost`, `pytest` (scikit-learn 1.5'te kuruldu). Her biri sürümüyle `requirements.txt`'ye eklenir.

**2.1 Ayar dosyaları** — `ayarlar/ses_veri.yaml`, `ayarlar/ses_klasik.yaml`, `ayar.py`
- [ ] `ses_veri.yaml`: örnekleme hızı (16 kHz), kesit süresi (4 sn), uzatma yöntemi (tekrar), sessizlik kırpma (açık, 40 dB) — `KARARLAR.md` 7–9
- [ ] `ses_klasik.yaml`: öznitelik türü ve parametreleri, model adı ve parametreleri
- [ ] `ayar.py`'ye `ayar_yukle(dosya_adi)` fonksiyonu: `ayarlar/` klasöründeki YAML dosyasını okuyup sözlük döndürür
- Script'lerde sabit olarak duran deney parametreleri bu dosyalara taşınır

**2.2 Ön işleme** — `veri_isleme/ses/on_isleme.py`
- [ ] `ses_yukle`: 16 kHz, mono, float32
- [ ] `tepe_normalize`: en yüksek genlik 1 olacak şekilde ölçekleme; sessiz kayıtta sıfıra bölme olmamalı
- [ ] `sessizlik_kirp`: baştaki ve sondaki sessizliği kırpma (ayara bağlı)
- [ ] `uzunluk_sabitle`: kısa kaydı tekrar ederek uzatma, uzun kaydı kesme (eğitimde rastgele, testte baştan)
- [ ] `on_isle`: yukarıdaki adımları ayar dosyasına göre sırayla uygulayan fonksiyon
- [ ] `testler/test_on_isleme.py`: çıktının her zaman tam istenen uzunlukta olduğunu ve sessiz kayıtta hata çıkmadığını doğrulayan testler
- Doğrulama: birkaç kaydın ön işlenmiş hali dinlenir

**2.3 Öznitelik çıkarma** — `oznitelikler/ses_oznitelik.py`, `araclar/oznitelik_cikar.py`
- [ ] MFCC (`librosa`), LFCC (doğrusal filtre bankası + DCT, kendimiz kuruyoruz), log-spektrogram (Faz 3 için)
- [ ] Delta ve delta-delta öznitelikleri
- [ ] İstatistik havuzlama: zamana yayılmış öznitelikleri ortalama ve standart sapmayla tek vektöre indirme
- [ ] Script: her bölüm için öznitelik matrisi, etiketler, konuşmacılar ve dosya kimlikleri `veri/islenmis/ses/<öznitelik türü>/` altına `.npy` olarak kaydedilir
- Önce 500 dosyada çalıştırılıp süre ölçülür, toplam süre tahmin edilir

**2.4 Metrikler** — `degerlendirme/metrikler.py`
- [ ] `eer_hesapla`: EER değeri ve o noktadaki eşik
- [ ] `metrikleri_hesapla`: AUC, EER, doğruluk, dengeli doğruluk, F1
- [ ] `testler/test_metrikler.py`: elle hesaplanabilen küçük örneklerle doğrulama (mükemmel ayrım → EER 0, rastgele skor → EER ≈ 0.5)

**2.5 Klasik modeller ve eğitim** — `mimariler/klasik.py`, `araclar/egit.py`
- [ ] `model_olustur`: `StandardScaler` + model içeren pipeline; lojistik regresyon, SVM, Random Forest, XGBoost
- [ ] Sınıf dengesizliği için sınıf ağırlıkları (XGBoost'ta `scale_pos_weight`)
- [ ] Script: train kümesinde eğitir, dev kümesinde değerlendirir; modeli `modeller/` altına, metrikleri ve kullanılan ayar dosyasının kopyasını `raporlar/metrikler/` altına kaydeder

**2.6 Deneyler**
- [ ] 2 öznitelik (MFCC, LFCC) × 4 model karşılaştırması
- [ ] En iyi kombinasyonla sessizlik kırpma açık/kapalı karşılaştırması
- [ ] Her deney `raporlar/deney_gunlugu.md`'ye bir satır olarak yazılır

**2.7 Sonuçlar**
- [ ] Dev sonuç tablosu ve ROC eğrileri `raporlar/` altında
- [ ] En iyi model kaydedildi
- [ ] Seçilen öznitelik ve model gerekçesiyle `KARARLAR.md`'ye eklendi
- Eval kümesine hâlâ dokunulmaz

**Faz 2 bitti sayılır:** Metrik testleri geçiyor; 8 kombinasyonun dev sonuçları tabloda; sessizlik deneyinin sonucu yazılmış; en iyi model kaydedilmiş.

### Faz 3 — Ses: derin öğrenme
- `ses_cnn.py`: log-spektrogram üzerinde 4 bloklu küçük 2D CNN
- `egitici.py`: ses ve video için ortak eğitim döngüsü, AMP, erken durdurma, checkpoint
- Sessizlik kırpma açık/kapalı karşılaştırması
- ASVspoof'ta eğit → In-the-Wild'da test; uzun In-the-Wild kayıtları kayan pencerelerle de değerlendirilir (`KARARLAR.md` 10)

### Faz 4 — Video veri hattı
- `tablo.py`: dosya adından kimlik çıkarma; resmi test listesi
- `kareler.py`: video başına 16 eşit aralıklı kare (OpenCV BGR→RGB'ye dikkat)
- `yuzler.py`: yüz tespiti (OpenCV YuNet), 1.3× margin, 224×224 kırpma
- `bolme.py`: kimlik bazlı train/val; sonuç `veri/bolumler/`'e
- Doğrulama: rastgele 50 kırpıntı gözle kontrol

### Faz 5 — Video modelleri
- `video_oznitelik.py`: FFT azimutal ortalama spektrum + LogReg/SVM
- `video_cnn.py`: EfficientNet-B0 (timm, ImageNet ön-eğitimli). 4 GB VRAM için AMP açık, batch 16'dan başla
- `birlestirme.py`: kare skorları → video skoru (mean / median / max / topk)
- Bellek yetmezse: önce batch, sonra çözünürlük düşürülür; olmazsa Colab

### Faz 6 — Analiz
- Saldırı tipine göre EER, cross-dataset düşüşü, en emin yanlış tahminlerin incelenmesi
- Ablasyonlar: öznitelik tipi, sessizlik, kare sayısı, augmentasyon

### Faz 7 — Demo ve rapor
- Gradio arayüzü (`tahmin/tahminci.py` üzerinden)
- Rapor: giriş, ilgili çalışmalar, veri, yöntem, deney düzeni, sonuçlar, ablasyon, sınırlılıklar, sonuç

---

## 6. Kritik noktalar
- **Sızıntı:** Aynı videonun kareleri, aynı kişinin videoları veya aynı konuşmacının kayıtları hem train'de hem test'te olamaz.
- **Sessizlik tuzağı:** ASVspoof 2019 LA'da baştaki sessizliğin süresi sınıfla ilişkili; model konuşma yerine sessizliği öğrenebilir (Müller vd., 2021).
- **Dengesizlik:** ASVspoof ~1:9, Celeb-DF ~1:6 (gerçek:sahte). Accuracy tek başına yanıltıcı; AUC ve EER esas alınır.
- **4 GB VRAM:** Ses tarafı rahat; video CNN'de AMP zorunlu.

## Kaynaklar
- Wang vd., *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech*, 2020.
- Müller vd., *Does Audio Deepfake Detection Generalize?*, Interspeech 2022.
- Müller vd., *Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?*, 2021.
- Li vd., *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*, CVPR 2020.
- Rössler vd., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019.
- Durall vd., *Unmasking DeepFakes with simple Features*, 2020.
- Tan & Le, *EfficientNet: Rethinking Model Scaling for CNNs*, ICML 2019.
