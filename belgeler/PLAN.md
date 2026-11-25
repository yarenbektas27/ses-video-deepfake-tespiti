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
    ├── VERI_SETLERI.md
    └── KARARLAR.md
```

Dosyalar ilgili faza gelindiğinde oluşturulur; önceden boş dosya açılmaz.

### Adlandırma kuralları
- Dosya, klasör, değişken ve fonksiyon isimleri Türkçe; **Türkçe karakter yok** (ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u), küçük harf, kelimeler alt çizgiyle (`on_isleme.py`).
- Yorumlar, docstring'ler, belgeler ve commit mesajları Türkçe karakterli ve dil kurallarına uygun.
- Standart dosyalar İngilizce kalır: `requirements.txt`, `README.md`, `.gitignore`, `.venv`, `__init__.py`.
- Kodun içindeki model klasörü `mimariler/`, veri klasörü `veri_isleme/` — üst seviyedeki `modeller/` ve `veri/` ile karışmasın diye.
- Türkçesi zorlama olan ML terimleri (batch, epoch vb.) için tek bir kural seçilir ve her yerde ona uyulur.

---

## 3. Veri setleri

| Rol | Ses | Video |
|---|---|---|
| Ana (eğitim + test) | ASVspoof 2019 LA — serbest, Edinburgh DataShare | Celeb-DF v2 — **form ile**, onay günler sürebilir |
| Genelleme testi | In-the-Wild — serbest, Hugging Face | FaceForensics++ c23 — form ile, opsiyonel |

- ASVspoof 2019 LA: resmi train/dev/eval bölünmesi var; eval'de eğitimde görülmemiş saldırılar (A07–A19). Train'de 2.580 gerçek / 22.800 sahte.
- Celeb-DF v2: 590 Celeb-real + 300 YouTube-real gerçek, 5.639 sahte video; resmi test listesi var.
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

Her yeni paket kurulduğunda sürümüyle birlikte `requirements.txt`'ye elle eklenir (`pip freeze` kullanılmaz: CUDA adresini kaybeder ve PowerShell dosyayı UTF-16 yazar).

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

### Faz 1 — Kurulum ve veriyi tanıma

**1.1 Ortam ✓**
- [x] Python 3.11.9 ile `.venv` oluşturuldu, VSCode'a tanıtıldı (PowerShell ExecutionPolicy: RemoteSigned)
- [x] `torch 2.15.0+cu132`, `torchvision 0.29.2+cu132` kuruldu
- [x] `araclar/pytorch_gpu_kontrol.py` ile doğrulandı: RTX 3050 Laptop, 4.0 GB, cuDNN 9.26, GPU'da matris çarpımı çalışıyor
- [x] Paket listesi `--extra-index-url` satırıyla elle yazıldı (`gereksinimler.txt` → `requirements.txt` olarak yeniden adlandırılacak)

**1.2 Klasör yapısı ve git**
- [ ] Bölüm 2'deki klasörler oluşturuldu
- [ ] `git --version` kontrol edildi, repo başlatıldı
- [ ] `.gitignore`: `.venv/`, `veri/ham/`, `veri/ara/`, `veri/islenmis/`, `modeller/`, `__pycache__/`, `.ipynb_checkpoints/`
- [ ] İlk commit; (opsiyonel) GitHub'a yükleme
- Doğrulama: veri klasörüne konan bir dosya `git status`'ta görünmüyor

**1.3 Veri edinimi**
- [ ] Celeb-DF formu kurumsal e-postayla gönderildi (tarih: ____)
- [ ] (Opsiyonel) FaceForensics++ formu gönderildi
- [ ] ASVspoof 2019 LA (`LA.zip`) indirildi → `veri/ham/asvspoof2019/`
- [ ] In-the-Wild indirildi → `veri/ham/in_the_wild/`
- [ ] Disk alanı kontrol edildi

**1.4 Ses metadata tablosu** — `veri_isleme/ses/tablo.py`, `araclar/ses_hazirla.py`
- [ ] Train/dev/eval protokolleri tek tabloya: dosya kimliği, yol, konuşmacı, saldırı tipi, etiket, split
- [ ] Doğrulama: train'de 2.580 gerçek / 22.800 sahte; eksik dosya sayısı 0
- [ ] Tablo `veri/ara/ses/` altına kaydedildi

**1.5 Keşifsel analiz** — `defterler/01_ses_kesif.ipynb`, `02_ses_sessizlik_analizi.ipynb`
- [ ] Split başına sınıf dengesi ve saldırı tipi dağılımı
- [ ] Süre dağılımı → kesit uzunluğu kararı
- [ ] Gerçek/sahte örnek dinleme ve spektrogram karşılaştırması
- [ ] Baştaki sessizlik süresinin sınıfa göre dağılımı
- Kararlar sadece train/dev'e bakılarak verilir

**1.6 Karar günlüğü** — `belgeler/KARARLAR.md`
- [ ] Etiket sözleşmesi, kesit uzunluğu, sessizlik bulgusu gerekçeleriyle yazıldı

**Faz 1 bitti sayılır:** CUDA çalışıyor; ses verisi indirilmiş ve tablosu doğrulanmış; EDA'da süre ve sessizlik grafikleri var; Celeb-DF formu gönderilmiş.

### Faz 2 — Ses: ön işleme ve klasik ML
- `on_isleme.py`: 16 kHz mono yükleme, tepe normalizasyonu, sabit uzunluk (repeat/zero pad, eğitimde rastgele kırpma)
- `ses_oznitelik.py`: MFCC, LFCC (kendin kurulacak), log-spektrogram; mean+std havuzlama
- `metrikler.py`: AUC, EER, accuracy, balanced accuracy, F1
- `klasik.py`: `StandardScaler` + SVM / LogReg / XGBoost pipeline'ı
- Çıktı: dev kümesinde EER raporu

### Faz 3 — Ses: derin öğrenme
- `ses_cnn.py`: log-spektrogram üzerinde 4 bloklu küçük 2D CNN
- `egitici.py`: ses ve video için ortak eğitim döngüsü, AMP, erken durdurma, checkpoint
- Sessizlik kırpma açık/kapalı karşılaştırması
- ASVspoof'ta eğit → In-the-Wild'da test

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
