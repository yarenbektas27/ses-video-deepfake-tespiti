# Kod Standartları

Projedeki bütün Python dosyaları, notebook'lar ve commit mesajları bu kurallara göre yazılır. Amaç, kodun tamamının tek bir elden çıkmış gibi tutarlı görünmesi ve okunmasıdır.

Bir kural bu belgede yoksa, aynı türden mevcut koda bakılır ve oradaki tercih sürdürülür.

---

## 1. Dil

| Öğe | Dil | Türkçe karakter |
|---|---|---|
| Dosya, klasör, değişken, fonksiyon, sınıf adları | Türkçe | **Yok** (ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u) |
| Yorumlar ve docstring'ler | Türkçe | Var |
| Ekrana yazdırılan metinler, hata mesajları | Türkçe | Var |
| Belgeler (`.md`) ve commit mesajları | Türkçe | Var |
| Standart dosyalar (`requirements.txt`, `README.md`, `.gitignore`, `__init__.py`) | İngilizce | — |

### Terim sözlüğü

Bazı makine öğrenmesi terimlerinin Türkçesi zorlama duruyor. Bunlar için tek bir karar verildi ve her yerde ona uyulur.

| Kavram | Kodda kullanılan | Not |
|---|---|---|
| Eğitim / doğrulama / test (genel kavram) | `egitim`, `dogrulama`, `test` | Değişken ve fonksiyon adlarında |
| Veri setinin bölüm adları | `train`, `dev`, `eval`, `test` | Veri setlerinin kendi adları; **değiştirilmez** |
| batch, epoch, logit | `batch`, `epoch`, `logit` | İngilizce kalır: `batch_boyutu`, `epoch_sayisi` |
| learning rate | `ogrenme_orani` | |
| loss | `kayip` | `egitim_kaybi`, `dogrulama_kaybi` |
| feature | `oznitelik` | |
| label | `etiket` | |
| score | `skor` | |
| sample (örnek) | `ornek` | |
| sample rate | `ornekleme_hizi` | |
| seed | `tohum` | |
| device | `cihaz` | `cihaz = torch.device("cuda")` |
| Metrik adları | `auc`, `eer`, `f1`, `dogruluk` | Kısaltmalar küçük harfle |
| Model mimarileri, kütüphane adları | Özgün haliyle | `svm`, `cnn`, `efficientnet_b0` |

---

## 2. Adlandırma

| Öğe | Biçim | Örnek |
|---|---|---|
| Değişken | `kucuk_harf_alt_cizgi` | `ses_yolu`, `kayit_sayisi` |
| Fonksiyon | Fiille başlar | `ses_yukle()`, `tablo_olustur()`, `sessizlik_olc()` |
| Sabit | `BUYUK_HARF_ALT_CIZGI` | `ORNEKLEME_HIZI`, `VERI_KOKU` |
| Sınıf | `BuyukHarfleBirlesik` | `SesVeriKumesi`, `ErkenDurdurma` |
| Dosya ve klasör | `kucuk_harf_alt_cizgi` | `on_isleme.py`, `veri_isleme/` |
| Notebook | `NN_konu.ipynb` | `01_ses_kesif.ipynb` |

**Anlam taşıyan ekler**
- **Doğru/yanlış değerler `_mi` ile biter:** `egitim_mi`, `dosya_var_mi`, `kirpilsin_mi`
- **Sayılar `_sayisi` ile biter:** `kayit_sayisi`, `epoch_sayisi`
- **Listeler ve tablolar çoğul olur:** `etiketler`, `yollar`, `sonuclar`
- **Yollar `_yolu` veya `_klasoru` ile biter:** `protokol_yolu`, `cikti_klasoru`

**Kaçınılacaklar**
- Tek harfli adlar. Sadece kısa döngü sayaçlarında (`i`) ve matematiksel gösterimde (`y` = ses sinyali, `sr` = örnekleme hızı) kullanılabilir.
- Belirsiz adlar: `veri`, `sonuc`, `tmp`, `x2`. Ne olduğunu söyle: `ses_tablosu`, `dev_skorlari`.
- Bir kütüphaneyle aynı adı taşıyan dosya (`logging.py`, `torch.py` gibi).

---

## 3. Sabitler ve sihirli sayılar

- Kodun içinde açıklamasız sayı veya yol bulunmaz. Her biri adı olan bir sabittir:

```python
# Yanlış
y, sr = librosa.load(yol, sr=16000)

# Doğru
ORNEKLEME_HIZI = 16000
y, sr = librosa.load(yol, sr=ORNEKLEME_HIZI)
```

- Sabitler dosyanın başında, import'ların hemen altında tanımlanır.
- **Etiketler** her zaman `deepfake_tespit.ayar` içindeki `ETIKET_GERCEK` ve `ETIKET_SAHTE` sabitleriyle kullanılır; `0` ve `1` elle yazılmaz.
- **Rastgelelik** içeren her işlem `deepfake_tespit.ayar` içindeki `TOHUM` sabitini kullanır (`random_state=TOHUM`).
- **Proje kökü ve veri klasörleri yalnızca `kaynak/deepfake_tespit/ayar.py` içinde tanımlanır.** Script'ler, notebook'lar ve modüller bu yolları oradan import eder:

```python
from deepfake_tespit.ayar import VERI_KOKU, ARA_VERI_KLASORU
```

- Hiçbir dosyada `C:\Users\...` gibi bilgisayara özel bir yol yazılmaz. Proje başka bir bilgisayara taşındığında kod değişmeden çalışır.
- **Yollar** `pathlib.Path` ile tutulur ve `/` operatörüyle birleştirilir: `VERI_KOKU / "asvspoof2019"`.
- Tablolarda saklanan yollar **veri köküne göre göreli** ve `/` ayırıcılı olur (`.as_posix()`).
- Faz 2'den itibaren yollar ve hiperparametreler `ayarlar/` altındaki YAML dosyalarına taşınır; script'lerde sabit olarak kalmaz.

---

## 4. Docstring ve yorumlar

Amaç, kodu okuyan birinin her parçanın ne işe yaradığını hızlıca anlamasıdır. Açıklamalar **ne çok ayrıntılı ne de çok yüzeysel** olur.

### Dosya docstring'i: Dosya başına bir kez
- Docstring **sadece dosyanın en başında, bir kez** kullanılır ve "Bu dosya ne işe yarar?" sorusunu 1–2 cümleyle cevaplar.
- Çalıştırılan dosyalarda (`araclar/`) altına nasıl çalıştırılacağı eklenir.
- Fonksiyon ve sınıfların içinde docstring **kullanılmaz**; onlar yorum satırıyla açıklanır.

```python
"""Ham veri setlerindeki dosya sayılarını beklenen değerlerle karşılaştırır.

Kullanım:
    python araclar/veri_kontrol.py
"""
```

### Fonksiyon ve sınıf açıklamaları
- Her fonksiyonun ve sınıfın **hemen üstünde** 1–2 cümlelik bir yorum bulunur.
- Yorum; fonksiyonun ne yaptığını, ne döndürdüğünü ve varsa şaşırtıcı bir davranışını söyler. Nasıl yaptığını satır satır anlatmaz.
- Üçüncü tekil kişi, geniş zaman kullanılır: "…arar", "…döndürür", "…sayar".

```python
# Klasördeki dosyaları uzantıya göre sayar.
# Klasör hiç yoksa 0 değil None döndürür; böylece "yok" ile "boş" ayırt edilir.
def dosya_say(veri_koku, veri_seti, alt_klasor, uzanti):
```

### Fonksiyon içindeki yorumlar
- **Sadece açık olmayan yerlere** yazılır. Kodun zaten söylediği şey yorumda tekrar edilmez.
- **Tek satır** yeterlidir. İki satırı aşan bir yorum genelde gereksiz ayrıntı içerir.
- Gerekçe kısa söylenir; kod kendini savunmaz. "…böylece şu sağlanır, bu sayede şu önlenir" gibi uzun açıklamalardan kaçınılır.
- **Birinci çoğul şahıs** kullanılır: "…bekliyoruz", "…bakıyoruz".
- Yorum, açıkladığı satırın **üstünde** durur; satır sonuna yorum yazılmaz.

```python
# Gereksiz: Kodun söylediğini tekrar ediyor.
# Sonucu CPU'ya alıp yazdırıyoruz.
print(round(c[0, 0].item(), 4))

# Yerinde: Okuyanın bilemeyeceği bir şeyi söylüyor.
# GPU işlemleri asenkron; hata varsa burada ortaya çıksın diye bitmesini bekliyoruz.
torch.cuda.synchronize()
```

### Dil
- Cümleler büyük harfle başlar ve nokta ile biter.
- Kısaltmalar doğru yazılır, ekleri kesme işaretiyle ayrılır: GPU'nun, cuDNN'i, CSV'ye.
- Kısa olmak özensiz olmak değildir; dil kuralları her yorumda geçerlidir.

---

## 5. Dosya yapısı

Her Python dosyası şu sırayı izler:

1. Dosya docstring'i
2. Import'lar
3. Sabitler
4. Fonksiyonlar ve sınıflar (her birinin üstünde açıklama yorumu)
5. Çalıştırılan dosyalarda `main()` fonksiyonu ve `if __name__ == "__main__":` bloğu

### `main()` ve `if __name__ == "__main__":`
- `araclar/` altındaki **her** script, işini bir `main()` fonksiyonunda yapar ve dosya şu blokla biter:

```python
if __name__ == "__main__":
    main()
```

- Bu blok, `main()`'in sadece dosya doğrudan çalıştırıldığında (`python araclar/dosya.py`) çağrılmasını sağlar. Dosya başka bir yerden import edilirse kod kendiliğinden çalışmaz; içindeki fonksiyonlar tek tek kullanılabilir.
- Dosya seviyesinde, bir fonksiyonun dışında çalışan kod bulunmaz. Sadece import'lar ve sabit tanımları fonksiyon dışında durur.
- `kaynak/` altındaki modüller import edilmek için yazıldığından `main()` içermez.

### Import'lar
Üç grup, aralarında birer boş satır, her grup kendi içinde alfabetik:

```python
from pathlib import Path          # 1. Python'un standart kütüphanesi

import numpy as np                # 2. Dış kütüphaneler
import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE   # 3. Projenin kendi kodu
```

- Proje içi import'lar her zaman tam yolla yazılır: `from deepfake_tespit.veri_isleme.ses.tablo import ...`
- `from x import *` kullanılmaz.
- Grafik çizen dosyalarda `matplotlib.use("Agg")` import'lardan önce çağrılmak zorunda olduğu için, ondan sonra gelen import'lar `# noqa: E402` ile işaretlenir. Kuraldan tek bilinçli sapma budur.
- Yaygın kısaltmalar: `numpy as np`, `pandas as pd`, `matplotlib.pyplot as plt`, `soundfile as sf`.

### Biçim
- Girinti 4 boşluk.
- Satır uzunluğu en fazla 100 karakter.
- Üst seviyedeki fonksiyon ve sınıfların arasında 2 boş satır; bir fonksiyonun içinde mantıksal bölümler arasında 1 boş satır.
- Birden çok satıra yayılan listelerde son öğeden sonra da virgül konur.

---

## 6. Fonksiyonlar

- Her fonksiyon **tek bir iş** yapar. Bir fonksiyonu anlatırken "ve" demek gerekiyorsa ikiye bölünür.
- **`kaynak/` altındaki kod ekrana yazdırmaz, değer döndürür.** Yazdırma işi `araclar/` script'lerinde ve notebook'larda yapılır.
  - Uzun süren bir işin (ör. eğitim döngüsü) ilerlemesi yazılacaksa fonksiyon bir `bildir` parametresi alır. Varsayılanı hiçbir şey yazmaz; script `bildir=print` verir.
- Fonksiyonlar girdilerini değiştirmez. Bir tabloyu değiştirmek gerekiyorsa önce `.copy()` alınır.
- Varsayılan parametre değerleri sabitlerden gelir: `def ses_yukle(yol, ornekleme_hizi=ORNEKLEME_HIZI)`.

---

## 7. Hatalar

- Beklenmedik bir durum sessizce geçiştirilmez. Uygun hata türü, Türkçe ve açıklayıcı bir mesajla fırlatılır:

```python
if tablo["etiket"].isna().any():
    raise ValueError(bolum + " protokolünde bilinmeyen bir etiket var.")
```

- Kullanılan hata türleri: `FileNotFoundError` (dosya/klasör yok), `ValueError` (geçersiz değer), `KeyError` (eksik sütun/anahtar).
- Bir dosya atlanacaksa (okunamayan bir kare gibi) bu sayılır ve sonunda raporlanır.

---

## 8. Ekrana yazdırma

- **f-string kullanılmaz.** Değerler `print()`'e virgülle verilir, ondalıklar `round()` ile yuvarlanır:

```python
# Yanlış
print(f"Toplam VRAM: {vram_gb:.2f} GB")

# Doğru
print("Toplam VRAM (GB):", round(vram_gb, 2))
```

- Metinleri birleştirmek gerektiğinde `+` kullanılır; sayılar önce `str()` ile metne çevrilir.
- Çıktılarda birim belirtilir: `(GB)`, `(saniye)`, `(MB)`.
- Uzun çıktılarda bölüm başlıkları `print("=" * 50)` ile ayrılır.

---

## 9. Notebook'lar

- İlk hücre Markdown'dır: başlık ve notebook'un amacını anlatan 1–2 cümle.
- İkinci hücre hazırlıktır: import'lar, sabitler (`PROJE_KOKU`, `VERI_KOKU`, `TOHUM`) ve veri yükleme.
- Her analiz hücresinden sonra bir **Markdown gözlem hücresi** gelir: Ne görüldüğü 1–3 cümleyle yazılır.
- Notebook'ta ikinci kez kullanılan bir fonksiyon `kaynak/` altına taşınır ve oradan import edilir.
- Commit'ten önce gereksiz büyük çıktılar (çok sayıda ses çalar, uzun tablolar) temizlenir.

---

## 10. Git

- **Her alt adım (X.Y) bittiğinde commit yapılır ve GitHub'a gönderilir.** Örneğin 1.3 bitince bir commit, 1.4 bitince yeni bir commit. Yarım kalmış bir adım commit'lenmez.
- **Commit mesajı** Türkçe, tek satırlık bir özettir. Adım numarası yazılmaz. Ne yapıldığı biraz ayrıntıyla, hangi parçaların eklendiği anlaşılacak kadar anlatılır. Sonuç bildiren edilgen yapı kullanılır:
  - `Veri kontrol script'i, proje yolları için ayar dosyası ve paket kurulumu eklendi`
  - `ASVspoof ve In-the-Wild için metadata tabloları oluşturuldu`
  - `EER ve AUC metrikleri ile testleri eklendi`
- Özet tek satıra sığmayacak kadar çok değişiklik varsa ikinci bir `-m` ile kısa bir açıklama eklenir:

```
git commit -m "Ses ön işleme fonksiyonları eklendi" -m "Yükleme, normalizasyon, sessizlik kırpma ve sabit uzunluğa getirme; çıktı uzunluğu için testler."
```

- Bir adımın içinde sonradan düzeltme gerekirse ne düzeltildiği yazılır: `EER hesabındaki eşik hatası düzeltildi`.
- Değişen dosyalar biliniyorsa `git add .` yerine dosya adlarıyla eklenir. Commit'ten önce `git status` ile listeye bakılır.
- Her adımın sonunda çalıştırılacak komutlar:

```
git status
git add <dosyalar>
git commit -m "Ne yapıldığını anlatan kısa özet"
git push
```

---

## Örnek: Bütün kuralların bir arada uygulandığı dosya

```python
"""Ses kayıtlarının başındaki ve sonundaki sessizlik sürelerini ölçer.

Kullanım:
    python araclar/sessizlik_olc.py
"""

from pathlib import Path

import librosa
import pandas as pd

from deepfake_tespit.ayar import ARA_VERI_KLASORU, ETIKET_SAHTE, TOHUM, VERI_KOKU

TABLO_YOLU = ARA_VERI_KLASORU / "ses" / "asvspoof2019_tablo.csv"
ORNEKLEME_HIZI = 16000
SESSIZLIK_ESIGI_DB = 40
ORNEK_SAYISI = 100


# Bir ses dosyasının baştaki ve sondaki sessizlik sürelerini saniye cinsinden döndürür.
def sessizlik_olc(ses_yolu, esik_db=SESSIZLIK_ESIGI_DB):
    if not Path(ses_yolu).exists():
        raise FileNotFoundError("Ses dosyası bulunamadı: " + str(ses_yolu))

    y, sr = librosa.load(ses_yolu, sr=ORNEKLEME_HIZI)

    # En yüksek noktadan esik_db kadar daha sessiz olan kısımlar sessizlik sayılıyor.
    _, (baslangic, bitis) = librosa.effects.trim(y, top_db=esik_db)

    bas_sessizlik = baslangic / sr
    son_sessizlik = (len(y) - bitis) / sr
    return bas_sessizlik, son_sessizlik


# Tablodan yalnızca sahte etiketli kayıtları içeren bir kopya döndürür.
def sahte_kayitlari_sec(ses_tablosu):
    return ses_tablosu[ses_tablosu["etiket"] == ETIKET_SAHTE].copy()


# Rastgele seçilen sahte kayıtların ortalama baştaki sessizlik süresini yazdırır.
def main():
    ses_tablosu = pd.read_csv(TABLO_YOLU)
    ornekler = sahte_kayitlari_sec(ses_tablosu).sample(ORNEK_SAYISI, random_state=TOHUM)

    bas_sureleri = [sessizlik_olc(VERI_KOKU / yol)[0] for yol in ornekler["yol"]]
    print("Ortalama baştaki sessizlik (saniye):", round(sum(bas_sureleri) / len(bas_sureleri), 3))


if __name__ == "__main__":
    main()
```
