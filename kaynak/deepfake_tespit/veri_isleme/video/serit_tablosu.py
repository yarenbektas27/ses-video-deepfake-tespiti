"""Kare ya da yüz şeridi çıkarılmış videoların tablosunu ve şeritlerinin yollarını verir.

Video tabloları (video_hazirla.py), bölme listesi (video_bol.py) ve şerit durum tabloları
(kare_cikar.py, yuz_cikar.py) birleştirilir; yalnızca şeridi olan ("tamam") videolar kalır.
Ayrı işlenen veri setlerinin (gerçek dünya kümesi, MSR-VTT ve Kinetics) ortak bölme listesinde
yeri yok; bölümleri kendi tablolarında (gerçek dünya test, MSR-VTT val, Kinetics train ve val).
Tabloları ve durum tabloları da ayrı (gercek_dunya_kontrol.py ve video_hazirla.py --veri-seti;
şeritler --veri-seti ile).
"""

import pandas as pd

from deepfake_tespit.ayar import ARA_VERI_KLASORU, BOLUM_KLASORU, ISLENMIS_VERI_KLASORU
from deepfake_tespit.veri_isleme.video.gercek_dunya import VERI_SETI as GERCEK_DUNYA
from deepfake_tespit.veri_isleme.video.kareler import durum_tablosu_adi
from deepfake_tespit.veri_isleme.video.tablo import KINETICS, MSRVTT

TABLO_KLASORU = ARA_VERI_KLASORU / "video"
SERIT_KLASORLERI = {"kare": ISLENMIS_VERI_KLASORU / "video" / "kareler",
                    "yuz": ISLENMIS_VERI_KLASORU / "video" / "yuzler"}
# Her kaynağın durum tablosunun adı: kare_bilgileri.csv ve yuz_bilgileri.csv; ayrı işlenen veri
# setinde kare_bilgileri_<veri seti>.csv (kareler.durum_tablosu_adi).
DURUM_TABLOLARI = {"kare": "kare_bilgileri", "yuz": "yuz_bilgileri"}
VIDEO_VERI_SETLERI = ["celebdf_v2", "genvideo"]
# Tabloları, durum tabloları ve şeritleri yalnızca --veri-seti ile, ötekilerden ayrı işlenen veri
# setleri.
AYRI_VERI_SETLERI = [GERCEK_DUNYA, MSRVTT, KINETICS]
ANAHTAR = ["dosya_id", "veri_seti"]


# Şeridi olan videoların tablosunu döndürür (tablo sütunları, bölüm ve çözünürlük). veri_seti
# ayrı işlenen bir veri setiyse (AYRI_VERI_SETLERI) o kümenin ayrı tabloları okunur.
def seritli_videolar(kaynak, veri_seti=None, tablo_klasoru=TABLO_KLASORU,
                     bolum_klasoru=BOLUM_KLASORU):
    if veri_seti in AYRI_VERI_SETLERI:
        videolar = pd.read_csv(tablo_klasoru / (veri_seti + "_tablo.csv"),
                               dtype={"dosya_id": str})
        durum_adi = durum_tablosu_adi(DURUM_TABLOLARI[kaynak], veri_seti)
    else:
        videolar = pd.concat([pd.read_csv(tablo_klasoru / (ad + "_tablo.csv"),
                                          dtype={"dosya_id": str})
                              for ad in VIDEO_VERI_SETLERI], ignore_index=True)
        # Tablodaki "bolum" resmi bölüm (train havuzu ya da test); asıl bölüm bölme listesinde.
        videolar = videolar.drop(columns="bolum")
        bolumler = pd.read_csv(bolum_klasoru / "video_bolumleri.csv",
                               dtype={"dosya_id": str})[ANAHTAR + ["bolum"]]
        videolar = videolar.merge(bolumler, on=ANAHTAR)
        durum_adi = durum_tablosu_adi(DURUM_TABLOLARI[kaynak])
    durumlar = pd.read_csv(tablo_klasoru / durum_adi, dtype={"dosya_id": str})
    videolar = videolar.merge(durumlar[ANAHTAR + ["durum"]], on=ANAHTAR)
    videolar["cozunurluk"] = (videolar["genislik"].astype(str) + "x"
                              + videolar["yukseklik"].astype(str))
    return videolar[videolar["durum"] == "tamam"].reset_index(drop=True)


# Videoların şerit dosyalarının yollarını tablodaki sırayla döndürür.
def serit_yollari(videolar, kaynak):
    return [SERIT_KLASORLERI[kaynak] / veri_seti / (dosya_id + ".jpg")
            for dosya_id, veri_seti in zip(videolar["dosya_id"], videolar["veri_seti"])]
