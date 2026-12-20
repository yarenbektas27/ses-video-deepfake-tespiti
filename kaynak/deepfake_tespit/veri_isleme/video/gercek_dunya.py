"""Gerçek dünya test kümesinin tablosunu okur ve denetler (belgeler/GERCEK_DUNYA_KUMESI.md).

Tablo elle (VS Code ya da Excel ile) doldurulduğu için hatalara açık: ayırıcı virgül de olabilir
noktalı virgül de, Excel dosyanın başına görünmez bir işaret (BOM) ekleyebilir, bir sütun boş
kalabilir. Videolar da tarayıcıdan kaydedilirken yanlış uzantı alabiliyor (WebM'e .mp4) ya da
video yerine sayfanın kendisi (HTML) kaydedilebiliyor. Buradaki fonksiyonlar bunları bulur;
hatalar kümenin kapatılmasını engeller, uyarılar engellemez.
"""

import io
import re

import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE

SUTUNLAR = ["dosya_id", "etiket", "sahte_turu", "uretici", "icerik", "platform",
            "kaynak_adresi", "yayin_tarihi", "etiket_gerekcesi", "kanit_adresi", "filigran",
            "not", "eklenme_tarihi"]
ICERIK_TURLERI = ["konusan_kisi", "insan", "sokak", "doga", "hayvan", "cizgi", "diger"]
SAHTE_TURLERI = ["uretilmis", "yuz"]
GERCEK_TURU = "gercek"
DOSYA_ID_KALIBI = re.compile(r"^gd_\d{3}$")
TARIH_KALIBI = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Dosyanın ilk baytlarından anlaşılan biçim ve o biçime uyan uzantılar.
UZANTILAR = {"mp4": {".mp4", ".m4v", ".mov"}, "webm": {".webm", ".mkv"}}
EBML_IMZASI = b"\x1a\x45\xdf\xa3"
BASLIK_BAYT_SAYISI = 16


# Tabloyu okur: ayırıcıyı (virgül ya da noktalı virgül) başlık satırından anlar, BOM'u atar.
# Bütün değerler metin olarak okunur, baştaki ve sondaki boşluklar silinir; boş hücre "".
def tablo_oku(yol):
    metin = yol.read_text(encoding="utf-8-sig")
    baslik = metin.splitlines()[0] if metin.strip() else ""
    ayirici = ";" if baslik.count(";") > baslik.count(",") else ","
    tablo = pd.read_csv(io.StringIO(metin), sep=ayirici, dtype=str, keep_default_na=False)
    tablo.columns = [sutun.strip() for sutun in tablo.columns]
    return tablo.apply(lambda sutun: sutun.str.strip())


# Bir adres hücresinin http(s) ile başlayıp başlamadığını döndürür.
def adres_mi(deger):
    return deger.startswith("http://") or deger.startswith("https://")


# Tek bir satırı denetler; satırdaki hataların listesini döndürür.
def satiri_denetle(satir):
    hatalar = []
    if not DOSYA_ID_KALIBI.match(satir["dosya_id"]):
        hatalar.append("dosya_id 'gd_' ve üç basamaklı bir sayı olmalı (ör. gd_001)")
    if satir["etiket"] not in (str(ETIKET_GERCEK), str(ETIKET_SAHTE)):
        hatalar.append("etiket 0 (gerçek) ya da 1 (sahte) olmalı")
    elif satir["etiket"] == str(ETIKET_GERCEK):
        if satir["sahte_turu"] != GERCEK_TURU:
            hatalar.append("gerçek videoda sahte_turu 'gercek' olmalı")
        if satir["uretici"]:
            hatalar.append("gerçek videoda uretici boş olmalı")
    else:
        if satir["sahte_turu"] not in SAHTE_TURLERI:
            hatalar.append("sahte videoda sahte_turu 'uretilmis' ya da 'yuz' olmalı")
        if not satir["uretici"]:
            hatalar.append("sahte videoda uretici dolu olmalı (bilinmiyorsa 'bilinmiyor')")
    if satir["icerik"] not in ICERIK_TURLERI:
        hatalar.append("icerik şunlardan biri olmalı: " + ", ".join(ICERIK_TURLERI))
    for sutun in ["kaynak_adresi", "kanit_adresi"]:
        if not adres_mi(satir[sutun]):
            hatalar.append(sutun + " http:// ya da https:// ile başlayan bir adres olmalı")
    for sutun in ["platform", "etiket_gerekcesi", "filigran"]:
        if not satir[sutun]:
            hatalar.append(sutun + " boş olamaz (filigran yoksa 'yok')")
    if satir["yayin_tarihi"] and not TARIH_KALIBI.match(satir["yayin_tarihi"]):
        hatalar.append("yayin_tarihi boş ya da YYYY-AA-GG olmalı")
    if not TARIH_KALIBI.match(satir["eklenme_tarihi"]):
        hatalar.append("eklenme_tarihi YYYY-AA-GG olmalı")
    return hatalar


# Tablonun tamamını denetler; (hatalar, uyarılar) döndürür, her biri (dosya_id, mesaj) listesi.
# Eksik sütun, tekrarlanan dosya_id ve satır hataları hatadır; numaradaki boşluklar uyarıdır.
def tabloyu_denetle(tablo):
    eksik = [sutun for sutun in SUTUNLAR if sutun not in tablo.columns]
    if eksik:
        return [("tablo", "eksik sütunlar: " + ", ".join(eksik))], []
    hatalar = []
    uyarilar = []
    fazla = [sutun for sutun in tablo.columns if sutun not in SUTUNLAR]
    if fazla:
        uyarilar.append(("tablo", "tanınmayan sütunlar: " + ", ".join(fazla)))
    for dosya_id in tablo.loc[tablo["dosya_id"].duplicated(), "dosya_id"].unique():
        hatalar.append((dosya_id, "bu dosya_id birden fazla satırda var"))
    for _, satir in tablo.iterrows():
        hatalar += [(satir["dosya_id"], mesaj) for mesaj in satiri_denetle(satir)]
    numaralar = sorted(int(dosya_id[3:]) for dosya_id in tablo["dosya_id"]
                       if DOSYA_ID_KALIBI.match(dosya_id))
    if numaralar:
        bosluklar = sorted(set(range(1, numaralar[-1] + 1)) - set(numaralar))
        if bosluklar:
            uyarilar.append(("tablo", "atlanan numaralar: "
                             + ", ".join("gd_" + str(numara).zfill(3) for numara in bosluklar)))
    return hatalar, uyarilar


# Dosyanın ilk baytlarından biçimini döndürür: "mp4", "webm", "html" ya da "bilinmiyor".
def dosya_bicimi(yol):
    with open(yol, "rb") as dosya:
        bas = dosya.read(BASLIK_BAYT_SAYISI)
    if bas[4:8] == b"ftyp":
        return "mp4"
    if bas.startswith(EBML_IMZASI):
        return "webm"
    if bas.lstrip().lower().startswith((b"<!doctype", b"<html")):
        return "html"
    return "bilinmiyor"


# Klasördeki dosyaları tabloyla karşılaştırır; (hatalar, eşleşen yollar) döndürür. Eşleşen yollar
# dosya_id -> yol sözlüğü; yalnızca bir tane, biçimi uzantısına uyan video dosyası olanlar.
def dosyalari_denetle(tablo, klasor):
    hatalar = []
    dosyalar = {}
    for yol in sorted(klasor.iterdir()) if klasor.exists() else []:
        if yol.is_dir():
            hatalar.append((yol.name, "klasörde bir alt klasör var (sayfa mı kaydedildi?); "
                                      "silinmeli"))
        elif not DOSYA_ID_KALIBI.match(yol.stem) or yol.stem not in set(tablo["dosya_id"]):
            hatalar.append((yol.name, "tabloda karşılığı olmayan dosya"))
        else:
            dosyalar.setdefault(yol.stem, []).append(yol)
    eslesenler = {}
    for dosya_id in tablo["dosya_id"]:
        yollar = dosyalar.get(dosya_id, [])
        if not yollar:
            hatalar.append((dosya_id, "klasörde dosyası yok"))
            continue
        if len(yollar) > 1:
            hatalar.append((dosya_id, "birden fazla dosyası var: "
                            + ", ".join(yol.name for yol in yollar)))
            continue
        yol = yollar[0]
        bicim = dosya_bicimi(yol)
        if bicim == "html":
            hatalar.append((dosya_id, "dosya video değil, kaydedilmiş bir web sayfası"))
        elif bicim == "bilinmiyor":
            hatalar.append((dosya_id, "dosyanın biçimi tanınmadı"))
        elif yol.suffix.lower() not in UZANTILAR[bicim]:
            hatalar.append((dosya_id, "dosya " + bicim + " ama uzantısı " + yol.suffix
                            + "; uzantı ." + bicim + " olmalı"))
        else:
            eslesenler[dosya_id] = yol
    return hatalar, eslesenler
