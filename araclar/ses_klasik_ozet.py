"""Klasik ses deneylerinin dev sonuçlarını tek bir tabloda toplar ve ROC eğrilerini çizer.

Kullanım (proje kökünden):
    python araclar/ses_klasik_ozet.py
"""

import numpy as np
import pandas as pd
import yaml

from deepfake_tespit.ayar import ISLENMIS_VERI_KLASORU, RAPOR_KLASORU
from deepfake_tespit.degerlendirme.grafikler import roc_egrileri_ciz

METRIK_KLASORU = RAPOR_KLASORU / "metrikler"
GRAFIK_KLASORU = RAPOR_KLASORU / "grafikler"
TABLO_DOSYASI = METRIK_KLASORU / "ses_klasik_ozet.csv"
MODELLER = ("lojistik_regresyon", "svm", "random_forest", "xgboost")

# (dosya adı, başlık, [(eğri adı, öznitelik klasörü, model)]). Eksik deneyler atlanır.
GRAFIKLER = [
    ("ses_klasik_roc_lfcc.png", "LFCC ile dört model (dev)",
     [(model, "lfcc", model) for model in MODELLER]),
    ("ses_klasik_roc_mfcc.png", "MFCC ile dört model (dev)",
     [(model, "mfcc", model) for model in MODELLER]),
    ("ses_klasik_roc_oznitelik.png", "LFCC ve MFCC, SVM (dev)",
     [("LFCC", "lfcc", "svm"), ("MFCC", "mfcc", "svm")]),
    ("ses_klasik_roc_sessizlik.png", "Sessizlik kırpma açık ve kapalı, LFCC + SVM (dev)",
     [("kırpma açık", "lfcc", "svm"), ("kırpma kapalı", "lfcc_sessizlik_kapali", "svm")]),
]


# raporlar/metrikler/ altındaki bütün ses deneylerinin metrik dosyalarını okuyup tablo yapar.
def ozet_tablosu_olustur():
    satirlar = []
    for yol in sorted(METRIK_KLASORU.glob("ses_*.yaml")):
        # Kısa denemeler özet tabloya alınmaz.
        if yol.stem.endswith("_deneme"):
            continue
        with open(yol, encoding="utf-8") as dosya:
            kayit = yaml.safe_load(dosya)
        metrikler = kayit["dev_metrikleri"]
        satirlar.append({
            "oznitelik": kayit["oznitelik_klasoru"],
            "model": kayit["model"],
            "dev_eer_yuzde": round(100 * metrikler["eer"], 2),
            "dev_auc": round(metrikler["auc"], 4),
            "dengeli_dogruluk": round(metrikler["dengeli_dogruluk"], 4),
            "egitim_suresi_sn": kayit["egitim_suresi_sn"],
        })
    if not satirlar:
        raise FileNotFoundError("Metrik dosyası bulunamadı: " + str(METRIK_KLASORU)
                                + ". Önce araclar/egit.py çalıştırılmalı.")
    return pd.DataFrame(satirlar).sort_values("dev_eer_yuzde").reset_index(drop=True)


# Tabloyu terminalde okunabilir bir markdown tablosu olarak yazar.
def tabloyu_yaz(tablo):
    sutunlar = list(tablo.columns)
    print("| " + " | ".join(sutunlar) + " |")
    print("|" + "---|" * len(sutunlar))
    for _, satir in tablo.iterrows():
        print("| " + " | ".join(str(satir[sutun]) for sutun in sutunlar) + " |")


# Bir deneyin dev etiketlerini ve kaydedilmiş dev skorlarını okur; deney yoksa None döndürür.
# Etiketler skorların yanına kaydedildiyse oradan, eski deneylerde öznitelik klasöründen okunur.
def deney_skorlarini_oku(klasor, model):
    on_ek = "ses_" + klasor + "_" + model
    skor_yolu = METRIK_KLASORU / (on_ek + "_dev_skorlar.npy")
    etiket_yolu = METRIK_KLASORU / (on_ek + "_dev_etiketler.npy")
    if not etiket_yolu.exists():
        etiket_yolu = ISLENMIS_VERI_KLASORU / "ses" / klasor / "asvspoof2019_dev_y.npy"
    if not skor_yolu.exists() or not etiket_yolu.exists():
        return None
    return np.load(etiket_yolu), np.load(skor_yolu)


# Tabloyu kaydeder, ekrana yazar ve GRAFIKLER listesindeki ROC grafiklerini çizer.
def main():
    tablo = ozet_tablosu_olustur()
    tablo.to_csv(TABLO_DOSYASI, index=False)
    tabloyu_yaz(tablo)
    print("Tablo kaydedildi:", TABLO_DOSYASI)

    for dosya_adi, baslik, deneyler in GRAFIKLER:
        egriler = []
        for ad, klasor, model in deneyler:
            okunan = deney_skorlarini_oku(klasor, model)
            if okunan is None:
                print("Atlandı (deney bulunamadı):", klasor, model)
                continue
            egriler.append((ad, okunan[0], okunan[1]))
        if egriler:
            roc_egrileri_ciz(egriler, baslik, GRAFIK_KLASORU / dosya_adi)
            print("Grafik kaydedildi:", GRAFIK_KLASORU / dosya_adi)


if __name__ == "__main__":
    main()
