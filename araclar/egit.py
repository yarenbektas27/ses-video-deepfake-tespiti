"""Klasik bir modeli ASVspoof train kümesinde eğitir, dev kümesinde ölçer ve sonuçları kaydeder.

Kullanım (proje kökünden):
    python araclar/egit.py                    (ses_klasik.yaml'daki öznitelik ve model)
    python araclar/egit.py --tur mfcc --model xgboost
    python araclar/egit.py --tur lfcc --model svm --klasor lfcc_sessizlik_kapali
"""

import argparse
import time
from datetime import datetime

import joblib
import numpy as np
import yaml

from deepfake_tespit.ayar import (
    ISLENMIS_VERI_KLASORU,
    MODEL_KLASORU,
    RAPOR_KLASORU,
    ayar_yukle,
)
from deepfake_tespit.degerlendirme.metrikler import metrikleri_hesapla
from deepfake_tespit.mimariler.klasik import MODEL_ADLARI, model_olustur, skor_hesapla

VERI_SETI = "asvspoof2019"
METRIK_KLASORU = RAPOR_KLASORU / "metrikler"
DENEY_GUNLUGU = RAPOR_KLASORU / "deney_gunlugu.md"
GUNLUK_BASLIGI = (
    "# Deney günlüğü\n\n"
    "| Tarih | Öznitelik | Model | Dev EER | Dev AUC | Eğitim süresi (sn) |\n"
    "|---|---|---|---|---|---|\n"
)


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayrastirici = argparse.ArgumentParser(description="Klasik bir modeli eğitip dev'de ölçer.")
    ayrastirici.add_argument("--tur", choices=["mfcc", "lfcc"],
                             help="Öznitelik türü; verilmezse ses_klasik.yaml'daki değer.")
    ayrastirici.add_argument("--model", choices=MODEL_ADLARI,
                             help="Model adı; verilmezse ses_klasik.yaml'daki değer.")
    ayrastirici.add_argument("--klasor",
                             help="veri/islenmis/ses/ altındaki öznitelik klasörü; "
                                  "verilmezse öznitelik türünün adı.")
    return ayrastirici.parse_args()


# Bir bölümün öznitelik matrisini ve etiketlerini okur.
def bolum_oku(oznitelik_klasoru, bolum):
    on_ek = VERI_SETI + "_" + bolum
    oznitelik_yolu = oznitelik_klasoru / (on_ek + "_X.npy")
    if not oznitelik_yolu.exists():
        raise FileNotFoundError("Öznitelik dosyası bulunamadı: " + str(oznitelik_yolu)
                                + ". Önce araclar/oznitelik_cikar.py çalıştırılmalı.")
    X = np.load(oznitelik_yolu)
    y = np.load(oznitelik_klasoru / (on_ek + "_y.npy"))
    return X, y


# Metrikleri, kullanılan ayarları ve dev skorlarını raporlar/metrikler/ altına kaydeder.
def sonuclari_kaydet(deney_adi, kayit):
    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    with open(METRIK_KLASORU / (deney_adi + ".yaml"), "w", encoding="utf-8") as dosya:
        yaml.safe_dump(kayit, dosya, allow_unicode=True, sort_keys=False)


# Deney günlüğüne bir satır ekler; dosya yoksa önce başlığını yazar.
def gunluge_yaz(tarih, klasor, model_adi, metrikler, egitim_suresi):
    if not DENEY_GUNLUGU.exists() or DENEY_GUNLUGU.stat().st_size == 0:
        DENEY_GUNLUGU.write_text(GUNLUK_BASLIGI, encoding="utf-8")

    satir = ("| " + tarih + " | " + klasor + " | " + model_adi
             + " | " + str(round(100 * metrikler["eer"], 2)) + "%"
             + " | " + str(round(metrikler["auc"], 4))
             + " | " + str(round(egitim_suresi, 1)) + " |\n")
    with open(DENEY_GUNLUGU, "a", encoding="utf-8") as dosya:
        dosya.write(satir)


# Ayarları okur, modeli train'de eğitir, dev'de ölçer; modeli, metrikleri ve günlüğü kaydeder.
def main():
    secenekler = secenekleri_oku()
    ayarlar = ayar_yukle("ses_klasik.yaml")
    tur = secenekler.tur or ayarlar["oznitelik"]["tur"]
    model_adi = secenekler.model or ayarlar["model"]["ad"]
    klasor = secenekler.klasor or tur
    parametreler = ayarlar["model"]["parametreler"][model_adi]

    oznitelik_klasoru = ISLENMIS_VERI_KLASORU / "ses" / klasor
    X_egitim, y_egitim = bolum_oku(oznitelik_klasoru, "train")
    X_dev, y_dev = bolum_oku(oznitelik_klasoru, "dev")
    print("Öznitelik:", klasor, "| model:", model_adi,
          "| train:", X_egitim.shape, "| dev:", X_dev.shape)

    model = model_olustur(model_adi, parametreler, y_egitim)
    baslangic = time.time()
    model.fit(X_egitim, y_egitim)
    egitim_suresi = time.time() - baslangic

    dev_skorlari = skor_hesapla(model, X_dev)
    metrikler = metrikleri_hesapla(y_dev, dev_skorlari)

    deney_adi = "ses_" + klasor + "_" + model_adi
    MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_KLASORU / (deney_adi + ".joblib"))

    # Hangi öznitelik ayarlarıyla çalışıldığı, öznitelik klasöründeki ayarlar.yaml'dan alınır.
    with open(oznitelik_klasoru / "ayarlar.yaml", encoding="utf-8") as dosya:
        oznitelik_ayarlari = yaml.safe_load(dosya)

    tarih = datetime.now().strftime("%Y-%m-%d %H:%M")
    sonuclari_kaydet(deney_adi, {
        "tarih": tarih,
        "oznitelik_klasoru": klasor,
        "model": model_adi,
        "model_parametreleri": parametreler,
        "egitim_suresi_sn": round(egitim_suresi, 1),
        "dev_metrikleri": metrikler,
        "oznitelik_ayarlari": oznitelik_ayarlari,
    })
    # ROC eğrileri 2.7'de bu skorlardan çizilecek.
    np.save(METRIK_KLASORU / (deney_adi + "_dev_skorlar.npy"), dev_skorlari)
    gunluge_yaz(tarih, klasor, model_adi, metrikler, egitim_suresi)

    print("Eğitim süresi (sn):", round(egitim_suresi, 1))
    print("Dev EER:", str(round(100 * metrikler["eer"], 2)) + "%",
          "| AUC:", round(metrikler["auc"], 4),
          "| dengeli doğruluk:", round(metrikler["dengeli_dogruluk"], 4))
    print("Model ve metrikler kaydedildi:", deney_adi)


if __name__ == "__main__":
    main()
