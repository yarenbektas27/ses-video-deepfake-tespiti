"""Video öznitelikleri (şimdilik FFT) üzerinde klasik bir modeli eğitir ve val'de ölçer.

Her veri seti için ayrı model eğitilir (Celeb-DF ve GenVideo). Toplam val metriklerinin yanında
gruplara göre EER ve AUC da kaydedilir (KARARLAR.md 24): alt kümeye göre (Celeb-real, YouTube-real,
her üretici) ve çözünürlüğe göre. Tek sınıflı bir grup öteki sınıfın bütün val videolarıyla
karşılaştırılır.

Kullanım (proje kökünden):
    python araclar/video_klasik_egit.py                                 (yaml'daki model, iki set)
    python araclar/video_klasik_egit.py --model xgboost --veri-seti genvideo
"""

import argparse
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import yaml

from deepfake_tespit.ayar import ISLENMIS_VERI_KLASORU, MODEL_KLASORU, ayar_yukle
from deepfake_tespit.degerlendirme.kayit import (
    METRIK_KLASORU,
    dev_skorlarini_kaydet,
    gunluge_yaz,
    sonuclari_kaydet,
)
from deepfake_tespit.degerlendirme.metrikler import grup_metrikleri, metrikleri_hesapla
from deepfake_tespit.mimariler.klasik import MODEL_ADLARI, model_olustur, skor_hesapla

# Grup metriklerinin hesaplandığı sütunlar
GRUP_SUTUNLARI = ["alt_kume", "cozunurluk"]


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Video öznitelikleriyle klasik bir model "
                                                      "eğitip val'de ölçer.")
    ayristirici.add_argument("--model", choices=MODEL_ADLARI,
                             help="Model adı; verilmezse video_klasik.yaml'daki değer.")
    ayristirici.add_argument("--veri-seti", choices=["celebdf_v2", "genvideo"],
                             help="Yalnızca bu veri seti; verilmezse yaml'daki bütün setler.")
    return ayristirici.parse_args()


# Bir parçanın öznitelik matrisini ve aynı sıradaki video bilgilerini okur.
def parca_oku(oznitelik_klasoru, veri_seti, bolum):
    on_ek = veri_seti + "_" + bolum
    oznitelik_yolu = oznitelik_klasoru / (on_ek + "_X.npy")
    if not oznitelik_yolu.exists():
        raise FileNotFoundError("Öznitelik dosyası bulunamadı: " + str(oznitelik_yolu)
                                + ". Önce araclar/video_oznitelik_cikar.py çalıştırılmalı.")
    bilgi = pd.read_csv(oznitelik_klasoru / (on_ek + "_bilgi.csv"))
    oznitelikler = np.load(oznitelik_yolu)
    if len(bilgi) != len(oznitelikler):
        raise ValueError("Öznitelik ve bilgi dosyalarının satır sayıları farklı: " + on_ek)
    return oznitelikler, bilgi


# Bir veri setinde modeli eğitir, val'de ölçer; modeli, metrikleri, grup metriklerini, val
# skorlarını ve günlük satırını kaydeder.
def veri_setinde_egit(veri_seti, model_adi, parametreler, tur, oznitelik_ayarlari):
    oznitelik_klasoru = ISLENMIS_VERI_KLASORU / "video" / tur
    X_egitim, egitim_bilgisi = parca_oku(oznitelik_klasoru, veri_seti, "train")
    X_val, val_bilgisi = parca_oku(oznitelik_klasoru, veri_seti, "val")
    y_egitim = egitim_bilgisi["etiket"].to_numpy()
    y_val = val_bilgisi["etiket"].to_numpy()
    print(veri_seti, "| model:", model_adi, "| train:", X_egitim.shape, "| val:", X_val.shape)

    model = model_olustur(model_adi, parametreler, y_egitim)
    baslangic = time.time()
    model.fit(X_egitim, y_egitim)
    egitim_suresi = time.time() - baslangic

    val_skorlari = skor_hesapla(model, X_val)
    metrikler = metrikleri_hesapla(y_val, val_skorlari)

    deney_adi = "video_" + tur + "_" + veri_seti + "_" + model_adi
    MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_KLASORU / (deney_adi + ".joblib"))

    grup_satirlari = []
    for sutun in GRUP_SUTUNLARI:
        for satir in grup_metrikleri(y_val, val_skorlari, val_bilgisi[sutun].to_numpy()):
            grup_satirlari.append({"sutun": sutun, **satir})
    gruplar = pd.DataFrame(grup_satirlari)
    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    gruplar.to_csv(METRIK_KLASORU / (deney_adi + "_val_gruplar.csv"), index=False)

    tarih = datetime.now().strftime("%Y-%m-%d %H:%M")
    sonuclari_kaydet(deney_adi, {
        "tarih": tarih,
        "veri_seti": veri_seti,
        "oznitelik": tur,
        "model": model_adi,
        "model_parametreleri": parametreler,
        "egitim_suresi_sn": round(egitim_suresi, 1),
        # Kayıt dosyalarının ortak biçimi "dev_metrikleri"; burada ölçülen küme val.
        "dev_metrikleri": metrikler,
        "oznitelik_ayarlari": oznitelik_ayarlari,
    })
    dev_skorlarini_kaydet(deney_adi, y_val, val_skorlari)
    gunluge_yaz(tarih, "video_" + tur + "_" + veri_seti, model_adi, metrikler, egitim_suresi,
                not_metni="val")

    print("   eğitim süresi (sn):", round(egitim_suresi, 1), "| val EER:",
          str(round(100 * metrikler["eer"], 2)) + "%", "| AUC:", round(metrikler["auc"], 4))
    gosterilen = gruplar[gruplar["sutun"] == "alt_kume"].copy()
    gosterilen["eer"] = (100 * gosterilen["eer"]).round(2)
    gosterilen["auc"] = gosterilen["auc"].round(4)
    print(gosterilen.drop(columns="sutun").to_string(index=False))


# Ayarları okur ve seçilen veri setlerinde modeli eğitir.
def main():
    secenekler = secenekleri_oku()
    ayarlar = ayar_yukle("video_klasik.yaml")
    model_adi = secenekler.model or ayarlar["model"]["ad"]
    parametreler = ayarlar["model"]["parametreler"][model_adi]
    tur = ayarlar["oznitelik"]["tur"]
    veri_setleri = [secenekler.veri_seti] if secenekler.veri_seti else ayarlar["veri_setleri"]

    with open(ISLENMIS_VERI_KLASORU / "video" / tur / "ayarlar.yaml", encoding="utf-8") as dosya:
        oznitelik_ayarlari = yaml.safe_load(dosya)

    for veri_seti in veri_setleri:
        veri_setinde_egit(veri_seti, model_adi, parametreler, tur, oznitelik_ayarlari)


if __name__ == "__main__":
    main()
