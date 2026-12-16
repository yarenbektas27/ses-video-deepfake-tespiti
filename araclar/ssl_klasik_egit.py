"""XLS-R temsilleri üzerinde klasik modeller eğitip In-the-Wild geliştirme yarısında karşılaştırır.

Faz 3B.5. Eğitimde ASVspoof train ile iki bozulmalı kopyası birlikte kullanılır. Karar ölçütü
In-the-Wild geliştirme yarısındaki EER; dev EER yalnızca kontrol için yazılır. Test kümelerine bu
adımda bakılmaz. Her karşılaştırma deney günlüğüne ve tek bir CSV tablosuna yazılır; tablodaki
karşılaştırma sayısı ses_xlsr.yaml'daki sınırı geçemez.

İki aşama:
    katman: dört katman grubunun her biri için lojistik regresyon (4 karşılaştırma)
    model:  seçilen grupta SVM ve XGBoost (2 karşılaştırma; lojistik regresyon 1. aşamadan)

Kullanım (proje kökünden):
    python araclar/ssl_klasik_egit.py --asama katman
    python araclar/ssl_klasik_egit.py --asama model --grup <katman aşamasında seçilen grup>
"""

import argparse
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from deepfake_tespit.ayar import ISLENMIS_VERI_KLASORU, MODEL_KLASORU, TOHUM, ayar_yukle
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU, gunluge_yaz, sonuclari_kaydet
from deepfake_tespit.degerlendirme.metrikler import metrikleri_hesapla
from deepfake_tespit.mimariler.klasik import model_olustur, skor_hesapla

TEMSIL_KLASORU = ISLENMIS_VERI_KLASORU / "ses" / "xlsr"
EGITIM_PARCALARI = ["asvspoof2019_train", "asvspoof2019_train_bozulmali1",
                    "asvspoof2019_train_bozulmali2"]
DEV_PARCASI = "asvspoof2019_dev"
GELISTIRME_PARCASI = "in_the_wild_gelistirme"
KARSILASTIRMA_TABLOSU = METRIK_KLASORU / "ssl_klasik_karsilastirma.csv"
KATMAN_ASAMASI_MODELI = "lojistik_regresyon"
MODEL_ASAMASI_MODELLERI = ["svm", "xgboost"]


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="XLS-R temsilleriyle klasik modeller.")
    ayristirici.add_argument("--asama", choices=["katman", "model"], required=True,
                             help="katman: dört grup, lojistik regresyon; model: seçilen grupta "
                                  "SVM ve XGBoost.")
    ayristirici.add_argument("--grup", default=None,
                             help="model aşamasında kullanılacak katman grubu (ör. orta).")
    return ayristirici.parse_args()


# Temsiller çıkarılırken kullanılan katman gruplarının adlarını, dizideki sırasıyla döndürür.
# Sıra, ssl_oznitelik_cikar.py'nin ayarlar.yaml'a yazdığı sıradır (sort_keys=False ile
# yazılıyor); dosya elle düzenlenip anahtarlar sıralanırsa gruplar karışır.
def grup_adlari():
    with open(TEMSIL_KLASORU / "ayarlar.yaml", encoding="utf-8") as dosya:
        return list(yaml.safe_load(dosya)["temsil"]["katman_gruplari"])


# Bir parçanın yalnızca istenen katman grubunu (kayıt, 1024) float32 olarak ve etiketlerini okur.
# Dosya belleğe eşlenerek açılıyor; böylece diğer grupların değerleri belleğe alınmıyor.
def parca_oku(parca_adi, grup_sirasi):
    temsiller = np.load(TEMSIL_KLASORU / (parca_adi + "_X.npy"), mmap_mode="r")
    etiketler = np.load(TEMSIL_KLASORU / (parca_adi + "_y.npy"))
    return np.asarray(temsiller[:, grup_sirasi], dtype=np.float32), etiketler


# Train ile bozulmalı kopyalarını alt alta birleştirir.
def egitim_verisi_oku(grup_sirasi):
    parcalar = [parca_oku(parca_adi, grup_sirasi) for parca_adi in EGITIM_PARCALARI]
    return (np.concatenate([temsiller for temsiller, _ in parcalar]),
            np.concatenate([etiketler for _, etiketler in parcalar]))


# Eğitim verisinden sınıf oranını koruyarak ornek_sayisi kadar kayıt seçer.
def alt_ornek_sec(temsiller, etiketler, ornek_sayisi):
    if ornek_sayisi >= len(etiketler):
        return temsiller, etiketler
    secilen_temsiller, _, secilen_etiketler, _ = train_test_split(
        temsiller, etiketler, train_size=ornek_sayisi, stratify=etiketler, random_state=TOHUM)
    return secilen_temsiller, secilen_etiketler


# Karşılaştırma tablosunu okur; yoksa boş tablo döndürür.
def tablo_oku():
    if KARSILASTIRMA_TABLOSU.exists():
        return pd.read_csv(KARSILASTIRMA_TABLOSU)
    return pd.DataFrame(columns=["grup", "model", "egitim_ornegi", "dev_eer", "dev_auc",
                                 "gelistirme_eer", "gelistirme_auc", "egitim_suresi_sn"])


# Yeni karşılaştırmaların sınırı aşıp aşmayacağını, eğitime başlamadan önce kontrol eder.
# Aynı grup ve model yeniden çalıştırılırsa yeni karşılaştırma sayılmaz, eski satır güncellenir.
def sinir_kontrol(tablo, yeni_ciftler, sinir):
    eski_ciftler = set(zip(tablo["grup"], tablo["model"]))
    toplam = len(eski_ciftler | set(yeni_ciftler))
    if toplam > sinir:
        raise ValueError("Karşılaştırma sınırı aşılıyor: " + str(toplam) + " > " + str(sinir)
                         + ". Plan, In-the-Wild geliştirme yarısında en fazla " + str(sinir)
                         + " karşılaştırmaya izin veriyor.")


# Bir modeli eğitir; dev ve In-the-Wild geliştirme yarısında ölçer, modeli ve sonuçları kaydeder.
def deney_yap(grup, model_adi, parametreler, egitim, dev, gelistirme):
    model = model_olustur(model_adi, parametreler, egitim[1])
    baslangic = time.time()
    model.fit(*egitim)
    egitim_suresi = time.time() - baslangic

    dev_metrikleri = metrikleri_hesapla(dev[1], skor_hesapla(model, dev[0]))
    gelistirme_metrikleri = metrikleri_hesapla(gelistirme[1], skor_hesapla(model, gelistirme[0]))

    deney_adi = "ses_xlsr_" + grup + "_" + model_adi
    MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_KLASORU / (deney_adi + ".joblib"))
    tarih = datetime.now().strftime("%Y-%m-%d %H:%M")
    sonuclari_kaydet(deney_adi, {
        "tarih": tarih,
        "temsil": "xlsr_" + grup,
        "model": model_adi,
        "model_parametreleri": parametreler,
        "egitim_ornegi": int(len(egitim[1])),
        "egitim_suresi_sn": round(egitim_suresi, 1),
        "dev_metrikleri": dev_metrikleri,
        "in_the_wild_gelistirme_metrikleri": gelistirme_metrikleri,
    })
    gunluge_yaz(tarih, "xlsr_" + grup, model_adi, dev_metrikleri, egitim_suresi,
                not_metni="In-the-Wild geliştirme EER %"
                          + str(round(100 * gelistirme_metrikleri["eer"], 2)))
    return {"grup": grup, "model": model_adi, "egitim_ornegi": len(egitim[1]),
            "dev_eer": dev_metrikleri["eer"], "dev_auc": dev_metrikleri["auc"],
            "gelistirme_eer": gelistirme_metrikleri["eer"],
            "gelistirme_auc": gelistirme_metrikleri["auc"],
            "egitim_suresi_sn": round(egitim_suresi, 1)}


# Yeni sonuçları tabloya ekler; aynı grup ve modelin eski satırı yenisiyle değiştirilir.
def tabloya_ekle(tablo, sonuclar):
    yeni = pd.DataFrame(sonuclar)
    birlesik = pd.concat([tablo, yeni]) if len(tablo) else yeni
    birlesik = birlesik.drop_duplicates(subset=["grup", "model"], keep="last")
    KARSILASTIRMA_TABLOSU.parent.mkdir(parents=True, exist_ok=True)
    birlesik.to_csv(KARSILASTIRMA_TABLOSU, index=False)
    return birlesik


# Tabloyu In-the-Wild geliştirme EER'ına göre sıralayıp okunur biçimde yazdırır.
def tablo_yazdir(tablo):
    gosterim = tablo.sort_values("gelistirme_eer").copy()
    for sutun in ["dev_eer", "gelistirme_eer"]:
        gosterim[sutun] = (100 * gosterim[sutun]).round(2)
    for sutun in ["dev_auc", "gelistirme_auc"]:
        gosterim[sutun] = gosterim[sutun].round(3)
    print(gosterim.to_string(index=False))
    print("Karşılaştırma sayısı:", len(tablo))


# Seçilen aşamanın modellerini eğitir, sonuçları tabloya yazar ve en iyisini söyler.
def main():
    secenekler = secenekleri_oku()
    klasik_ayarlari = ayar_yukle("ses_xlsr.yaml")["klasik"]
    model_parametreleri = ayar_yukle("ses_klasik.yaml")["model"]["parametreler"]
    gruplar = grup_adlari()

    if secenekler.asama == "katman":
        isler = [(grup, KATMAN_ASAMASI_MODELI) for grup in gruplar]
    else:
        if secenekler.grup not in gruplar:
            raise ValueError("--grup şunlardan biri olmalı: " + str(gruplar))
        isler = [(secenekler.grup, model_adi) for model_adi in MODEL_ASAMASI_MODELLERI]

    tablo = tablo_oku()
    sinir_kontrol(tablo, isler, klasik_ayarlari["karsilastirma_siniri"])

    sonuclar = []
    for grup, model_adi in isler:
        grup_sirasi = gruplar.index(grup)
        egitim = egitim_verisi_oku(grup_sirasi)
        if model_adi == "svm":
            egitim = alt_ornek_sec(*egitim, klasik_ayarlari["svm_ornek_sayisi"])
        dev = parca_oku(DEV_PARCASI, grup_sirasi)
        gelistirme = parca_oku(GELISTIRME_PARCASI, grup_sirasi)
        print("Grup:", grup, "| model:", model_adi, "| eğitim:", egitim[0].shape,
              "| dev:", dev[0].shape, "| In-the-Wild geliştirme:", gelistirme[0].shape)

        sonuc = deney_yap(grup, model_adi, model_parametreleri[model_adi], egitim, dev,
                          gelistirme)
        sonuclar.append(sonuc)
        print("  dev EER: %" + str(round(100 * sonuc["dev_eer"], 2)),
              "| In-the-Wild geliştirme EER: %" + str(round(100 * sonuc["gelistirme_eer"], 2)),
              "| AUC:", round(sonuc["gelistirme_auc"], 3),
              "| süre (sn):", sonuc["egitim_suresi_sn"])

    tablo = tabloya_ekle(tablo, sonuclar)
    print()
    tablo_yazdir(tablo)
    en_iyi = tablo.sort_values("gelistirme_eer").iloc[0]
    print("In-the-Wild geliştirme yarısında en iyi:", en_iyi["grup"], "+", en_iyi["model"])


if __name__ == "__main__":
    main()
