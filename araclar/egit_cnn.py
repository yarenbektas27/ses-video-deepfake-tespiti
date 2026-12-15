"""Ses CNN'ini ASVspoof train kümesinde eğitir, her epoch dev'de ölçer ve en iyi modeli kaydeder.

Kullanım (proje kökünden):
    python araclar/egit_cnn.py --sinir 2000 --epoch 2     (süre ölçmek için kısa deneme)
    python araclar/egit_cnn.py                             (tam eğitim, sessizlik kırpma açık)
    python araclar/egit_cnn.py --sessizlik-kapali          (sessizlik deneyi)
    python araclar/egit_cnn.py --bozulmali                 (gürültü, yankı, bant sınırlaması)
"""

import argparse
import time
from datetime import datetime

import pandas as pd
from torch.utils.data import DataLoader

from deepfake_tespit.ayar import MODEL_KLASORU, TOHUM, ayar_yukle
from deepfake_tespit.degerlendirme.kayit import (
    METRIK_KLASORU,
    dev_skorlarini_kaydet,
    gunluge_yaz,
    sonuclari_kaydet,
)
from deepfake_tespit.egitim.egitici import cihaz_sec, egit
from deepfake_tespit.mimariler.ses_cnn import model_olustur, parametre_sayisi
from deepfake_tespit.veri_isleme.ses.veri_kumesi import SesVeriKumesi, tablo_oku
from deepfake_tespit.yardimci.tohum import tohum_sabitle

VERI_SETI = "asvspoof2019"
# Değerlendirmede gradyan tutulmadığı için daha büyük batch sığıyor.
DEGERLENDIRME_BATCH_CARPANI = 2


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayrastirici = argparse.ArgumentParser(description="Ses CNN'ini eğitir.")
    ayrastirici.add_argument("--sessizlik-kapali", action="store_true",
                             help="Sessizlik kırpmayı yalnızca bu eğitim için kapatır.")
    ayrastirici.add_argument("--bozulmali", action="store_true",
                             help="Eğitim kayıtlarına ses_cnn.yaml'daki bozulmaları uygular.")
    ayrastirici.add_argument("--sinir", type=int,
                             help="Train ve dev'den rastgele N kayıt alır (kısa deneme için).")
    ayrastirici.add_argument("--epoch", type=int,
                             help="Epoch sayısı; verilmezse ses_cnn.yaml'daki değer.")
    return ayrastirici.parse_args()


# Bir bölümün tablosunu okur; sınır verilirse sınıf oranını koruyarak rastgele alt küme alır.
def bolum_tablosu(bolum, sinir):
    tablo = tablo_oku(VERI_SETI, bolum)
    if sinir and sinir < len(tablo):
        oran = sinir / len(tablo)
        parcalar = [grup.sample(frac=oran, random_state=TOHUM)
                    for _, grup in tablo.groupby("etiket")]
        tablo = pd.concat(parcalar).reset_index(drop=True)
    return tablo


# Veri kümesinden DataLoader kurar. İşçiler her epoch yeniden açılmasın diye kalıcı tutulur;
# Windows'ta işçilerin açılması birkaç saniye sürüyor.
def yukleyici_olustur(veri_kumesi, batch, karistir, is_sayisi, cihaz):
    return DataLoader(veri_kumesi, batch_size=batch, shuffle=karistir, num_workers=is_sayisi,
                      persistent_workers=is_sayisi > 0, pin_memory=cihaz.type == "cuda")


# Ayarları okur, modeli eğitir; en iyi modeli, metrikleri, epoch günlüğünü ve skorları kaydeder.
def main():
    secenekler = secenekleri_oku()
    on_isleme_ayarlari = ayar_yukle("ses_veri.yaml")["on_isleme"]
    cnn_ayarlari = ayar_yukle("ses_cnn.yaml")
    egitim_ayarlari = cnn_ayarlari["egitim"]
    if secenekler.epoch:
        egitim_ayarlari["epoch_sayisi"] = secenekler.epoch

    oznitelik = "log_spektrogram"
    if secenekler.sessizlik_kapali:
        on_isleme_ayarlari["sessizlik_kirp"] = False
        oznitelik = oznitelik + "_sessizlik_kapali"
    bozulma_ayarlari = cnn_ayarlari["bozulma"]
    if secenekler.bozulmali:
        bozulma_ayarlari["acik"] = True
        oznitelik = oznitelik + "_bozulmali"
    deney_adi = "ses_" + oznitelik + "_cnn" + ("_deneme" if secenekler.sinir else "")

    tohum_sabitle()
    cihaz = cihaz_sec()
    egitim_tablosu = bolum_tablosu("train", secenekler.sinir)
    dev_tablosu = bolum_tablosu("dev", secenekler.sinir)

    batch = egitim_ayarlari["batch"]
    is_sayisi = egitim_ayarlari["is_sayisi"]
    egitim_yukleyici = yukleyici_olustur(
        SesVeriKumesi(egitim_tablosu, on_isleme_ayarlari, egitim_mi=True,
                      bozulma_ayarlari=bozulma_ayarlari),
        batch, True, is_sayisi, cihaz)
    dev_yukleyici = yukleyici_olustur(
        SesVeriKumesi(dev_tablosu, on_isleme_ayarlari, egitim_mi=False),
        batch * DEGERLENDIRME_BATCH_CARPANI, False, is_sayisi, cihaz)

    model = model_olustur(cnn_ayarlari["model"])
    print("Deney:", deney_adi, "| cihaz:", cihaz, "| parametre:", parametre_sayisi(model))
    print("Train:", len(egitim_tablosu), "kayıt | dev:", len(dev_tablosu), "kayıt")

    baslangic = time.time()
    en_iyi = egit(
        model, egitim_yukleyici, dev_yukleyici, egitim_tablosu["etiket"], egitim_ayarlari,
        cihaz,
        kayit_yolu=MODEL_KLASORU / (deney_adi + ".pt"),
        gunluk_yolu=METRIK_KLASORU / (deney_adi + "_epochlar.csv"),
        ek_bilgi={"model_ayarlari": cnn_ayarlari["model"],
                  "on_isleme_ayarlari": on_isleme_ayarlari},
        bildir=print,
    )
    egitim_suresi = time.time() - baslangic

    tarih = datetime.now().strftime("%Y-%m-%d %H:%M")
    sonuclari_kaydet(deney_adi, {
        "tarih": tarih,
        "oznitelik_klasoru": oznitelik,
        "model": "cnn",
        "model_parametreleri": {"model": cnn_ayarlari["model"], "egitim": egitim_ayarlari},
        "en_iyi_epoch": en_iyi["epoch"],
        "egitim_suresi_sn": round(egitim_suresi, 1),
        "dev_metrikleri": en_iyi["metrikler"],
        "oznitelik_ayarlari": {"on_isleme": on_isleme_ayarlari, "bozulma": bozulma_ayarlari},
    })
    dev_skorlarini_kaydet(deney_adi, en_iyi["etiketler"], en_iyi["skorlar"])
    # Kısa denemeler asıl deney günlüğünü kirletmesin diye günlüğe yazılmaz.
    if not secenekler.sinir:
        gunluge_yaz(tarih, oznitelik, "cnn", en_iyi["metrikler"], egitim_suresi)

    print("Toplam süre (dk):", round(egitim_suresi / 60, 1))
    print("En iyi epoch:", en_iyi["epoch"],
          "| dev EER:", str(round(100 * en_iyi["metrikler"]["eer"], 2)) + "%",
          "| AUC:", round(en_iyi["metrikler"]["auc"], 4))


if __name__ == "__main__":
    main()
