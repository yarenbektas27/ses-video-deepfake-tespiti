"""Seçilen ses modellerini eğitimde görülmemiş verilerde (ASVspoof eval, In-the-Wild) test eder.

Kullanım (proje kökünden):
    python araclar/degerlendir.py --deneme     (kod çalışıyor mu diye dev'in küçük bir parçasında)
    python araclar/degerlendir.py              (asıl test; sonuçlar raporlanır)
    python araclar/degerlendir.py --itw-yarisi test    (In-the-Wild'ın yalnızca test yarısı)

--deneme seçeneği eval ve In-the-Wild yerine dev kümesini kullanır. Böylece kodu denerken test
kümelerine bakılmamış olur (KARARLAR.md 3).
"""

import argparse
import time

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from joblib import Parallel, delayed
from torch.utils.data import DataLoader

from deepfake_tespit.ayar import (
    BOLUM_KLASORU,
    ETIKET_GERCEK,
    ISLENMIS_VERI_KLASORU,
    MODEL_KLASORU,
    TOHUM,
    VERI_KOKU,
)
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla, metrikleri_hesapla
from deepfake_tespit.egitim.egitici import cihaz_sec, skorlari_hesapla
from deepfake_tespit.mimariler.klasik import skor_hesapla
from deepfake_tespit.mimariler.ses_cnn import model_olustur
from deepfake_tespit.oznitelikler.ses_oznitelik import oznitelik_vektoru
from deepfake_tespit.veri_isleme.ses.on_isleme import on_isle_pencereli
from deepfake_tespit.veri_isleme.ses.veri_kumesi import (
    PencereliSesVeriKumesi,
    SesVeriKumesi,
    tablo_oku,
)

PENCERE_ADIMI_SN = 2.0
# 16 GB RAM'de belleği zorlamamak için paralel süreç sayıları sınırlı tutuluyor.
IS_SAYISI = 4
PARALEL_SUREC_SAYISI = 4
BATCH = 64
DENEME_ORNEK_SAYISI = 300
SKOR_KLASORU = METRIK_KLASORU / "genelleme_skorlari"

# Test edilecek modeller. Klasik modellerin öznitelik klasörü, ön işleme ve öznitelik ayarlarının
# okunacağı yeri gösterir.
MODELLER = [
    {"ad": "lr_kirpma_acik", "tur": "klasik", "dosya": "ses_lfcc_lojistik_regresyon.joblib",
     "oznitelik_klasoru": "lfcc"},
    {"ad": "rf_kirpma_acik", "tur": "klasik", "dosya": "ses_lfcc_random_forest.joblib",
     "oznitelik_klasoru": "lfcc"},
    {"ad": "xgb_kirpma_acik", "tur": "klasik", "dosya": "ses_lfcc_xgboost.joblib",
     "oznitelik_klasoru": "lfcc"},
    {"ad": "svm_kirpma_acik", "tur": "klasik", "dosya": "ses_lfcc_svm.joblib",
     "oznitelik_klasoru": "lfcc"},
    {"ad": "svm_kirpma_kapali", "tur": "klasik", "dosya": "ses_lfcc_sessizlik_kapali_svm.joblib",
     "oznitelik_klasoru": "lfcc_sessizlik_kapali"},
    {"ad": "cnn_kirpma_acik", "tur": "cnn", "dosya": "ses_log_spektrogram_cnn.pt"},
    {"ad": "cnn_kirpma_kapali", "tur": "cnn",
     "dosya": "ses_log_spektrogram_sessizlik_kapali_cnn.pt"},
    # In-the-Wild sonuçları görüldükten sonra eklendi (PLAN.md 3.6); raporda böyle belirtilmeli.
    {"ad": "cnn_bozulmali_kirpma_acik", "tur": "cnn",
     "dosya": "ses_log_spektrogram_bozulmali_cnn.pt"},
]

# (test adı, veri seti, bölüm, pencereli mi). Pencereli testte kaydın tamamı 4 sn'lik pencerelere
# bölünür ve pencere skorlarının ortalaması alınır (KARARLAR.md 10).
TESTLER = [
    ("asvspoof_eval", "asvspoof2019", "eval", False),
    ("in_the_wild_ilk_4sn", "in_the_wild", "test", False),
    ("in_the_wild_pencereli", "in_the_wild", "test", True),
]


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Ses modellerini test kümelerinde ölçer.")
    ayristirici.add_argument("--deneme", action="store_true",
                             help="Test kümeleri yerine dev'in küçük bir parçasını kullanır.")
    ayristirici.add_argument("--itw-yarisi", choices=["gelistirme", "test"],
                             help="In-the-Wild'ın yalnızca bu yarısını kullanır (itw_bol.py).")
    return ayristirici.parse_args()


# Testin tablosunu okur. Tablodaki "satir" sütunu, kaydedilmiş öznitelik matrisindeki satır
# numarasıdır; alt küme alındığında da doğru satırlar okunabilsin diye tutulur.
def test_tablosu(veri_seti, bolum, deneme, itw_yarisi=None):
    tablo = tablo_oku(veri_seti, bolum)
    tablo["satir"] = np.arange(len(tablo))
    if itw_yarisi and veri_seti == "in_the_wild":
        liste_yolu = BOLUM_KLASORU / ("in_the_wild_" + itw_yarisi + ".csv")
        if not liste_yolu.exists():
            raise FileNotFoundError("Bölme listesi bulunamadı: " + str(liste_yolu)
                                    + ". Önce araclar/itw_bol.py çalıştırılmalı.")
        secilenler = set(pd.read_csv(liste_yolu)["dosya_id"])
        tablo = tablo[tablo["dosya_id"].isin(secilenler)].reset_index(drop=True)
    if deneme:
        oran = DENEME_ORNEK_SAYISI / len(tablo)
        parcalar = [grup.sample(frac=oran, random_state=TOHUM)
                    for _, grup in tablo.groupby("etiket")]
        tablo = pd.concat(parcalar).sort_values("satir").reset_index(drop=True)
    return tablo


# Klasik modeli ve öznitelik çıkarılırken kullanılan ayarları yükler.
def klasik_model_yukle(bilgi):
    model = joblib.load(MODEL_KLASORU / bilgi["dosya"])
    with open(ISLENMIS_VERI_KLASORU / "ses" / bilgi["oznitelik_klasoru"] / "ayarlar.yaml",
              encoding="utf-8") as dosya:
        ayarlar = yaml.safe_load(dosya)
    return model, ayarlar["on_isleme"], ayarlar["oznitelik"]


# CNN'i kaydedildiği dosyadaki ayarlarla kurar ve en iyi epoch'un ağırlıklarını yükler.
def cnn_model_yukle(bilgi, cihaz):
    kayit = torch.load(MODEL_KLASORU / bilgi["dosya"], map_location=cihaz)
    model = model_olustur(kayit["model_ayarlari"])
    model.load_state_dict(kayit["model"])
    return model.to(cihaz).eval(), kayit["on_isleme_ayarlari"]


# Bir kaydın bütün pencereleri için öznitelik vektörlerini (pencere sayısı, 120) döndürür.
def pencere_oznitelikleri(ses_yolu, on_isleme_ayarlari, oznitelik_ayarlari):
    pencereler = on_isle_pencereli(ses_yolu, on_isleme_ayarlari, PENCERE_ADIMI_SN)
    return np.stack([oznitelik_vektoru(pencere, on_isleme_ayarlari["ornekleme_hizi"],
                                       oznitelik_ayarlari) for pencere in pencereler])


# Klasik modelin skorları. İlk 4 sn için daha önce çıkarılmış öznitelikler kullanılır; pencereli
# testte öznitelikler pencere pencere yeniden çıkarılır ve her kaydın pencere skorları ortalanır.
def klasik_skorlar(bilgi, veri_seti, bolum, pencereli, tablo):
    model, on_isleme_ayarlari, oznitelik_ayarlari = klasik_model_yukle(bilgi)
    if not pencereli:
        oznitelik_yolu = (ISLENMIS_VERI_KLASORU / "ses" / bilgi["oznitelik_klasoru"]
                          / (veri_seti + "_" + bolum + "_X.npy"))
        return skor_hesapla(model, np.load(oznitelik_yolu)[tablo["satir"].to_numpy()])

    oznitelikler = Parallel(n_jobs=PARALEL_SUREC_SAYISI)(
        delayed(pencere_oznitelikleri)(VERI_KOKU / yol, on_isleme_ayarlari, oznitelik_ayarlari)
        for yol in tablo["yol"]
    )
    pencere_sayilari = [len(kayit) for kayit in oznitelikler]
    pencere_skorlari = skor_hesapla(model, np.concatenate(oznitelikler))
    baslangiclar = np.concatenate([[0], np.cumsum(pencere_sayilari)[:-1]])
    return np.add.reduceat(pencere_skorlari, baslangiclar) / np.array(pencere_sayilari)


# CNN'in skorları. Pencereli testte her kaydın pencereleri tek batch olarak modele verilir.
@torch.no_grad()
def cnn_skorlar(bilgi, pencereli, tablo, cihaz):
    model, on_isleme_ayarlari = cnn_model_yukle(bilgi, cihaz)
    amp = cihaz.type == "cuda"
    if not pencereli:
        yukleyici = DataLoader(SesVeriKumesi(tablo, on_isleme_ayarlari), batch_size=BATCH,
                               num_workers=IS_SAYISI)
        return skorlari_hesapla(model, yukleyici, cihaz, amp)[1]

    yukleyici = DataLoader(PencereliSesVeriKumesi(tablo, on_isleme_ayarlari, PENCERE_ADIMI_SN),
                           batch_size=1, num_workers=IS_SAYISI)
    skorlar = []
    for pencereler, _ in yukleyici:
        with torch.autocast(device_type=cihaz.type, dtype=torch.float16, enabled=amp):
            logitler = model(pencereler[0].to(cihaz))
        skorlar.append(torch.sigmoid(logitler.float()).mean().item())
    return np.array(skorlar)


# ASVspoof'ta her saldırı için ayrı EER: bütün gerçek kayıtlar ile o saldırının sahteleri.
def saldiri_eerleri(tablo, skorlar):
    gercek_mi = (tablo["etiket"] == ETIKET_GERCEK).to_numpy()
    sonuclar = {}
    for saldiri in sorted(tablo.loc[~gercek_mi, "saldiri"].unique()):
        secim = gercek_mi | (tablo["saldiri"] == saldiri).to_numpy()
        sonuclar[saldiri] = eer_hesapla(tablo["etiket"].to_numpy()[secim], skorlar[secim])[0]
    return sonuclar


# Her modeli her testte çalıştırır; genel sonuçları ve saldırı bazında EER'leri tabloya döker.
def main():
    secenekler = secenekleri_oku()
    cihaz = cihaz_sec()
    ek = "_deneme" if secenekler.deneme else ""
    if secenekler.itw_yarisi:
        ek = ek + "_itw_" + secenekler.itw_yarisi
    SKOR_KLASORU.mkdir(parents=True, exist_ok=True)
    if secenekler.deneme:
        print("Deneme: test kümeleri yerine dev'den", DENEME_ORNEK_SAYISI, "kayıt kullanılıyor.")

    genel_satirlar = []
    saldiri_satirlari = []
    for test_adi, veri_seti, bolum, pencereli in TESTLER:
        if secenekler.deneme:
            veri_seti, bolum = "asvspoof2019", "dev"
        tablo = test_tablosu(veri_seti, bolum, secenekler.deneme, secenekler.itw_yarisi)
        etiketler = tablo["etiket"].to_numpy()
        np.save(SKOR_KLASORU / (test_adi + ek + "_etiketler.npy"), etiketler)

        for bilgi in MODELLER:
            if not (MODEL_KLASORU / bilgi["dosya"]).exists():
                print("Atlandı (model dosyası yok):", bilgi["dosya"])
                continue
            baslangic = time.time()
            if bilgi["tur"] == "klasik":
                skorlar = klasik_skorlar(bilgi, veri_seti, bolum, pencereli, tablo)
            else:
                skorlar = cnn_skorlar(bilgi, pencereli, tablo, cihaz)
            np.save(SKOR_KLASORU / (bilgi["ad"] + "_" + test_adi + ek + ".npy"), skorlar)

            metrikler = metrikleri_hesapla(etiketler, skorlar)
            genel_satirlar.append({"test": test_adi, "model": bilgi["ad"],
                                   "eer_yuzde": round(100 * metrikler["eer"], 2),
                                   "auc": round(metrikler["auc"], 4)})
            print(test_adi, "|", bilgi["ad"], "| EER:", str(round(100 * metrikler["eer"], 2)) + "%",
                  "| AUC:", round(metrikler["auc"], 4),
                  "| süre (sn):", round(time.time() - baslangic, 1))

            if test_adi == "asvspoof_eval":
                for saldiri, eer in saldiri_eerleri(tablo, skorlar).items():
                    saldiri_satirlari.append({"model": bilgi["ad"], "saldiri": saldiri,
                                              "eer_yuzde": round(100 * eer, 2)})

    genel = pd.DataFrame(genel_satirlar).pivot(index="model", columns="test", values="eer_yuzde")
    genel = genel[[test[0] for test in TESTLER]]
    genel.to_csv(METRIK_KLASORU / ("genelleme_eer" + ek + ".csv"))
    pd.DataFrame(genel_satirlar).to_csv(METRIK_KLASORU / ("genelleme_tum" + ek + ".csv"),
                                        index=False)
    print("\nEER (%), satırlar model, sütunlar test:")
    print(genel.to_string())

    if saldiri_satirlari:
        saldiri = pd.DataFrame(saldiri_satirlari).pivot(index="saldiri", columns="model",
                                                        values="eer_yuzde")
        saldiri.to_csv(METRIK_KLASORU / ("genelleme_saldiri_eer" + ek + ".csv"))
        print("\nSaldırı bazında EER (%):")
        print(saldiri.to_string())


if __name__ == "__main__":
    main()
