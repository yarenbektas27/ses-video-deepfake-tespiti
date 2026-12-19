"""CLIP öznitelikleri üzerinde başlık (lojistik regresyon ya da MLP) eğitir ve val'de ölçer.

Her kare ayrı bir örnek olarak eğitilir (etiketi videonun etiketi). Val'de her karenin skoru
alınır; video skoru kare skorlarının ortalaması. Kare skorları da kaydedilir, böylece 5.5'te
öteki birleştirme yöntemleri yeniden eğitmeden denenebilir. Toplam metriklerin yanında alt
kümeye ve çözünürlüğe göre EER ve AUC kaydedilir (KARARLAR.md 24).

Hangi (kaynak, veri seti) çiftlerinin eğitileceği video_clip.yaml'da (basliklar.egitimler).
Veri seti "birlesik" ise Celeb-DF ve GenVideo'nun train ve val'leri birleştirilir (5.5b); val
sonuçları veri setlerine göre de ayrılır.

Kullanım (proje kökünden):
    python araclar/clip_baslik_egit.py --model lojistik_regresyon
    python araclar/clip_baslik_egit.py --model mlp --kaynak yuz --veri-seti celebdf_v2
"""

import argparse
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ISLENMIS_VERI_KLASORU, MODEL_KLASORU, ayar_yukle
from deepfake_tespit.degerlendirme.birlestirme import video_skoru
from deepfake_tespit.degerlendirme.kayit import (
    METRIK_KLASORU,
    dev_skorlarini_kaydet,
    gunluge_yaz,
    sonuclari_kaydet,
)
from deepfake_tespit.degerlendirme.metrikler import grup_metrikleri, metrikleri_hesapla
from deepfake_tespit.mimariler.klasik import skor_hesapla
from deepfake_tespit.mimariler.video_baslik import (
    BASLIK_ADLARI,
    baslik_egit,
    baslik_olustur,
    karelere_ac,
)
from deepfake_tespit.oznitelikler.video_oznitelik import oznitelik_parcasi_oku

CLIP_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "clip"
GRUP_SUTUNLARI = ["veri_seti", "alt_kume", "cozunurluk"]
VERI_SETLERI = ["celebdf_v2", "genvideo"]
BIRLESIK = "birlesik"
# Val'deki video skorunun birleştirme yöntemi; öteki yöntemler 5.5'te karşılaştırılacak.
BIRLESTIRME = "ortalama"


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="CLIP öznitelikleri üzerinde başlık "
                                                      "eğitip val'de ölçer.")
    ayristirici.add_argument("--model", choices=BASLIK_ADLARI, required=True)
    ayristirici.add_argument("--kaynak", choices=["kare", "yuz"],
                             help="Yalnızca bu kaynak; verilmezse yaml'daki bütün çiftler.")
    ayristirici.add_argument("--veri-seti", choices=VERI_SETLERI + [BIRLESIK],
                             help="Yalnızca bu veri seti; verilmezse yaml'daki bütün çiftler.")
    return ayristirici.parse_args()


# Bir kaynağın bir bölümünü okur; veri seti "birlesik" ise iki veri setini art arda ekler. Video
# bilgilerine veri seti sütunu eklenir.
def bolum_oku(kaynak, veri_seti, bolum):
    parcalar = []
    for ad in (VERI_SETLERI if veri_seti == BIRLESIK else [veri_seti]):
        oznitelikler, bilgi = oznitelik_parcasi_oku(CLIP_KLASORU / kaynak, ad, bolum)
        parcalar.append((oznitelikler, bilgi.assign(veri_seti=ad)))
    return (np.concatenate([oznitelikler for oznitelikler, _ in parcalar]),
            pd.concat([bilgi for _, bilgi in parcalar], ignore_index=True))


# Bir (kaynak, veri seti) çiftinde başlığı eğitir, val'de ölçer; modeli, metrikleri, grup
# metriklerini, video ve kare skorlarını ve günlük satırını kaydeder.
def ciftte_egit(kaynak, veri_seti, model_adi, parametreler, clip_ayarlari):
    X_egitim, egitim_bilgisi = bolum_oku(kaynak, veri_seti, "train")
    X_val, val_bilgisi = bolum_oku(kaynak, veri_seti, "val")
    y_val = val_bilgisi["etiket"].to_numpy()
    kareler_egitim, kare_etiketleri = karelere_ac(X_egitim, egitim_bilgisi["etiket"])
    kareler_val, _ = karelere_ac(X_val, y_val)
    print(kaynak, veri_seti, "| model:", model_adi, "| train:", X_egitim.shape, "| val:",
          X_val.shape)

    baslangic = time.time()
    baslik = baslik_egit(baslik_olustur(model_adi, parametreler), kareler_egitim,
                         kare_etiketleri)
    egitim_suresi = time.time() - baslangic

    kare_skorlari = skor_hesapla(baslik, kareler_val).reshape(X_val.shape[:2])
    video_skorlari = video_skoru(kare_skorlari, BIRLESTIRME)
    metrikler = metrikleri_hesapla(y_val, video_skorlari)
    kare_metrikleri = metrikleri_hesapla(np.repeat(y_val, X_val.shape[1]), kare_skorlari.ravel())

    deney_adi = "video_clip_" + kaynak + "_" + veri_seti + "_" + model_adi
    MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    joblib.dump(baslik, MODEL_KLASORU / (deney_adi + ".joblib"))
    np.save(METRIK_KLASORU / (deney_adi + "_val_kare_skorlari.npy"), kare_skorlari)

    grup_satirlari = []
    for sutun in GRUP_SUTUNLARI:
        for satir in grup_metrikleri(y_val, video_skorlari, val_bilgisi[sutun].to_numpy()):
            grup_satirlari.append({"sutun": sutun, **satir})
    gruplar = pd.DataFrame(grup_satirlari)
    gruplar.to_csv(METRIK_KLASORU / (deney_adi + "_val_gruplar.csv"), index=False)

    tarih = datetime.now().strftime("%Y-%m-%d %H:%M")
    sonuclari_kaydet(deney_adi, {
        "tarih": tarih,
        "kaynak": kaynak,
        "veri_seti": veri_seti,
        "model": model_adi,
        "model_parametreleri": parametreler,
        "clip": clip_ayarlari["model"],
        "birlestirme": BIRLESTIRME,
        "egitim_suresi_sn": round(egitim_suresi, 1),
        # Kayıt dosyalarının ortak biçimi "dev_metrikleri"; burada ölçülen küme val (video
        # düzeyinde). Kare düzeyindeki metrikler ayrıca.
        "dev_metrikleri": metrikler,
        "kare_metrikleri": kare_metrikleri,
    })
    dev_skorlarini_kaydet(deney_adi, y_val, video_skorlari)
    gunluge_yaz(tarih, "video_clip_" + kaynak + "_" + veri_seti, model_adi, metrikler,
                egitim_suresi, not_metni="val, video")

    print("   eğitim süresi (sn):", round(egitim_suresi, 1), "| val EER (video):",
          str(round(100 * metrikler["eer"], 2)) + "%", "| AUC:", round(metrikler["auc"], 4),
          "| kare EER:", str(round(100 * kare_metrikleri["eer"], 2)) + "%")
    # Birleşik eğitimde asıl önemli satırlar veri setlerine göre olanlar; tek sınıflı alt kümeler
    # öteki sınıfın iki veri setindeki bütün videolarıyla karşılaştırılıyor.
    gosterilen = gruplar[gruplar["sutun"].isin(["veri_seti", "alt_kume"])].copy()
    gosterilen["eer"] = (100 * gosterilen["eer"]).round(2)
    gosterilen["auc"] = gosterilen["auc"].round(4)
    print(gosterilen.to_string(index=False))


# Ayarları okur ve seçilen (kaynak, veri seti) çiftlerinde başlığı eğitir.
def main():
    secenekler = secenekleri_oku()
    clip_ayarlari = ayar_yukle("video_clip.yaml")
    parametreler = clip_ayarlari["basliklar"]["parametreler"][secenekler.model]
    for cift in clip_ayarlari["basliklar"]["egitimler"]:
        if secenekler.kaynak and cift["kaynak"] != secenekler.kaynak:
            continue
        if secenekler.veri_seti and cift["veri_seti"] != secenekler.veri_seti:
            continue
        ciftte_egit(cift["kaynak"], cift["veri_seti"], secenekler.model, parametreler,
                    clip_ayarlari)


if __name__ == "__main__":
    main()
