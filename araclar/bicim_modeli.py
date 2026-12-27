"""Yalnızca biçim bilgileriyle gerçek ve sahte videoları ayıran bir model eğitip ölçer (PLAN.md
6.2; KARARLAR.md 17, 22, 24).

Amaç tespit değil, kısayolun büyüklüğünü görmek: biçim farkları (çözünürlük, kare hızı, süre,
bit hızı, siyah bantlar, şeritte tekrar eden kareler) sınıfı ne kadar ele veriyor? Biçim modeli
bir veri setinde ya da bir çözünürlükte iyi ayırıyorsa, CLIP sisteminin oradaki sonucu dikkatle
yorumlanmalı. En önemli soru 1024x576: dört sahte üreticide var, gerçeklerde hiç yok (PLAN.md
5.8e).

Öznitelikler: genişlik, yükseklik, kare hızı, süre ve bit hızı (video tablolarından); kare
şeridinden üst bant, alt bant ve tekrar eden kare sayısı (veri_isleme/video/bicim.py). Şerit
ölçümleri bir kez hesaplanıp veri/ara/video/bicim_olcumleri.csv'ye yazılır; sonraki
çalıştırmalarda yalnızca eksikler hesaplanır. Model XGBoost (video_klasik.yaml'daki
parametreler); her veri seti için ayrı model, train'le eğitilir.

Ölçümler (val):
- GenVideo ve Celeb-DF: train'le eğitilen model val'de; toplam, alt kümeye ve çözünürlüğe göre
  EER ve AUC. Tek sınıflı bir grup öteki sınıfın bütün val videolarıyla karşılaştırılır.
- Üretici dışarıda: son sistemin dört katı (video_uretici_disarida.py, yeni üreticiler eğitimde).
  GenVideo modeli dışarıdaki üretici olmadan eğitilir; görülmemiş sahteler (train ve val) GenVideo
  val gerçeklerine, Celeb-DF val gerçeklerine ve MSR-VTT gerçeklerine karşı ölçülür. Son sistemin
  aynı ölçümleriyle karşılaştırılır.
--test-kumeleri ile (yalnızca Faz 6'da, son ölçümle birlikte): aynı modeller GenVideo testinde
(SEINE, ZeroScope ve ayrılan gerçekler) ve Celeb-DF testinde ölçülür. Test videolarının şerit
ölçümleri de yalnızca bu seçenekle hesaplanır.

Çıktılar raporlar/metrikler/ altında: bicim_modeli_val.csv, bicim_modeli_disarida.csv ve
--test-kumeleri ile bicim_modeli_test.csv.

Kullanım (proje kökünden):
    python araclar/bicim_modeli.py
    python araclar/bicim_modeli.py --test-kumeleri    (yalnızca son ölçümde)
"""

import argparse
import time

import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE, ayar_yukle
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import grup_metrikleri, metrikleri_hesapla
from deepfake_tespit.mimariler.klasik import model_olustur, skor_hesapla
from deepfake_tespit.veri_isleme.video.bicim import serit_olcumleri
from deepfake_tespit.veri_isleme.video.kareler import seridi_oku
from deepfake_tespit.veri_isleme.video.serit_tablosu import (
    ANAHTAR,
    TABLO_KLASORU,
    seritli_videolar,
    serit_yollari,
)
from deepfake_tespit.veri_isleme.video.tablo import MSRVTT

MODEL_ADI = "xgboost"
TABLO_SUTUNLARI = ["genislik", "yukseklik", "kare_hizi", "sure_sn", "bit_hizi_kbps"]
SERIT_SUTUNLARI = ["ust_bant", "alt_bant", "tekrar"]
VERI_SETLERI = ["genvideo", "celebdf_v2"]
URETILMIS_VERI_SETI = "genvideo"
CELEBDF_VERI_SETI = "celebdf_v2"
# Son sistemin "üretici dışarıda" ölçümündeki dört kat (PLAN.md 5.8e)
DISARIDAKI_URETICILER = ["Latte", "OpenSora", "SVD", "pika"]
GRUP_TURLERI = ["alt_kume", "cozunurluk"]
OLCUM_DOSYASI = TABLO_KLASORU / "bicim_olcumleri.csv"
CIKTI_ADI = "bicim_modeli"
# Şerit ölçümlerinin ilerlemesinin kaç videoda bir yazılacağı
ILERLEME_ARALIGI = 5000


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Yalnızca biçim bilgileriyle gerçek ve "
                                                      "sahte videoları ayıran modeli ölçer.")
    ayristirici.add_argument("--test-kumeleri", action="store_true",
                             help="Test kümelerinde de ölçer (yalnızca Faz 6'da).")
    return ayristirici.parse_args()


# Şerit ölçümlerini önbellek dosyasından okur, eksik videolarınkini hesaplayıp dosyayı günceller;
# ölçüm sütunları eklenmiş tabloyu döndürür.
def serit_olcumlerini_ekle(videolar, boyut, olcum_dosyasi=OLCUM_DOSYASI):
    if olcum_dosyasi.exists():
        onbellek = pd.read_csv(olcum_dosyasi, dtype={"dosya_id": str})
    else:
        onbellek = pd.DataFrame(columns=ANAHTAR + SERIT_SUTUNLARI)
    eslesme = videolar[ANAHTAR].merge(onbellek[ANAHTAR], on=ANAHTAR, how="left", indicator=True)
    eksik = videolar[(eslesme["_merge"] == "left_only").to_numpy()].reset_index(drop=True)
    if len(eksik):
        print("Şerit ölçümleri hesaplanıyor:", len(eksik), "video")
        baslangic = time.time()
        satirlar = []
        for sira, (satir, yol) in enumerate(zip(eksik[ANAHTAR].itertuples(index=False),
                                                serit_yollari(eksik, "kare")), start=1):
            satirlar.append({"dosya_id": satir.dosya_id, "veri_seti": satir.veri_seti,
                             **serit_olcumleri(seridi_oku(yol, boyut))})
            if sira % ILERLEME_ARALIGI == 0:
                print("   ", sira, "/", len(eksik), "| geçen süre (dk):",
                      round((time.time() - baslangic) / 60, 1))
        onbellek = pd.concat([onbellek, pd.DataFrame(satirlar)], ignore_index=True)
        olcum_dosyasi.parent.mkdir(parents=True, exist_ok=True)
        onbellek.to_csv(olcum_dosyasi, index=False)
    return videolar.merge(onbellek, on=ANAHTAR, how="left", validate="one_to_one")


# Bir tablonun biçim özniteliklerini (video, öznitelik) dizisi olarak döndürür.
def oznitelikler(tablo):
    return tablo[TABLO_SUTUNLARI + SERIT_SUTUNLARI].to_numpy(dtype=float)


# Modeli verilen tabloyla eğitip döndürür.
def model_egit(tablo, parametreler):
    etiketler = tablo["etiket"].to_numpy()
    return model_olustur(MODEL_ADI, parametreler, etiketler).fit(oznitelikler(tablo), etiketler)


# Toplamın ve grupların (alt küme, çözünürlük) EER ve AUC satırlarını döndürür.
def grup_satirlari(olcum, model, tablo):
    etiketler = tablo["etiket"].to_numpy()
    skorlar = skor_hesapla(model, oznitelikler(tablo))
    metrikler = metrikleri_hesapla(etiketler, skorlar)
    satirlar = [{"olcum": olcum, "grup_turu": "toplam", "grup": "hepsi",
                 "gercek": int((etiketler == ETIKET_GERCEK).sum()),
                 "sahte": int((etiketler == ETIKET_SAHTE).sum()),
                 "eer": metrikler["eer"], "auc": metrikler["auc"]}]
    for grup_turu in GRUP_TURLERI:
        satirlar += [{"olcum": olcum, "grup_turu": grup_turu, **satir}
                     for satir in grup_metrikleri(etiketler, skorlar, tablo[grup_turu])]
    return satirlar


# Her katta GenVideo modelini dışarıdaki üretici olmadan eğitir; görülmemiş sahteleri üç gerçek
# kaynağa (GenVideo val, Celeb-DF val, MSR-VTT) karşı ölçer. Kat ve kaynak başına bir satır.
def disarida_olc(genvideo, celebdf, msrvtt, parametreler):
    egitim = genvideo[genvideo["bolum"] == "train"]
    gercek_kaynaklari = {
        URETILMIS_VERI_SETI: genvideo[(genvideo["bolum"] == "val")
                                      & (genvideo["etiket"] == ETIKET_GERCEK)],
        CELEBDF_VERI_SETI: celebdf[(celebdf["bolum"] == "val")
                                   & (celebdf["etiket"] == ETIKET_GERCEK)],
        MSRVTT: msrvtt,
    }
    satirlar = []
    for uretici in DISARIDAKI_URETICILER:
        model = model_egit(egitim[egitim["alt_kume"] != uretici], parametreler)
        gorulmemis = genvideo[(genvideo["alt_kume"] == uretici)
                              & genvideo["bolum"].isin(["train", "val"])]
        for kaynak, gercekler in gercek_kaynaklari.items():
            tablo = pd.concat([gercekler, gorulmemis], ignore_index=True)
            metrikler = metrikleri_hesapla(tablo["etiket"].to_numpy(),
                                           skor_hesapla(model, oznitelikler(tablo)))
            satirlar.append({"disaridaki": uretici, "gercek_kaynagi": kaynak,
                             "gercek": len(gercekler), "sahte": len(gorulmemis),
                             "eer": metrikler["eer"], "auc": metrikler["auc"]})
    return pd.DataFrame(satirlar)


# Oranları yüzdeye, AUC'yi dört basamağa yuvarlayıp gösterilecek tabloyu döndürür.
def gosterime_cevir(tablo):
    return tablo.assign(eer=(100 * tablo["eer"]).round(2), auc=tablo["auc"].round(4))


# Tabloları okur, şerit ölçümlerini ekler, modelleri eğitip val (ve istenirse test) ölçümlerini
# yazar.
def main():
    secenekler = secenekleri_oku()
    boyut = ayar_yukle("video_veri.yaml")["kareler"]["boyut"]
    parametreler = ayar_yukle("video_klasik.yaml")["model"]["parametreler"][MODEL_ADI]
    bolumler = ["train", "val"] + (["test"] if secenekler.test_kumeleri else [])
    videolar = seritli_videolar("kare")
    videolar = pd.concat([videolar[videolar["bolum"].isin(bolumler)],
                          seritli_videolar("kare", MSRVTT)], ignore_index=True)
    videolar = serit_olcumlerini_ekle(videolar, boyut)
    tablolar = {ad: videolar[videolar["veri_seti"] == ad].reset_index(drop=True)
                for ad in VERI_SETLERI + [MSRVTT]}
    print("Model:", MODEL_ADI, "| öznitelikler:", TABLO_SUTUNLARI + SERIT_SUTUNLARI)
    for ad, tablo in tablolar.items():
        print("  ", ad, "|", tablo.groupby(["bolum", "etiket"]).size().to_dict())

    val_satirlari = []
    test_satirlari = []
    for ad in VERI_SETLERI:
        tablo = tablolar[ad]
        model = model_egit(tablo[tablo["bolum"] == "train"], parametreler)
        val_satirlari += grup_satirlari(ad + "_val", model, tablo[tablo["bolum"] == "val"])
        if secenekler.test_kumeleri:
            test_satirlari += grup_satirlari(ad + "_test", model, tablo[tablo["bolum"] == "test"])
    val = pd.DataFrame(val_satirlari)
    disarida = disarida_olc(tablolar[URETILMIS_VERI_SETI], tablolar[CELEBDF_VERI_SETI],
                            tablolar[MSRVTT], parametreler)

    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    val.to_csv(METRIK_KLASORU / (CIKTI_ADI + "_val.csv"), index=False)
    disarida.to_csv(METRIK_KLASORU / (CIKTI_ADI + "_disarida.csv"), index=False)
    print()
    print("Val (EER %):")
    print(gosterime_cevir(val).to_string(index=False))
    print()
    print("Üretici dışarıda, görülmemiş sahteler (EER %):")
    print(gosterime_cevir(disarida).to_string(index=False))
    print()
    print("Katların ortalaması (gerçek kaynağına göre):")
    print(gosterime_cevir(disarida.groupby("gercek_kaynagi", sort=False)[["eer", "auc"]]
                          .mean()).to_string())
    if secenekler.test_kumeleri:
        test = pd.DataFrame(test_satirlari)
        test.to_csv(METRIK_KLASORU / (CIKTI_ADI + "_test.csv"), index=False)
        print()
        print("Test (EER %):")
        print(gosterime_cevir(test).to_string(index=False))
    print("Kaydedildi:", METRIK_KLASORU / (CIKTI_ADI + "_val.csv"), "ve",
          METRIK_KLASORU / (CIKTI_ADI + "_disarida.csv"))


if __name__ == "__main__":
    main()
