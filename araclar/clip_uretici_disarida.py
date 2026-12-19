"""GenVideo'da görülmemiş üreticilere genellemeyi, test kümesine dokunmadan tahmin eder (5.4b).

Val kümesindeki üreticiler eğitimdekilerle aynı olduğu için val sonucu, görülmemiş bir üreticide
ne olacağını söylemez. Burada eğitim üreticilerinden (SVD, OpenSora, Latte, pika) biri sırayla
dışarıda bırakılır:
- başlık, train'deki gerçeklerle ve kalan üç üreticiyle eğitilir;
- "görülmemiş" ölçüm: dışarıdaki üreticinin train ve val videolarının hepsi, val gerçeklerine
  karşı (üretici eğitimde hiç görülmediği için train videoları da kullanılabilir);
- "görülmüş" ölçüm: kalan üç üreticinin val videoları, aynı val gerçeklerine karşı.
İki ölçüm arasındaki fark, modelin üreticileri ne kadar ezberlediğini gösterir. Test üreticileri
(SEINE, ZeroScope) hiç kullanılmaz.

Kullanım (proje kökünden):
    python araclar/clip_uretici_disarida.py --model lojistik_regresyon
    python araclar/clip_uretici_disarida.py --model mlp
"""

import argparse
import time

import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE, ISLENMIS_VERI_KLASORU, ayar_yukle
from deepfake_tespit.degerlendirme.birlestirme import video_skoru
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import metrikleri_hesapla
from deepfake_tespit.mimariler.klasik import skor_hesapla
from deepfake_tespit.mimariler.video_baslik import (
    BASLIK_ADLARI,
    baslik_egit,
    baslik_olustur,
    karelere_ac,
)
from deepfake_tespit.oznitelikler.video_oznitelik import oznitelik_parcasi_oku

KLASOR = ISLENMIS_VERI_KLASORU / "video" / "clip" / "kare"
VERI_SETI = "genvideo"
GERCEK_ALT_KUMESI = "gercek"
BIRLESTIRME = "ortalama"


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="GenVideo'da her eğitim üreticisini "
                                                      "sırayla dışarıda bırakarak ölçer.")
    ayristirici.add_argument("--model", choices=BASLIK_ADLARI, required=True)
    return ayristirici.parse_args()


# Başlığı verilen videolarla eğitir; değerlendirilecek videoların video skorlarını döndürür.
def egit_ve_skorla(model_adi, parametreler, X_egitim, y_egitim, X_olcum):
    kareler, kare_etiketleri = karelere_ac(X_egitim, y_egitim)
    baslik = baslik_egit(baslik_olustur(model_adi, parametreler), kareler, kare_etiketleri)
    olcum_kareleri, _ = karelere_ac(X_olcum, np.zeros(len(X_olcum)))
    kare_skorlari = skor_hesapla(baslik, olcum_kareleri).reshape(X_olcum.shape[:2])
    return video_skoru(kare_skorlari, BIRLESTIRME)


# Her eğitim üreticisini sırayla dışarıda bırakır; görülmemiş ve görülmüş ölçümleri yazar.
def main():
    secenekler = secenekleri_oku()
    parametreler = ayar_yukle("video_clip.yaml")["basliklar"]["parametreler"][secenekler.model]
    X_train, train_bilgisi = oznitelik_parcasi_oku(KLASOR, VERI_SETI, "train")
    X_val, val_bilgisi = oznitelik_parcasi_oku(KLASOR, VERI_SETI, "val")
    ureticiler = sorted(set(train_bilgisi["alt_kume"]) - {GERCEK_ALT_KUMESI})
    val_gercek = (val_bilgisi["alt_kume"] == GERCEK_ALT_KUMESI).to_numpy()
    print("Model:", secenekler.model, "| eğitim üreticileri:", ureticiler)

    satirlar = []
    for disaridaki in ureticiler:
        baslangic = time.time()
        egitimde = (train_bilgisi["alt_kume"] != disaridaki).to_numpy()
        # Ölçülecek videolar: val gerçekleri, dışarıdaki üreticinin bütün videoları, kalan
        # üreticilerin val videoları. Hepsi tek seferde skorlanır.
        disarida_train = (train_bilgisi["alt_kume"] == disaridaki).to_numpy()
        disarida_val = (val_bilgisi["alt_kume"] == disaridaki).to_numpy()
        gorulmus_val = ~val_gercek & ~disarida_val
        X_olcum = np.concatenate([X_val[val_gercek], X_train[disarida_train],
                                  X_val[disarida_val], X_val[gorulmus_val]])
        skorlar = egit_ve_skorla(secenekler.model, parametreler, X_train[egitimde],
                                 train_bilgisi["etiket"].to_numpy()[egitimde], X_olcum)
        gercek_sayisi = int(val_gercek.sum())
        gorulmemis_sayisi = int(disarida_train.sum() + disarida_val.sum())
        gercek_skorlari = skorlar[:gercek_sayisi]
        gorulmemis_skorlari = skorlar[gercek_sayisi:gercek_sayisi + gorulmemis_sayisi]
        gorulmus_skorlari = skorlar[gercek_sayisi + gorulmemis_sayisi:]

        for olcum, sahte_skorlari in [("gorulmemis", gorulmemis_skorlari),
                                      ("gorulmus", gorulmus_skorlari)]:
            etiketler = np.concatenate([np.full(gercek_sayisi, ETIKET_GERCEK),
                                        np.full(len(sahte_skorlari), ETIKET_SAHTE)])
            metrikler = metrikleri_hesapla(etiketler, np.concatenate([gercek_skorlari,
                                                                      sahte_skorlari]))
            satirlar.append({"disaridaki": disaridaki, "olcum": olcum,
                             "gercek": gercek_sayisi, "sahte": len(sahte_skorlari),
                             "eer": metrikler["eer"], "auc": metrikler["auc"],
                             # 0,5 eşiğinde "sahte" denilen sahte payı
                             "yakalanan_pay": float(np.mean(sahte_skorlari > 0.5))})
        print("  ", disaridaki, "dışarıda | süre (sn):", round(time.time() - baslangic, 1),
              "| görülmemiş EER:", str(round(100 * satirlar[-2]["eer"], 2)) + "%",
              "| görülmüş EER:", str(round(100 * satirlar[-1]["eer"], 2)) + "%")

    sonuc = pd.DataFrame(satirlar)
    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    yol = METRIK_KLASORU / ("video_clip_kare_genvideo_" + secenekler.model
                            + "_uretici_disarida.csv")
    sonuc.to_csv(yol, index=False)
    gosterilen = sonuc.copy()
    for sutun in ["eer", "yakalanan_pay"]:
        gosterilen[sutun] = (100 * gosterilen[sutun]).round(2)
    gosterilen["auc"] = gosterilen["auc"].round(4)
    print(gosterilen.to_string(index=False))
    print("Kaydedildi:", yol)


if __name__ == "__main__":
    main()
