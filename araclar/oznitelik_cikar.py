"""Ses veri setlerindeki bütün kayıtlardan klasik modeller için öznitelik vektörleri çıkarır.

Kullanım (proje kökünden):
    python araclar/oznitelik_cikar.py --tur lfcc
    python araclar/oznitelik_cikar.py --tur mfcc
    python araclar/oznitelik_cikar.py --tur lfcc --sinir 500      (süre ölçmek için kısa deneme)
    python araclar/oznitelik_cikar.py --tur lfcc --sessizlik-kapali (sessizlik deneyi için)
"""

import argparse
import time

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from deepfake_tespit.ayar import ARA_VERI_KLASORU, ISLENMIS_VERI_KLASORU, VERI_KOKU, ayar_yukle
from deepfake_tespit.oznitelikler.ses_oznitelik import oznitelik_vektoru
from deepfake_tespit.veri_isleme.ses.on_isleme import on_isle

TABLO_KLASORU = ARA_VERI_KLASORU / "ses"

# (tablo dosyası, veri seti adı, bölüm). In-the-Wild'ın tek bölümü "test".
PARCALAR = [
    ("asvspoof2019_tablo.csv", "asvspoof2019", "train"),
    ("asvspoof2019_tablo.csv", "asvspoof2019", "dev"),
    ("asvspoof2019_tablo.csv", "asvspoof2019", "eval"),
    ("in_the_wild_tablo.csv", "in_the_wild", "test"),
]


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Ses öznitelik vektörlerini çıkarır.")
    ayristirici.add_argument("--tur", choices=["mfcc", "lfcc"],
                             help="Öznitelik türü; verilmezse ses_klasik.yaml'daki değer.")
    ayristirici.add_argument("--sinir", type=int, default=None,
                             help="Her bölümden yalnızca ilk N kaydı işler (süre ölçmek için).")
    ayristirici.add_argument("--sessizlik-kapali", action="store_true",
                             help="Sessizlik kırpmayı kapatır; çıktı <tür>_sessizlik_kapali "
                                  "klasörüne yazılır.")
    ayristirici.add_argument("--is-sayisi", type=int, default=-1,
                             help="Paralel çalışacak işlem sayısı. -1 bütün işlemci çekirdekleri.")
    return ayristirici.parse_args()


# Tek bir ses dosyasını ön işleyip öznitelik vektörünü döndürür.
# Rastgele kesme burada kapalı; öznitelikler bir kez ve her zaman aynı şekilde çıkarılıyor.
def dosya_isle(ses_yolu, on_isleme_ayarlari, oznitelik_ayarlari):
    y = on_isle(ses_yolu, on_isleme_ayarlari, egitim_mi=False)
    return oznitelik_vektoru(y, on_isleme_ayarlari["ornekleme_hizi"], oznitelik_ayarlari)


# Bir bölümdeki bütün kayıtları paralel olarak işler ve öznitelik matrisini döndürür.
def bolum_isle(tablo, on_isleme_ayarlari, oznitelik_ayarlari, is_sayisi):
    vektorler = Parallel(n_jobs=is_sayisi)(
        delayed(dosya_isle)(VERI_KOKU / yol, on_isleme_ayarlari, oznitelik_ayarlari)
        for yol in tablo["yol"]
    )
    return np.stack(vektorler)


# Öznitelik matrisini, etiketleri, konuşmacıları ve dosya kimliklerini .npy dosyalarına yazar.
def bolum_kaydet(cikti_klasoru, on_ek, tablo, oznitelikler):
    np.save(cikti_klasoru / (on_ek + "_X.npy"), oznitelikler)
    np.save(cikti_klasoru / (on_ek + "_y.npy"), tablo["etiket"].to_numpy())
    np.save(cikti_klasoru / (on_ek + "_konusmaci.npy"), tablo["konusmaci"].to_numpy(dtype=str))
    np.save(cikti_klasoru / (on_ek + "_dosya_id.npy"), tablo["dosya_id"].to_numpy(dtype=str))


# Ayarları okur, her veri seti bölümünün özniteliklerini çıkarır ve kullanılan ayarlarla birlikte
# veri/islenmis/ses/<öznitelik türü>/ altına kaydeder.
def main():
    secenekler = secenekleri_oku()
    on_isleme_ayarlari = ayar_yukle("ses_veri.yaml")["on_isleme"]
    oznitelik_ayarlari = ayar_yukle("ses_klasik.yaml")["oznitelik"]
    if secenekler.tur:
        oznitelik_ayarlari["tur"] = secenekler.tur

    klasor_adi = oznitelik_ayarlari["tur"]
    # Sessizlik deneyinde ayar dosyası değiştirilmeden yalnızca bu çalıştırma için kırpma kapatılır;
    # çıktı ayrı klasöre gider, asıl öznitelikler ezilmez.
    if secenekler.sessizlik_kapali:
        on_isleme_ayarlari["sessizlik_kirp"] = False
        klasor_adi = klasor_adi + "_sessizlik_kapali"

    cikti_klasoru = ISLENMIS_VERI_KLASORU / "ses" / klasor_adi
    cikti_klasoru.mkdir(parents=True, exist_ok=True)

    # Hangi ayarlarla çıkarıldığı bilinsin diye ayarları özniteliklerin yanına kaydediyoruz.
    kullanilan_ayarlar = {"on_isleme": on_isleme_ayarlari, "oznitelik": oznitelik_ayarlari}
    with open(cikti_klasoru / "ayarlar.yaml", "w", encoding="utf-8") as dosya:
        yaml.safe_dump(kullanilan_ayarlar, dosya, allow_unicode=True, sort_keys=False)

    tablolar = {}
    for tablo_adi, veri_seti, bolum in PARCALAR:
        if tablo_adi not in tablolar:
            tablolar[tablo_adi] = pd.read_csv(TABLO_KLASORU / tablo_adi)
        tablo = tablolar[tablo_adi]
        tablo = tablo[tablo["bolum"] == bolum].reset_index(drop=True)
        if secenekler.sinir:
            tablo = tablo.head(secenekler.sinir)

        baslangic = time.time()
        oznitelikler = bolum_isle(tablo, on_isleme_ayarlari, oznitelik_ayarlari,
                                  secenekler.is_sayisi)
        sure = time.time() - baslangic

        on_ek = veri_seti + "_" + bolum
        bolum_kaydet(cikti_klasoru, on_ek, tablo, oznitelikler)
        print(on_ek, "->", oznitelikler.shape, "| süre (sn):", round(sure, 1),
              "| kayıt başına (ms):", round(1000 * sure / len(tablo), 1))

    print("Öznitelikler kaydedildi:", cikti_klasoru)


if __name__ == "__main__":
    main()
