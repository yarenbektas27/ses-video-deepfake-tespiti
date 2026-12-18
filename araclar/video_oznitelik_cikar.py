"""Video kare şeritlerinden klasik modeller için öznitelik vektörleri çıkarır.

Şimdilik tek öznitelik türü var: FFT, yani karelerin log güç spektrumunun halka ortalaması
(KARARLAR.md 24). Bir videonun 16 karesinin eğrilerinin ortalaması alınır; vektör 112 boyutlu.
Kareler modelin göreceği hâliyle kullanılır: sağ alt köşe maskeli (KARARLAR.md 22).

Her (veri seti, bölüm) ayrı dosyaya yazılır: veri/islenmis/video/fft/<veri seti>_<bölüm>_X.npy ve
aynı sıradaki video bilgileri <veri seti>_<bölüm>_bilgi.csv (dosya kimliği, etiket, alt küme,
üretici, çözünürlük). Dosyası olan parça atlanır. Test bölümleri yalnızca --test-kumeleri ile,
son ölçümde (Faz 6) çıkarılır.

Kullanım (proje kökünden):
    python araclar/video_oznitelik_cikar.py                     (train ve val)
    python araclar/video_oznitelik_cikar.py --sinir 200         (süre ölçmek için kısa deneme)
    python araclar/video_oznitelik_cikar.py --test-kumeleri     (yalnızca son ölçümde)
"""

import argparse
import time

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from deepfake_tespit.ayar import ARA_VERI_KLASORU, BOLUM_KLASORU, ISLENMIS_VERI_KLASORU, ayar_yukle
from deepfake_tespit.oznitelikler.video_oznitelik import video_spektrum_ozniteligi
from deepfake_tespit.veri_isleme.video.kareler import kose_maskele, seridi_oku

TABLO_KLASORU = ARA_VERI_KLASORU / "video"
KARE_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "kareler"
EGITIM_BOLUMLERI = ["train", "val"]
TEST_BOLUMLERI = ["test"]
ANAHTAR = ["dosya_id", "veri_seti"]
BILGI_SUTUNLARI = ["dosya_id", "etiket", "alt_kume", "uretici", "cozunurluk"]
# Paralel işlerde ilerlemenin kaç videoda bir yazılacağı
ILERLEME_ARALIGI = 2000


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Video öznitelik vektörlerini çıkarır.")
    ayristirici.add_argument("--sinir", type=int, default=None,
                             help="Her parçadan yalnızca ilk N videoyu işler (süre ölçmek için). "
                                  "Çıktı <tür>_deneme klasörüne yazılır.")
    ayristirici.add_argument("--test-kumeleri", action="store_true",
                             help="Train ve val yerine test bölümlerini çıkarır (son ölçüm).")
    return ayristirici.parse_args()


# Video tablolarını, kare şeritlerinin durumunu ve bölme listesini birleştirir; yalnızca kare
# şeridi olan videoları döndürür.
def videolari_oku():
    tablolar = pd.concat([pd.read_csv(TABLO_KLASORU / "celebdf_v2_tablo.csv"),
                          pd.read_csv(TABLO_KLASORU / "genvideo_tablo.csv")], ignore_index=True)
    # Tablodaki "bolum" resmi bölüm (train havuzu ya da test); asıl bölüm bölme listesinde.
    tablolar = tablolar.drop(columns="bolum")
    bolumler = pd.read_csv(BOLUM_KLASORU / "video_bolumleri.csv")[ANAHTAR + ["bolum"]]
    durumlar = pd.read_csv(TABLO_KLASORU / "kare_bilgileri.csv")[ANAHTAR + ["durum"]]
    videolar = tablolar.merge(bolumler, on=ANAHTAR).merge(durumlar, on=ANAHTAR)
    videolar["cozunurluk"] = (videolar["genislik"].astype(str) + "x"
                              + videolar["yukseklik"].astype(str))
    return videolar[videolar["durum"] == "tamam"]


# Bir videonun kare şeridini okuyup (gerekirse maskeleyip) FFT öznitelik vektörünü döndürür.
def video_isle(serit_yolu, boyut, maske):
    kareler = kose_maskele(seridi_oku(serit_yolu, boyut), maske)
    return video_spektrum_ozniteligi(kareler).astype(np.float32)


# Bir parçanın videolarını paralel işler; öznitelik matrisini döndürür. İşler gruplar hâlinde
# verilir ki aralarda ilerleme yazılabilsin.
def parca_isle(parca, boyut, maske, is_sayisi):
    yollar = [KARE_KLASORU / veri_seti / (dosya_id + ".jpg")
              for veri_seti, dosya_id in zip(parca["veri_seti"], parca["dosya_id"])]
    vektorler = []
    baslangic = time.time()
    with Parallel(n_jobs=is_sayisi) as paralel:
        for bas in range(0, len(yollar), ILERLEME_ARALIGI):
            grup = yollar[bas:bas + ILERLEME_ARALIGI]
            vektorler += paralel(delayed(video_isle)(yol, boyut, maske) for yol in grup)
            print("   ", len(vektorler), "/", len(yollar), "video | geçen süre (sn):",
                  round(time.time() - baslangic))
    return np.stack(vektorler)


# Ayarları okur; her (veri seti, bölüm) parçasının özniteliklerini çıkarıp kaydeder.
def main():
    secenekler = secenekleri_oku()
    kare_ayarlari = ayar_yukle("video_veri.yaml")["kareler"]
    oznitelik_ayarlari = ayar_yukle("video_klasik.yaml")["oznitelik"]
    boyut = kare_ayarlari["boyut"]
    maske = kare_ayarlari["filigran_maskesi"] if oznitelik_ayarlari["filigran_maskesi"] else 0
    veri_setleri = ayar_yukle("video_klasik.yaml")["veri_setleri"]
    bolumler = TEST_BOLUMLERI if secenekler.test_kumeleri else EGITIM_BOLUMLERI

    klasor_adi = oznitelik_ayarlari["tur"] + ("_deneme" if secenekler.sinir else "")
    cikti_klasoru = ISLENMIS_VERI_KLASORU / "video" / klasor_adi
    cikti_klasoru.mkdir(parents=True, exist_ok=True)

    # Klasördeki öznitelikler başka ayarlarla çıkarılmışsa karışmasın diye durur.
    kullanilan_ayarlar = {"oznitelik": oznitelik_ayarlari, "boyut": boyut, "maske": maske}
    ayar_yolu = cikti_klasoru / "ayarlar.yaml"
    if ayar_yolu.exists():
        with open(ayar_yolu, encoding="utf-8") as dosya:
            if yaml.safe_load(dosya) != kullanilan_ayarlar:
                raise ValueError("Klasördeki öznitelikler başka ayarlarla çıkarılmış: "
                                 + str(ayar_yolu) + ". Klasör silinmeli ya da ayar geri "
                                 "alınmalı.")
    else:
        with open(ayar_yolu, "w", encoding="utf-8") as dosya:
            yaml.safe_dump(kullanilan_ayarlar, dosya, allow_unicode=True, sort_keys=False)

    videolar = videolari_oku()
    print("Öznitelik:", klasor_adi, "| maske:", maske, "| bölümler:", bolumler)
    for veri_seti in veri_setleri:
        for bolum in bolumler:
            on_ek = veri_seti + "_" + bolum
            if (cikti_klasoru / (on_ek + "_X.npy")).exists():
                print(on_ek, "zaten var, atlanıyor")
                continue
            parca = videolar[(videolar["veri_seti"] == veri_seti)
                             & (videolar["bolum"] == bolum)].reset_index(drop=True)
            if secenekler.sinir:
                parca = parca.head(secenekler.sinir)
            print(on_ek, "|", len(parca), "video")
            baslangic = time.time()
            oznitelikler = parca_isle(parca, boyut, maske, kare_ayarlari["is_sayisi"])
            sure = time.time() - baslangic
            np.save(cikti_klasoru / (on_ek + "_X.npy"), oznitelikler)
            parca[BILGI_SUTUNLARI].to_csv(cikti_klasoru / (on_ek + "_bilgi.csv"), index=False)
            print("   ", oznitelikler.shape, "| süre (sn):", round(sure, 1),
                  "| video başına (ms):", round(1000 * sure / max(len(parca), 1), 1))

    print("Öznitelikler kaydedildi:", cikti_klasoru)


if __name__ == "__main__":
    main()
