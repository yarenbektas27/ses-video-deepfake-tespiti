"""Celeb-DF v2 ve GenVideo'nun video tablolarını oluşturur, her videonun biçim bilgisini ekler ve
veri/ara/video/ altına kaydeder.

Okunamayan videolar (bozuk dosya, OpenCV'nin açamadığı kodek) tabloya girmez; ayrı bir listeye
yazılır. Diskte bulunmayan video varsa script durur. Her video açılıp bilgisi okunduğu için birkaç
dakika sürer.

--veri-seti msrvtt ile yalnızca MSR-VTT'nin tablosu (msrvtt_tablo.csv) oluşturulur; okunamayan
videoları okunamayan_videolar_msrvtt.csv'ye yazılır, ötekilerin tablolarına ve listesine
dokunulmaz. MSR-VTT eğitimde kullanılmıyor (PLAN.md 5.8g).

Kullanım (proje kökünden):
    python araclar/video_hazirla.py
    python araclar/video_hazirla.py --veri-seti msrvtt
"""

import argparse
import time

import pandas as pd

from deepfake_tespit.ayar import ARA_VERI_KLASORU, BOLUM_KLASORU, VERI_KOKU, ayar_yukle
from deepfake_tespit.veri_isleme.video.tablo import (
    MSRVTT,
    celebdf_tablosu,
    genvideo_tablosu,
    msrvtt_tablosu,
)
from deepfake_tespit.veri_isleme.video.video_bilgisi import bilgileri_oku

CIKTI_KLASORU = ARA_VERI_KLASORU / "video"
OKUNAMAYAN_ADI = "okunamayan_videolar"
GENVIDEO_SECIM_YOLU = BOLUM_KLASORU / "genvideo_secim.csv"
ILERLEME_ARALIGI = 2000


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Video tablolarını oluşturur.")
    ayristirici.add_argument("--veri-seti", choices=[MSRVTT],
                             help="Yalnızca bu ayrı veri setinin tablosu; ötekilere dokunulmaz.")
    return ayristirici.parse_args()


# Tablodaki her videonun biçim bilgisini ekler; okunabilen videolarla okunamayanları ayrı döndürür.
# Diskte bulunmayan video varsa hata verir.
def bilgileri_ekle(tablo):
    baslangic = time.time()
    bilgiler = bilgileri_oku([VERI_KOKU / yol for yol in tablo["yol"]], ILERLEME_ARALIGI, print)
    print("   süre (dk):", round((time.time() - baslangic) / 60, 1))
    tablo = pd.concat([tablo.reset_index(drop=True), bilgiler], axis=1)

    eksikler = tablo.loc[tablo["durum"] == "eksik", "yol"]
    if len(eksikler):
        raise FileNotFoundError(str(len(eksikler)) + " video diskte yok, örneğin: "
                                + str(list(eksikler[:5])))
    okunamayanlar = tablo.loc[tablo["durum"] != "tamam",
                              ["veri_seti", "alt_kume", "dosya_id", "yol", "durum"]]
    okunabilenler = tablo[tablo["durum"] == "tamam"].drop(columns="durum")
    return okunabilenler.reset_index(drop=True), okunamayanlar


# Tablonun video, kimlik ve okunamayan video sayılarını, bölüm x etiket ve üretici x bölüm
# dağılımlarını yazdırır.
def ozet_yaz(tablo, okunamayanlar, baslik):
    print("=" * 50)
    print(baslik)
    print("=" * 50)
    print("Video:", len(tablo), "| kimlik:", tablo["kimlik"].nunique(),
          "| okunamayan (tabloya alınmadı):", len(okunamayanlar))
    print("\nBölüm x etiket (0 = gerçek, 1 = sahte):")
    print(pd.crosstab(tablo["bolum"], tablo["etiket"]))
    print("\nÜretici x bölüm:")
    print(pd.crosstab(tablo["uretici"], tablo["bolum"]))
    if len(okunamayanlar):
        print("\nOkunamayan videolar (alt küme):")
        print(okunamayanlar["alt_kume"].value_counts().to_string())
    print()


# Veri setlerinin tablolarını oluşturur, bilgileri ekler, özetler ve kaydeder. Seçenek yoksa
# Celeb-DF ve GenVideo; --veri-seti msrvtt ile yalnızca MSR-VTT.
def main():
    secenekler = secenekleri_oku()
    if secenekler.veri_seti == MSRVTT:
        tablolar = {MSRVTT: msrvtt_tablosu()}
        okunamayan_yolu = CIKTI_KLASORU / (OKUNAMAYAN_ADI + "_" + MSRVTT + ".csv")
    else:
        genvideo_ayarlari = ayar_yukle("video_veri.yaml")["genvideo"]
        tablolar = {
            "celebdf_v2": celebdf_tablosu(),
            "genvideo": genvideo_tablosu(pd.read_csv(GENVIDEO_SECIM_YOLU),
                                         genvideo_ayarlari["test_ureticileri"]),
        }
        okunamayan_yolu = CIKTI_KLASORU / (OKUNAMAYAN_ADI + ".csv")
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    tum_okunamayanlar = []
    for veri_seti, tablo in tablolar.items():
        print(veri_seti, "|", len(tablo), "videonun bilgisi okunuyor")
        tablo, okunamayanlar = bilgileri_ekle(tablo)
        ozet_yaz(tablo, okunamayanlar, veri_seti)
        tablo.to_csv(CIKTI_KLASORU / (veri_seti + "_tablo.csv"), index=False)
        tum_okunamayanlar.append(okunamayanlar)
    pd.concat(tum_okunamayanlar).to_csv(okunamayan_yolu, index=False)
    print("Tablolar kaydedildi:", CIKTI_KLASORU)


if __name__ == "__main__":
    main()
