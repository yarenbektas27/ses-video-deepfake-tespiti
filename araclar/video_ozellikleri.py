"""GenVideo'dan çıkarılan videoların biçim bilgilerini ölçer ve klasör (üretici) başına özetler.

Gerçek ve sahte videolar çözünürlük, kare hızı, süre veya sıkıştırma bakımından belirgin biçimde
farklıysa model sahteliği değil bu farkları öğrenebilir (PLAN.md, Bölüm 6: biçim tuzağı). Her
videonun bilgisi veri/ara/video/'ya, klasör başına özet raporlar/metrikler/'e yazılır. Okunamayan
ve diskte bulunmayan videolar da sayılır.

Kullanım (proje kökünden):
    python araclar/video_ozellikleri.py
"""

import time

import pandas as pd

from deepfake_tespit.ayar import (
    ARA_VERI_KLASORU,
    BOLUM_KLASORU,
    RAPOR_KLASORU,
    VERI_KOKU,
    ayar_yukle,
)
from deepfake_tespit.veri_isleme.video.video_bilgisi import video_bilgisi_oku

SECIM_YOLU = BOLUM_KLASORU / "genvideo_secim.csv"
GENVIDEO_KLASORU = VERI_KOKU / "genvideo"
BILGI_YOLU = ARA_VERI_KLASORU / "video" / "genvideo_video_bilgileri.csv"
OZET_YOLU = RAPOR_KLASORU / "metrikler" / "genvideo_ozellik_ozeti.csv"
# Kaç videoda bir ilerleme satırı yazılacağı.
ILERLEME_ARALIGI = 2000
# Özette gösterilen en yaygın çözünürlük sayısı.
COZUNURLUK_SAYISI = 3
# Tam sayı sütunları; okunamayan videolarda boş kaldıkları için ondalığa dönmesinler.
TAM_SAYI_SUTUNLARI = ["genislik", "yukseklik", "kare_sayisi"]


# Seçim listesindeki her videonun bilgisini okur; tabloya durum sütunu (tamam, okunamadi, eksik)
# ekleyerek döndürür.
def bilgileri_oku(secim):
    satirlar = []
    baslangic = time.time()
    for sira, (klasor, dosya_adi) in enumerate(zip(secim["klasor"], secim["dosya_adi"]), 1):
        yol = GENVIDEO_KLASORU / klasor / dosya_adi
        satir = {"klasor": klasor, "dosya_adi": dosya_adi}
        if not yol.exists():
            satir["durum"] = "eksik"
        else:
            bilgi = video_bilgisi_oku(yol)
            satir["durum"] = "tamam" if bilgi else "okunamadi"
            satir.update(bilgi or {})
        satirlar.append(satir)
        if sira % ILERLEME_ARALIGI == 0:
            print("  ", sira, "/", len(secim), "| süre (dk):",
                  round((time.time() - baslangic) / 60, 1))
    tablo = pd.DataFrame(satirlar)
    for sutun in TAM_SAYI_SUTUNLARI:
        if sutun in tablo:
            tablo[sutun] = tablo[sutun].astype("Int64")
    return tablo


# En yaygın çözünürlükleri "genişlikxyükseklik (%pay)" biçiminde tek metne çevirir.
def cozunurluk_metni(grup):
    cozunurlukler = grup["genislik"].astype(str) + "x" + grup["yukseklik"].astype(str)
    paylar = cozunurlukler.value_counts(normalize=True).head(COZUNURLUK_SAYISI)
    return ", ".join(cozunurluk + " (%" + str(round(100 * pay)) + ")"
                     for cozunurluk, pay in paylar.items())


# Bir sütunun medyanını ve aralığını "medyan [en küçük–en büyük]" biçiminde döndürür; basamak 0
# ise değerler tam sayı yazılır.
def aralik_metni(degerler, basamak):
    if basamak == 0:
        return (str(int(round(degerler.median()))) + " [" + str(int(degerler.min())) + "–"
                + str(int(degerler.max())) + "]")
    return (str(round(degerler.median(), basamak)) + " [" + str(round(degerler.min(), basamak))
            + "–" + str(round(degerler.max(), basamak)) + "]")


# Her klasör için video sayısı, sorunlu video sayıları ve biçim bilgilerinin özetini çıkarır.
# Klasörler verilen sırayla (eğitim üreticileri, test üreticileri, gerçek) yazılır.
def ozetle(bilgiler, klasor_sirasi):
    satirlar = []
    for klasor in klasor_sirasi:
        grup = bilgiler[bilgiler["klasor"] == klasor]
        if grup.empty:
            continue
        tamam = grup[grup["durum"] == "tamam"]
        satirlar.append({
            "klasor": klasor,
            "video": len(grup),
            "okunamayan": int((grup["durum"] == "okunamadi").sum()),
            "eksik": int((grup["durum"] == "eksik").sum()),
            "cozunurluk": cozunurluk_metni(tamam),
            "kare_hizi": aralik_metni(tamam["kare_hizi"], 1),
            "sure_sn": aralik_metni(tamam["sure_sn"], 1),
            "kare_sayisi": aralik_metni(tamam["kare_sayisi"], 0),
            "boyut_mb": aralik_metni(tamam["boyut_mb"], 2),
            "bit_hizi_kbps": aralik_metni(tamam["bit_hizi_kbps"], 0),
            "kodek": ", ".join(tamam["kodek"].value_counts().index[:COZUNURLUK_SAYISI]),
        })
    return pd.DataFrame(satirlar)


# Seçim listesini okur, bilgileri ölçer, iki tabloyu kaydeder ve özeti yazdırır.
def main():
    secim = pd.read_csv(SECIM_YOLU)
    print("Video sayısı:", len(secim))
    bilgiler = bilgileri_oku(secim)
    BILGI_YOLU.parent.mkdir(parents=True, exist_ok=True)
    bilgiler.to_csv(BILGI_YOLU, index=False)

    ozet = ozetle(bilgiler, list(ayar_yukle("video_veri.yaml")["genvideo"]["arsivler"]))
    OZET_YOLU.parent.mkdir(parents=True, exist_ok=True)
    ozet.to_csv(OZET_YOLU, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(ozet.to_string(index=False))
    print("Video bilgileri:", BILGI_YOLU)
    print("Özet:", OZET_YOLU)


if __name__ == "__main__":
    main()
