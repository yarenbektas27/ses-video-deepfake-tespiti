"""Video tablolarındaki biçim bilgilerini (çözünürlük, kare hızı, süre, bit hızı) alt küme başına
özetler.

Gerçek ve sahte videolar bu bakımlardan belirgin biçimde farklıysa model sahteliği değil bu farkları
öğrenebilir (PLAN.md, Bölüm 6: biçim tuzağı). Özet raporlar/metrikler/'e yazılır; tablolara
alınmayan okunamayan videolar da sayılır. Önce araclar/video_hazirla.py çalıştırılır.

Kullanım (proje kökünden):
    python araclar/video_ozellikleri.py
"""

import pandas as pd

from deepfake_tespit.ayar import ARA_VERI_KLASORU, RAPOR_KLASORU, ayar_yukle
from deepfake_tespit.veri_isleme.video.tablo import CELEBDF_KLASORLERI

TABLO_KLASORU = ARA_VERI_KLASORU / "video"
OKUNAMAYAN_YOLU = TABLO_KLASORU / "okunamayan_videolar.csv"
OZET_YOLU = RAPOR_KLASORU / "metrikler" / "video_ozellik_ozeti.csv"
VERI_SETLERI = ["celebdf_v2", "genvideo"]
# Özette gösterilen en yaygın çözünürlük ve kodek sayısı.
EN_YAYGIN_SAYISI = 3


# En yaygın çözünürlükleri "genişlikxyükseklik (%pay)" biçiminde tek metne çevirir.
def cozunurluk_metni(grup):
    cozunurlukler = grup["genislik"].astype(str) + "x" + grup["yukseklik"].astype(str)
    paylar = cozunurlukler.value_counts(normalize=True).head(EN_YAYGIN_SAYISI)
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


# Her alt küme için video ve okunamayan video sayısını ve biçim bilgilerinin özetini çıkarır.
# Alt kümeler verilen sırayla yazılır.
def ozetle(tablo, okunamayanlar, alt_kume_sirasi):
    satirlar = []
    for veri_seti, alt_kume in alt_kume_sirasi:
        grup = tablo[(tablo["veri_seti"] == veri_seti) & (tablo["alt_kume"] == alt_kume)]
        if grup.empty:
            continue
        okunamayan = okunamayanlar[(okunamayanlar["veri_seti"] == veri_seti)
                                   & (okunamayanlar["alt_kume"] == alt_kume)]
        satirlar.append({
            "veri_seti": veri_seti,
            "alt_kume": alt_kume,
            "etiket": int(grup["etiket"].iloc[0]),
            "video": len(grup),
            "okunamayan": len(okunamayan),
            "cozunurluk": cozunurluk_metni(grup),
            "kare_hizi": aralik_metni(grup["kare_hizi"], 1),
            "sure_sn": aralik_metni(grup["sure_sn"], 1),
            "kare_sayisi": aralik_metni(grup["kare_sayisi"], 0),
            "boyut_mb": aralik_metni(grup["boyut_mb"], 2),
            "bit_hizi_kbps": aralik_metni(grup["bit_hizi_kbps"], 0),
            "kodek": ", ".join(grup["kodek"].value_counts().index[:EN_YAYGIN_SAYISI]),
        })
    return pd.DataFrame(satirlar)


# Tabloları okur, özeti kaydeder ve yazdırır.
def main():
    tablo = pd.concat([pd.read_csv(TABLO_KLASORU / (veri_seti + "_tablo.csv"))
                       for veri_seti in VERI_SETLERI])
    okunamayanlar = pd.read_csv(OKUNAMAYAN_YOLU)
    # Celeb-DF klasörleri, sonra GenVideo'nun eğitim üreticileri, test üreticileri ve gerçekleri.
    alt_kume_sirasi = ([("celebdf_v2", klasor) for klasor in CELEBDF_KLASORLERI]
                       + [("genvideo", klasor) for klasor
                          in ayar_yukle("video_veri.yaml")["genvideo"]["arsivler"]])
    ozet = ozetle(tablo, okunamayanlar, alt_kume_sirasi)

    OZET_YOLU.parent.mkdir(parents=True, exist_ok=True)
    ozet.to_csv(OZET_YOLU, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(ozet.to_string(index=False))
    print("Özet:", OZET_YOLU)


if __name__ == "__main__":
    main()
