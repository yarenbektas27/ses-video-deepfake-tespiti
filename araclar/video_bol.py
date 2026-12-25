"""Celeb-DF ve GenVideo videolarını train, val ve test bölümlerine ayırır ve listeyi
veri/bolumler/video_bolumleri.csv'ye yazar (PLAN.md 4.5, ayarlar: video_veri.yaml → bolme).

Celeb-DF'de bölme kişi bazlıdır; iki kişisi farklı taraflara düşen sahte videolar dışarıda
bırakılır. Script, train ile val'in ortak kişisi olmadığını denetler (varsa durur) ve resmi test
kümesindeki kişilerin train'de de geçip geçmediğini raporlar. GenVideo'da bölme video bazında
rastgeledir; SEINE ve ZeroScope testte kalır. Liste, okunamayanlar hariç tablolardaki bütün
videoları kapsar; kare ya da yüz şeridi olmayanlar eğitimde ayrıca elenir. Önce
araclar/video_hazirla.py çalıştırılır.

Bölme listesi zaten varsa eski videoların bölümleri korunur (PLAN.md 5.8e): Celeb-DF'nin bölümleri
önceki listeyle aynı çıkmazsa script durur; GenVideo'da yalnızca listede olmayan videolar bölünür
(üretici başına val_orani kadarı val). Böylece yeni bir üretici eklenince önceki sonuçlar ve seçilen
eşik geçerliliğini korur.

Kullanım (proje kökünden):
    python araclar/video_bol.py
"""

import pandas as pd

from deepfake_tespit.ayar import ARA_VERI_KLASORU, BOLUM_KLASORU, ayar_yukle
from deepfake_tespit.veri_isleme.video.bolme import (
    celebdf_bol,
    genvideo_bol,
    genvideo_yenileri_bol,
    video_kisileri,
)

TABLO_KLASORU = ARA_VERI_KLASORU / "video"
LISTE_YOLU = BOLUM_KLASORU / "video_bolumleri.csv"
SUTUNLAR = ["dosya_id", "veri_seti", "uretici", "etiket", "bolum"]


# Verilen bölümdeki videoların kişilerinin birleşimini döndürür.
def bolum_kisileri(tablo, bolum):
    secili = tablo[tablo["bolum"] == bolum]
    return set().union(*[video_kisileri(kimlik, kaynak) for kimlik, kaynak
                         in zip(secili["kimlik"], secili["kaynak_kimlik"])])


# Celeb-DF bölmesinin sızıntı denetimini yapar: train ile val'in ortak kişisi varsa hata verir.
# Resmi test kümesinin kişilerinden kaçının train'de de geçtiğini yazdırır.
def celebdf_denetle(tablo):
    train = bolum_kisileri(tablo, "train")
    val = bolum_kisileri(tablo, "val")
    test = bolum_kisileri(tablo, "test")
    if train & val:
        raise ValueError("Celeb-DF'de train ile val'in ortak kişisi var: "
                         + str(sorted(train & val)))
    unluler = {kisi for kisi in train | val | test if not kisi.startswith("yt")}
    print("Kişi sayısı (ünlü): train", len(train & unluler), "| val", len(val & unluler),
          "| test", len(test & unluler), "| train ile val'in ortak kişisi: 0")
    print("Resmi test kümesindeki ünlülerden train'de de geçen:", len(test & train & unluler),
          "/", len(test & unluler), "(resmi listeye dokunulmadı)")


# Önceki bölme listesini okur; liste yoksa None döndürür. Kimlikler metin olarak okunur.
def onceki_listeyi_oku():
    if not LISTE_YOLU.exists():
        return None
    return pd.read_csv(LISTE_YOLU, dtype={"dosya_id": str})


# Celeb-DF'nin yeni bölümlerini önceki listeyle karşılaştırır; tek bir video bile farklıysa ya da
# eksikse hata verir (Celeb-DF'nin tablosu değişmemeli).
def celebdf_degismedi_mi(celebdf, onceki):
    onceki_bolumler = onceki.loc[onceki["veri_seti"] == "celebdf_v2"].set_index("dosya_id")["bolum"]
    yeni_bolumler = celebdf.set_index("dosya_id")["bolum"]
    if not yeni_bolumler.sort_index().equals(onceki_bolumler.sort_index()):
        raise ValueError("Celeb-DF'nin bölümleri önceki bölme listesiyle aynı değil; önceki "
                         "sonuçlarla karşılaştırma bozulur.")
    print("Celeb-DF'nin bölümleri önceki listeyle aynı.")


# Bölüm x etiket ve üretici x bölüm dağılımlarını yazdırır.
def ozet_yaz(tablo, baslik):
    print("=" * 50)
    print(baslik)
    print("=" * 50)
    print("Bölüm x etiket (0 = gerçek, 1 = sahte):")
    print(pd.crosstab(tablo["bolum"], tablo["etiket"], margins=True, margins_name="toplam"))
    print("\nÜretici x bölüm:")
    print(pd.crosstab(tablo["uretici"], tablo["bolum"]))
    print()


# Tabloları okur, böler, denetler, özetler ve listeyi kaydeder.
def main():
    ayarlar = ayar_yukle("video_veri.yaml")["bolme"]
    onceki = onceki_listeyi_oku()
    celebdf = pd.read_csv(TABLO_KLASORU / "celebdf_v2_tablo.csv", dtype={"dosya_id": str})
    celebdf["bolum"] = celebdf_bol(celebdf, ayarlar["celebdf_val_kisi_orani"])
    ozet_yaz(celebdf, "celebdf_v2")
    celebdf_denetle(celebdf)
    if onceki is not None:
        celebdf_degismedi_mi(celebdf, onceki)

    genvideo = pd.read_csv(TABLO_KLASORU / "genvideo_tablo.csv", dtype={"dosya_id": str})
    if onceki is None:
        genvideo["bolum"] = genvideo_bol(genvideo, ayarlar["genvideo_val_orani"],
                                         ayarlar["genvideo_gercek_test_orani"])
    else:
        onceki_genvideo = onceki[onceki["veri_seti"] == "genvideo"]
        genvideo["bolum"] = genvideo_yenileri_bol(genvideo, onceki_genvideo,
                                                  ayarlar["genvideo_val_orani"])
        yeni = ~genvideo["dosya_id"].isin(onceki_genvideo["dosya_id"])
        print("\nGenVideo: önceki listedeki", len(onceki_genvideo), "videonun bölümü korundu,",
              int(yeni.sum()), "yeni video bölündü.")
    print()
    ozet_yaz(genvideo, "genvideo")

    BOLUM_KLASORU.mkdir(parents=True, exist_ok=True)
    pd.concat([celebdf[SUTUNLAR], genvideo[SUTUNLAR]]).to_csv(LISTE_YOLU, index=False)
    print("Bölüm listesi:", LISTE_YOLU)


if __name__ == "__main__":
    main()
