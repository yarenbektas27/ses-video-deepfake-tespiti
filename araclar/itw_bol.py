"""In-the-Wild'ı konuşmacıya göre geliştirme ve test yarılarına böler, listeleri kaydeder.

Geliştirme yarısı seçenekler arasında karar vermek için, test yarısı son modelleri bir kez ölçmek
için kullanılır (PLAN.md, Faz 3B).

Kullanım (proje kökünden):
    python araclar/itw_bol.py
"""

from deepfake_tespit.ayar import BOLUM_KLASORU, ETIKET_GERCEK
from deepfake_tespit.veri_isleme.bolme import TARAFLAR, konusmaci_bazli_bol
from deepfake_tespit.veri_isleme.ses.veri_kumesi import tablo_oku

SUTUNLAR = ["dosya_id", "konusmaci", "etiket"]


# Tabloyu böler, her yarıyı CSV olarak kaydeder ve iki yarının özetini yazar.
def main():
    tablo = tablo_oku("in_the_wild", "test")
    atamalar = konusmaci_bazli_bol(tablo)
    tablo["taraf"] = tablo["konusmaci"].map(atamalar)

    BOLUM_KLASORU.mkdir(parents=True, exist_ok=True)
    for taraf in TARAFLAR:
        yari = tablo[tablo["taraf"] == taraf]
        yari[SUTUNLAR].to_csv(BOLUM_KLASORU / ("in_the_wild_" + taraf + ".csv"), index=False)
        gercek_orani = (yari["etiket"] == ETIKET_GERCEK).mean()
        print(taraf, "| konuşmacı:", yari["konusmaci"].nunique(), "| kayıt:", len(yari),
              "| pay: %" + str(round(100 * len(yari) / len(tablo), 1)),
              "| gerçek oranı: %" + str(round(100 * gercek_orani, 1)))

    ortak = set(tablo.loc[tablo["taraf"] == TARAFLAR[0], "konusmaci"]) & set(
        tablo.loc[tablo["taraf"] == TARAFLAR[1], "konusmaci"])
    print("İki tarafta birden olan konuşmacı:", len(ortak))
    print("Listeler kaydedildi:", BOLUM_KLASORU)


if __name__ == "__main__":
    main()
