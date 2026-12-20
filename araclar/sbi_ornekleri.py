"""SBI'ın ürettiği örnekleri gözle kontrol etmek için bir grafik çizer (PLAN.md 5.3).

Celeb-DF train'inden rastgele seçilen gerçek videoların yüz şeritlerinde ilk kare alınır; her
video için dört görüntü yan yana: asıl kare, SBI'ın birinci kopyası, ikisinin farkı (3 kat
büyütülmüş) ve harmanlama maskesi. Kopyalar öznitelik çıkarmadakiyle aynı parametrelerle
üretilir (aynı video kimliği ve kopya numarası). Harmanlama sınırının yüzün içinde kalıp
kalmadığına, renk farkının fazla göze batıp batmadığına bakmak için.

Kullanım (proje kökünden):
    python araclar/sbi_ornekleri.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from deepfake_tespit.ayar import (  # noqa: E402
    ARA_VERI_KLASORU,
    BOLUM_KLASORU,
    ETIKET_GERCEK,
    ISLENMIS_VERI_KLASORU,
    RAPOR_KLASORU,
    TOHUM,
    ayar_yukle,
)
from deepfake_tespit.veri_isleme.video.kareler import seridi_oku  # noqa: E402
from deepfake_tespit.veri_isleme.video.sbi import (  # noqa: E402
    harmanlama_maskesi,
    kareleri_harmanla,
    sbi_parametreleri,
    sbi_ureteci,
)

ORNEK_SAYISI = 6
YUZ_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "yuzler" / "celebdf_v2"
GRAFIK_YOLU = RAPOR_KLASORU / "grafikler" / "sbi_ornekleri.png"
SUTUN_ADLARI = ["Asıl kare", "SBI (kopya 1)", "Fark (x3)", "Maske"]


# Celeb-DF train'inde yüz şeridi olan gerçek videolardan rastgele (tohumlu) örnekler seçer.
def ornekleri_sec():
    bolumler = pd.read_csv(BOLUM_KLASORU / "video_bolumleri.csv")
    yuzler = pd.read_csv(ARA_VERI_KLASORU / "video" / "yuz_bilgileri.csv")
    adaylar = bolumler[(bolumler["veri_seti"] == "celebdf_v2") & (bolumler["bolum"] == "train")
                       & (bolumler["etiket"] == ETIKET_GERCEK)]
    tamam = yuzler[(yuzler["veri_seti"] == "celebdf_v2") & (yuzler["durum"] == "tamam")]
    adaylar = adaylar[adaylar["dosya_id"].isin(tamam["dosya_id"])]
    return adaylar.sample(ORNEK_SAYISI, random_state=TOHUM)["dosya_id"].tolist()


# Seçilen videoların asıl karesini, SBI kopyasını, farkını ve maskesini bir ızgarada çizer.
def main():
    boyut = ayar_yukle("video_veri.yaml")["kareler"]["boyut"]
    sbi_ayarlari = ayar_yukle("video_clip.yaml")["sbi"]
    secilenler = ornekleri_sec()
    sekil, eksenler = plt.subplots(len(secilenler), len(SUTUN_ADLARI),
                                   figsize=(2.2 * len(SUTUN_ADLARI), 2.2 * len(secilenler)))
    for satir, dosya_id in enumerate(secilenler):
        kareler = seridi_oku(YUZ_KLASORU / (dosya_id + ".jpg"), boyut)[:1]
        parametreler = sbi_parametreleri(sbi_ureteci(dosya_id, 1), sbi_ayarlari)
        harmanlanmis = kareleri_harmanla(kareler, parametreler)
        fark = np.clip(3 * np.abs(harmanlanmis[0].astype(int) - kareler[0].astype(int)), 0, 255)
        gorseller = [kareler[0], harmanlanmis[0], fark.astype(np.uint8),
                     harmanlama_maskesi(boyut, parametreler)]
        for sutun, gorsel in enumerate(gorseller):
            eksen = eksenler[satir, sutun]
            eksen.imshow(gorsel, cmap="gray" if gorsel.ndim == 2 else None, vmin=0,
                         vmax=1 if gorsel.ndim == 2 else None)
            eksen.set_xticks([])
            eksen.set_yticks([])
            if satir == 0:
                eksen.set_title(SUTUN_ADLARI[sutun], fontsize=9)
        eksenler[satir, 0].set_ylabel(dosya_id + "\n" + parametreler["frekans"] + ", oran "
                                      + str(parametreler["oran"]), fontsize=7)
    GRAFIK_YOLU.parent.mkdir(parents=True, exist_ok=True)
    sekil.savefig(GRAFIK_YOLU, dpi=150, bbox_inches="tight")
    print("Grafik:", GRAFIK_YOLU)


if __name__ == "__main__":
    main()
