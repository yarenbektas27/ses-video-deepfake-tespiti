"""Video bölmesinin sızıntısız (Celeb-DF'de train ile val'in ortak kişisi yok), resmi test
kümelerine dokunmayan, oranlara uyan ve tekrarlanabilir olduğunu, Celeb-DF'ye benzeyen sahte
tablolarla doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pandas as pd
import pytest

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.veri_isleme.video.bolme import (
    DISLANDI,
    celebdf_bol,
    genvideo_bol,
    video_kisileri,
)

UNLU_SAYISI = 20
YOUTUBE_SAYISI = 30
VAL_ORANI = 0.2


# Celeb-DF'ye benzeyen tablo: her ünlünün 5 gerçek videosu, rastgele ünlü çiftlerinden 300 sahte,
# 30 YouTube videosu; ilk 10 sahte ve ilk 5 gerçek resmi testte.
def celebdf_ornegi():
    uretec = np.random.default_rng(0)
    satirlar = []
    for unlu in range(UNLU_SAYISI):
        for video in range(5):
            satirlar.append(("id" + str(unlu) + "_000" + str(video), "id" + str(unlu), "",
                             ETIKET_GERCEK))
    for numara in range(300):
        hedef, kaynak = uretec.choice(UNLU_SAYISI, size=2, replace=False)
        satirlar.append(("id" + str(hedef) + "_id" + str(kaynak) + "_" + str(numara),
                         "id" + str(hedef), "id" + str(kaynak), ETIKET_SAHTE))
    for video in range(YOUTUBE_SAYISI):
        satirlar.append(("yt" + str(video), "yt" + str(video), "", ETIKET_GERCEK))
    tablo = pd.DataFrame(satirlar, columns=["dosya_id", "kimlik", "kaynak_kimlik", "etiket"])
    tablo["bolum"] = "train"
    tablo.loc[:4, "bolum"] = "test"
    tablo.loc[UNLU_SAYISI * 5:UNLU_SAYISI * 5 + 9, "bolum"] = "test"
    return tablo


# Bölümdeki videoların kişilerinin birleşimini döndürür.
def kisiler(tablo, bolumler, bolum):
    secili = tablo[bolumler == bolum]
    return set().union(*[video_kisileri(kimlik, kaynak) for kimlik, kaynak
                         in zip(secili["kimlik"], secili["kaynak_kimlik"])])


def test_celebdf_train_ile_val_ortak_kisi_icermez():
    tablo = celebdf_ornegi()
    bolumler = celebdf_bol(tablo, VAL_ORANI, tohum=1)
    assert not kisiler(tablo, bolumler, "train") & kisiler(tablo, bolumler, "val")
    # Karışık sahteler dışarıda: her birinin bir kişisi train'de, öteki val'de.
    val_kisileri = kisiler(tablo, bolumler, "val")
    for _, satir in tablo[bolumler == DISLANDI].iterrows():
        assert satir["kimlik"] in val_kisileri or satir["kaynak_kimlik"] in val_kisileri
    assert (bolumler == "train").sum() > (bolumler == "val").sum() > 0


def test_celebdf_unlu_ve_youtube_ayri_ayri_orana_gore_secilir():
    tablo = celebdf_ornegi()
    val_kisileri = kisiler(tablo, celebdf_bol(tablo, VAL_ORANI, tohum=1), "val")
    val_unluler = {kisi for kisi in val_kisileri if kisi.startswith("id")}
    val_youtube = {kisi for kisi in val_kisileri if kisi.startswith("yt")}
    assert len(val_unluler) == UNLU_SAYISI * VAL_ORANI
    assert len(val_youtube) == YOUTUBE_SAYISI * VAL_ORANI


def test_celebdf_resmi_test_degismez_ve_bolme_tekrarlanabilir():
    tablo = celebdf_ornegi()
    bolumler = celebdf_bol(tablo, VAL_ORANI, tohum=1)
    assert ((bolumler == "test") == (tablo["bolum"] == "test")).all()
    karisik = tablo.sample(frac=1, random_state=3)
    assert celebdf_bol(karisik, VAL_ORANI, tohum=1).sort_index().equals(bolumler)


# GenVideo'ya benzeyen tablo: 1.000 gerçek, iki eğitim üreticisinden 400'er, bir test üreticisinden
# 300 video.
def genvideo_ornegi():
    satirlar = [("real_" + str(numara), "gercek", ETIKET_GERCEK, "train") for numara in range(1000)]
    for uretici, bolum, sayi in [("SVD", "train", 400), ("Latte", "train", 400),
                                 ("SEINE", "test", 300)]:
        satirlar += [(uretici + "_" + str(numara), uretici, ETIKET_SAHTE, bolum)
                     for numara in range(sayi)]
    return pd.DataFrame(satirlar, columns=["dosya_id", "uretici", "etiket", "bolum"])


def test_genvideo_oranlari_ve_test_ureticisi():
    tablo = genvideo_ornegi()
    bolumler = genvideo_bol(tablo, val_orani=0.15, gercek_test_orani=0.15, tohum=1)
    gercek = tablo["etiket"] == ETIKET_GERCEK
    assert bolumler[gercek].value_counts().to_dict() == {"train": 700, "val": 150, "test": 150}
    egitim_sahte = tablo["uretici"].isin(["SVD", "Latte"])
    assert bolumler[egitim_sahte].value_counts().to_dict() == {"train": 680, "val": 120}
    assert (bolumler[tablo["uretici"] == "SEINE"] == "test").all()


def test_genvideo_bolmesi_tekrarlanabilir_ve_siradan_bagimsiz():
    tablo = genvideo_ornegi()
    bolumler = genvideo_bol(tablo, 0.15, 0.15, tohum=1)
    karisik = tablo.sample(frac=1, random_state=3)
    assert genvideo_bol(karisik, 0.15, 0.15, tohum=1).sort_index().equals(bolumler)
    assert not genvideo_bol(tablo, 0.15, 0.15, tohum=2).equals(bolumler)


@pytest.mark.parametrize("kaynak, beklenen", [("", {"id1"}), (float("nan"), {"id1"}),
                                              ("id2", {"id1", "id2"})])
def test_video_kisileri(kaynak, beklenen):
    assert video_kisileri("id1", kaynak) == beklenen
