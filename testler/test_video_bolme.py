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
    genvideo_yenileri_bol,
    kinetics_bol,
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


# Örnek tabloya yeni bir eğitim üreticisi (400 video) ve yeni bir test üreticisi (100 video)
# ekler.
def yeni_ureticili(tablo):
    satirlar = [("VideoCrafter_" + str(numara), "VideoCrafter", ETIKET_SAHTE, "train")
                for numara in range(400)]
    satirlar += [("YeniTest_" + str(numara), "YeniTest", ETIKET_SAHTE, "test")
                 for numara in range(100)]
    yeni = pd.DataFrame(satirlar, columns=["dosya_id", "uretici", "etiket", "bolum"])
    return pd.concat([tablo, yeni], ignore_index=True)


def test_genvideo_yenileri_bol_eski_videolarin_yerini_korur():
    tablo = genvideo_ornegi()
    onceki = tablo.assign(bolum=genvideo_bol(tablo, 0.15, 0.15, tohum=1))
    genis = yeni_ureticili(tablo)
    bolumler = genvideo_yenileri_bol(genis, onceki, 0.15, tohum=1)
    assert bolumler[:len(tablo)].equals(onceki["bolum"])
    yeni_egitim = genis["uretici"] == "VideoCrafter"
    assert bolumler[yeni_egitim].value_counts().to_dict() == {"train": 340, "val": 60}
    assert (bolumler[genis["uretici"] == "YeniTest"] == "test").all()
    bastan = genvideo_bol(genis, 0.15, 0.15, tohum=1)
    assert not bastan[:len(tablo)].equals(onceki["bolum"])


def test_genvideo_yenileri_bol_siradan_bagimsiz_ve_hatalari_yakalar():
    tablo = genvideo_ornegi()
    onceki = tablo.assign(bolum=genvideo_bol(tablo, 0.15, 0.15, tohum=1))
    genis = yeni_ureticili(tablo)
    bolumler = genvideo_yenileri_bol(genis, onceki, 0.15, tohum=1)
    karisik = genis.sample(frac=1, random_state=3)
    assert genvideo_yenileri_bol(karisik, onceki, 0.15, tohum=1).sort_index().equals(bolumler)
    with pytest.raises(ValueError):
        genvideo_yenileri_bol(genis.iloc[1:], onceki, 0.15, tohum=1)
    yeni_gercek = pd.DataFrame([("real_yeni", "gercek", ETIKET_GERCEK, "train")],
                               columns=genis.columns)
    with pytest.raises(ValueError):
        genvideo_yenileri_bol(pd.concat([genis, yeni_gercek], ignore_index=True), onceki, 0.15)


@pytest.mark.parametrize("kaynak, beklenen", [("", {"id1"}), (float("nan"), {"id1"}),
                                              ("id2", {"id1", "id2"})])
def test_video_kisileri(kaynak, beklenen):
    assert video_kisileri("id1", kaynak) == beklenen


# Kinetics düzeninde küçük bir tablo: her YouTube videosundan iki klip.
def kinetics_tablosu_kur(kimlik_sayisi):
    kimlikler = ["yt" + str(numara) for numara in range(kimlik_sayisi)]
    return pd.DataFrame({"dosya_id": [kimlik + "_" + str(parca) for kimlik in kimlikler
                                      for parca in range(2)],
                         "kimlik": [kimlik for kimlik in kimlikler for _ in range(2)]})


def test_kinetics_bol_ayni_youtube_videosu_ayni_tarafta_ve_oran_dogru():
    tablo = kinetics_tablosu_kur(40)
    bolumler = kinetics_bol(tablo, 0.25)
    assert set(bolumler) == {"train", "val"}
    assert tablo.assign(bolum=bolumler).groupby("kimlik")["bolum"].nunique().max() == 1
    assert tablo.loc[bolumler == "val", "kimlik"].nunique() == 10


def test_kinetics_bol_tablonun_sirasindan_bagimsiz_ve_tekrarlanabilir():
    tablo = kinetics_tablosu_kur(30)
    karisik = tablo.sample(frac=1, random_state=3)
    ilk = dict(zip(tablo["dosya_id"], kinetics_bol(tablo, 0.2)))
    ikinci = dict(zip(karisik["dosya_id"], kinetics_bol(karisik, 0.2)))
    assert ilk == ikinci
    assert ilk == dict(zip(tablo["dosya_id"], kinetics_bol(tablo, 0.2)))
