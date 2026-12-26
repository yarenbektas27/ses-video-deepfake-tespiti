"""Celeb-DF, GenVideo, MSR-VTT ve Kinetics tablolarının etiket, bölüm ve kimlik sütunlarını, geçici
klasörde oluşturulan küçük düzenlerle doğrular.

Kullanım (proje kökünden):
    pytest
"""

import pandas as pd
import pytest

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.veri_isleme.video.tablo import (
    KINETICS,
    MSRVTT,
    MSRVTT_BOLUMU,
    TABLO_SUTUNLARI,
    celebdf_kimlikleri,
    celebdf_tablosu,
    genvideo_tablosu,
    kinetics_kimligi,
    kinetics_tablosu,
    msrvtt_tablosu,
)

CELEBDF_DOSYALARI = {
    "Celeb-real": ["id0_0000.mp4", "id1_0000.mp4"],
    "YouTube-real": ["00000.mp4", "00001.mp4"],
    "Celeb-synthesis": ["id0_id1_0000.mp4", "id1_id0_0000.mp4"],
}
# Celeb-DF'nin kendi biçimi: 1 gerçek, 0 sahte.
TEST_LISTESI = ["1 YouTube-real/00001.mp4", "1 Celeb-real/id1_0000.mp4",
                "0 Celeb-synthesis/id1_id0_0000.mp4"]


# Geçici klasörde Celeb-DF düzeni kurar (videolar boş dosya; tablo içeriklerini okumuyor).
def celebdf_kur(veri_koku, test_listesi=TEST_LISTESI):
    kok = veri_koku / "celebdf_v2"
    for klasor, adlar in CELEBDF_DOSYALARI.items():
        (kok / klasor).mkdir(parents=True)
        for ad in adlar:
            (kok / klasor / ad).touch()
    (kok / "List_of_testing_videos.txt").write_text("\n".join(test_listesi) + "\n")


def test_celebdf_etiketleri_bolumleri_ve_kimlikleri(tmp_path):
    celebdf_kur(tmp_path)
    tablo = celebdf_tablosu(tmp_path).set_index("dosya_id")
    assert list(tablo.reset_index().columns) == TABLO_SUTUNLARI
    assert len(tablo) == 6
    assert (tablo.loc[["id0_0000", "00000"], "etiket"] == ETIKET_GERCEK).all()
    assert (tablo.loc[["id0_id1_0000", "id1_id0_0000"], "etiket"] == ETIKET_SAHTE).all()
    assert set(tablo.index[tablo["bolum"] == "test"]) == {"00001", "id1_0000", "id1_id0_0000"}
    assert tablo.loc["id0_id1_0000", ["kimlik", "kaynak_kimlik"]].tolist() == ["id0", "id1"]
    assert tablo.loc["id0_0000", "yol"] == "celebdf_v2/Celeb-real/id0_0000.mp4"
    assert tablo.loc["id0_id1_0000", "sahte_turu"] == "yuz"


def test_celebdf_listedeki_etiket_klasorle_celisirse_hata_verir(tmp_path):
    celebdf_kur(tmp_path, ["0 Celeb-real/id1_0000.mp4"])
    with pytest.raises(ValueError):
        celebdf_tablosu(tmp_path)


def test_celebdf_listedeki_video_diskte_yoksa_hata_verir(tmp_path):
    celebdf_kur(tmp_path, TEST_LISTESI + ["0 Celeb-synthesis/id9_id8_0000.mp4"])
    with pytest.raises(FileNotFoundError):
        celebdf_tablosu(tmp_path)


def test_celebdf_kimlikleri():
    assert celebdf_kimlikleri("Celeb-real", "id12_0003") == ("id12", "")
    assert celebdf_kimlikleri("Celeb-synthesis", "id12_id5_0003") == ("id12", "id5")
    assert celebdf_kimlikleri("YouTube-real", "00042") == ("yt00042", "")


def test_genvideo_etiketleri_ve_bolumleri():
    secim = pd.DataFrame({"klasor": ["SVD", "SEINE", "gercek"],
                          "dosya_adi": ["SVD_1.mp4", "SEINE_2.mp4", "real_3.mp4"]})
    tablo = genvideo_tablosu(secim, test_ureticileri=["SEINE"]).set_index("dosya_id")
    assert list(tablo.reset_index().columns) == TABLO_SUTUNLARI
    assert tablo["etiket"].to_dict() == {"SVD_1": ETIKET_SAHTE, "SEINE_2": ETIKET_SAHTE,
                                         "real_3": ETIKET_GERCEK}
    assert tablo["bolum"].to_dict() == {"SVD_1": "train", "SEINE_2": "test", "real_3": "train"}
    assert tablo.loc["SVD_1", "yol"] == "genvideo/SVD/SVD_1.mp4"
    assert tablo.loc["real_3", "sahte_turu"] == "gercek"
    assert (tablo["kimlik"] == tablo.index).all()


def test_genvideo_tekrar_eden_dosya_kimligi_hata_verir():
    secim = pd.DataFrame({"klasor": ["SVD", "pika"], "dosya_adi": ["v_1.mp4", "v_1.mp4"]})
    with pytest.raises(ValueError):
        genvideo_tablosu(secim, test_ureticileri=[])


def test_msrvtt_tablosu_alt_klasorleri_tarar_gizli_dosyalari_almaz(tmp_path):
    for goreli in ["MSRVTT/videos/video1.mp4", "MSRVTT/videos/video0.mp4",
                   "__MACOSX/MSRVTT/videos/._video0.mp4", "MSRVTT/aciklama.json"]:
        yol = tmp_path / MSRVTT / goreli
        yol.parent.mkdir(parents=True, exist_ok=True)
        yol.touch()
    tablo = msrvtt_tablosu(tmp_path)
    assert list(tablo.columns) == TABLO_SUTUNLARI
    assert tablo["dosya_id"].tolist() == ["video0", "video1"]
    assert tablo["yol"].tolist() == ["msrvtt/MSRVTT/videos/video0.mp4",
                                     "msrvtt/MSRVTT/videos/video1.mp4"]
    assert (tablo["etiket"] == ETIKET_GERCEK).all()
    assert (tablo["bolum"] == MSRVTT_BOLUMU).all()
    assert (tablo["veri_seti"] == MSRVTT).all()
    assert tablo["kimlik"].tolist() == tablo["dosya_id"].tolist()


def test_msrvtt_tablosu_video_yoksa_hata_verir(tmp_path):
    (tmp_path / MSRVTT).mkdir()
    with pytest.raises(FileNotFoundError):
        msrvtt_tablosu(tmp_path)


def test_msrvtt_tablosu_ayni_ad_iki_klasorde_varsa_hata_verir(tmp_path):
    for goreli in ["a/video0.mp4", "b/video0.mp4"]:
        yol = tmp_path / MSRVTT / goreli
        yol.parent.mkdir(parents=True, exist_ok=True)
        yol.touch()
    with pytest.raises(ValueError):
        msrvtt_tablosu(tmp_path)


def test_kinetics_kimligi_sondaki_iki_sayiyi_atar():
    assert kinetics_kimligi("-3B32lodo2M_000059_000069") == "-3B32lodo2M"
    assert kinetics_kimligi("ab_cd_ef12345_000001_000011") == "ab_cd_ef12345"
    assert kinetics_kimligi("video_12") == "video_12"
    assert kinetics_kimligi("_000001_000011") == "_000001_000011"


def test_kinetics_tablosu_kimlik_youtube_videosu_ve_hepsi_train(tmp_path):
    for goreli in ["part_0/aaa_000001_000011.mp4", "part_1/aaa_000020_000030.mp4",
                   "part_1/bbb_000005_000015.mp4", "part_1/._bbb_000005_000015.mp4"]:
        yol = tmp_path / KINETICS / goreli
        yol.parent.mkdir(parents=True, exist_ok=True)
        yol.touch()
    tablo = kinetics_tablosu(tmp_path)
    assert list(tablo.columns) == TABLO_SUTUNLARI
    assert tablo["dosya_id"].tolist() == ["aaa_000001_000011", "aaa_000020_000030",
                                          "bbb_000005_000015"]
    assert tablo["kimlik"].tolist() == ["aaa", "aaa", "bbb"]
    assert (tablo["bolum"] == "train").all()
    assert (tablo["etiket"] == ETIKET_GERCEK).all()
    assert (tablo["veri_seti"] == KINETICS).all()


def test_kinetics_tablosu_video_yoksa_hata_verir(tmp_path):
    with pytest.raises(FileNotFoundError):
        kinetics_tablosu(tmp_path)
