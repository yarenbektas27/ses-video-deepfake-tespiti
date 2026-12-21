"""Gerçek dünya tablosunun okunmasını ve denetimlerini doğrular.

Kullanım (proje kökünden):
    pytest
"""

import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from deepfake_tespit.veri_isleme.video.gercek_dunya import (
    BICIM_SUTUNLARI,
    SUTUNLAR,
    aralik_coz,
    araliklari_denetle,
    dosya_bicimi,
    dosyalari_denetle,
    hat_tablosu,
    kapanis_kaydi,
    kapanisi_denetle,
    kapanisi_sart_kos,
    tablo_oku,
    tablo_ozeti,
    tabloyu_denetle,
)
from deepfake_tespit.veri_isleme.video.tablo import TABLO_SUTUNLARI

SAHTE_SATIR = ["gd_001", "1", "uretilmis", "Veo", "konusan_kisi", "deepmind.google",
               "https://deepmind.google/models/veo/", "", "Resmi sayfada, Veo ile üretilmiş",
               "https://deepmind.google/models/veo/", "yok", "", "2026-12-20"]
GERCEK_SATIR = ["gd_002", "0", "gercek", "", "konusan_kisi", "YouTube",
                "https://www.youtube.com/watch?v=x", "2019-05-01", "Haber ajansının resmi kanalı",
                "https://www.youtube.com/watch?v=x", "yok", "", "2026-12-20"]
MP4_BASI = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00"
WEBM_BASI = b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01\x42\xf2\x81"


# Bir hücreyi CSV'ye yazılacak hâle getirir: ayırıcı içeriyorsa tırnak içine alır.
def hucre(deger, ayirici):
    return '"' + deger + '"' if ayirici in deger else deger


# Satırları verilen ayırıcıyla bir CSV dosyasına yazar; istenirse başa BOM ekler.
def tablo_yaz(yol, satirlar, ayirici=",", bom=False):
    metin = "\n".join(ayirici.join(hucre(deger, ayirici) for deger in satir)
                      for satir in [SUTUNLAR] + satirlar) + "\n"
    yol.write_text(("\ufeff" if bom else "") + metin, encoding="utf-8")
    return yol


def test_virgul_ve_noktali_virgul_ve_bom_okunur(tmp_path):
    for ayirici, bom in [(",", False), (";", True)]:
        tablo = tablo_oku(tablo_yaz(tmp_path / "t.csv", [SAHTE_SATIR, GERCEK_SATIR], ayirici,
                                    bom))
        assert list(tablo.columns) == SUTUNLAR
        assert tablo.loc[0, "etiket_gerekcesi"] == "Resmi sayfada, Veo ile üretilmiş"
        assert tablo.loc[0, "yayin_tarihi"] == ""
        assert tabloyu_denetle(tablo) == ([], [])


def test_satir_hatalari_bulunur(tmp_path):
    hatali = list(GERCEK_SATIR)
    hatali[3] = "Veo"
    hatali[4] = "film"
    hatali[9] = ""
    hatali[12] = "20.12.2026"
    hatalar, _ = tabloyu_denetle(tablo_oku(tablo_yaz(tmp_path / "t.csv", [hatali])))
    mesajlar = " ".join(mesaj for _, mesaj in hatalar)
    assert len(hatalar) == 4
    for parca in ["uretici", "icerik", "kanit_adresi", "eklenme_tarihi"]:
        assert parca in mesajlar


def test_tekrar_eksik_sutun_ve_atlanan_numara(tmp_path):
    ucuncu = list(SAHTE_SATIR)
    ucuncu[0] = "gd_003"
    hatalar, uyarilar = tabloyu_denetle(tablo_oku(tablo_yaz(
        tmp_path / "t.csv", [SAHTE_SATIR, SAHTE_SATIR, ucuncu])))
    assert hatalar == [("gd_001", "bu dosya_id birden fazla satırda var")]
    assert "gd_002" in uyarilar[0][1]
    eksik = tablo_oku(tablo_yaz(tmp_path / "t.csv", [SAHTE_SATIR])).drop(columns="filigran")
    assert tabloyu_denetle(eksik)[0][0][1].startswith("eksik sütunlar")


def test_dosya_bicimi_ilk_baytlardan_anlasilir(tmp_path):
    for ad, icerik, beklenen in [("a.mp4", MP4_BASI, "mp4"), ("b.mp4", WEBM_BASI, "webm"),
                                 ("c.mp4", b"<!DOCTYPE html>\n<html>", "html"),
                                 ("d.mp4", b"rastgele baytlar 123", "bilinmiyor")]:
        (tmp_path / ad).write_bytes(icerik)
        assert dosya_bicimi(tmp_path / ad) == beklenen


def test_dosyalar_tabloyla_karsilastirilir(tmp_path):
    ikinci, ucuncu, dorduncu = (list(SAHTE_SATIR) for _ in range(3))
    ikinci[0], ucuncu[0], dorduncu[0] = "gd_002", "gd_003", "gd_004"
    tablo = tablo_oku(tablo_yaz(tmp_path / "t.csv", [SAHTE_SATIR, ikinci, ucuncu, dorduncu]))
    klasor = tmp_path / "videolar"
    klasor.mkdir()
    (klasor / "gd_001.webm").write_bytes(WEBM_BASI)
    (klasor / "gd_002.mp4").write_bytes(WEBM_BASI)
    (klasor / "gd_003.mp4").write_bytes(b"<!DOCTYPE html>")
    (klasor / "gd_003_files").mkdir()
    (klasor / "gd_009.mp4").write_bytes(MP4_BASI)
    hatalar, eslesenler = dosyalari_denetle(tablo, klasor)
    assert list(eslesenler) == ["gd_001"]
    kimlikler = [kimlik for kimlik, _ in hatalar]
    assert kimlikler == ["gd_003_files", "gd_009.mp4", "gd_002", "gd_003", "gd_004"]


def test_aralik_saniye_ve_dakika_bicimlerini_cozer():
    assert aralik_coz("") is None
    assert aralik_coz("12-20") == (12.0, 20.0)
    assert aralik_coz("0:12-1:05.5") == (12.0, 65.5)
    assert aralik_coz(" 3 – 7 ") == (3.0, 7.0)
    for hatali in ["20-12", "5-5", "1:75-2:00", "abc", "1-2-3", "12", "-1-4"]:
        with pytest.raises(ValueError):
            aralik_coz(hatali)


def test_aralik_sutunu_istege_bagli_ve_denetlenir(tmp_path):
    tablo = tablo_oku(tablo_yaz(tmp_path / "t.csv", [SAHTE_SATIR, GERCEK_SATIR]))
    assert tabloyu_denetle(tablo.assign(aralik=["12-20", ""])) == ([], [])
    hatalar, uyarilar = tabloyu_denetle(tablo.assign(aralik=["20-12", ""]))
    assert [kimlik for kimlik, _ in hatalar] == ["gd_001"]
    assert hatalar[0][1].startswith("aralik")
    assert uyarilar == []


def test_aralik_videonun_suresinden_sonra_baslayamaz():
    tablo = pd.DataFrame({"dosya_id": ["gd_001", "gd_002", "gd_003"],
                          "aralik": ["12-20", "2-50", ""]})
    sureler = {"gd_001": 10.0, "gd_002": 10.0, "gd_003": 10.0}
    assert [kimlik for kimlik, _ in araliklari_denetle(tablo, sureler)] == ["gd_001"]
    assert araliklari_denetle(tablo.drop(columns="aralik"), sureler) == []


def test_hat_tablosu_oteki_veri_setleriyle_ayni_sutunlari_tasir(tmp_path):
    tablo = tablo_oku(tablo_yaz(tmp_path / "t.csv", [SAHTE_SATIR, GERCEK_SATIR]))
    tablo = tablo.assign(aralik=["0:02-0:06", ""])
    yollar = {"gd_001": Path("x/gd_001.webm"), "gd_002": Path("x/gd_002.mp4")}
    bilgiler = pd.DataFrame([{"dosya_id": dosya_id, **{sutun: 1 for sutun in BICIM_SUTUNLARI}}
                             for dosya_id in yollar])
    hat = hat_tablosu(tablo, yollar, bilgiler)
    assert list(hat.columns[:len(TABLO_SUTUNLARI)]) == TABLO_SUTUNLARI
    assert list(hat["yol"]) == ["gercek_dunya/gd_001.webm", "gercek_dunya/gd_002.mp4"]
    assert list(hat["etiket"]) == [1, 0]
    assert list(hat["alt_kume"]) == ["uretilmis", "gercek"]
    assert set(hat["bolum"]) == {"test"}
    assert (hat.loc[0, "aralik_baslangic_sn"], hat.loc[0, "aralik_bitis_sn"]) == (2.0, 6.0)
    assert math.isnan(hat.loc[1, "aralik_baslangic_sn"])


def test_tablo_ozeti_ayiriciya_bagli_degil_icerige_bagli(tmp_path):
    virgullu = tablo_oku(tablo_yaz(tmp_path / "a.csv", [SAHTE_SATIR, GERCEK_SATIR]))
    noktali = tablo_oku(tablo_yaz(tmp_path / "b.csv", [SAHTE_SATIR, GERCEK_SATIR], ";", True))
    assert tablo_ozeti(virgullu) == tablo_ozeti(noktali)
    degisik = virgullu.copy()
    degisik.loc[1, "icerik"] = "insan"
    assert tablo_ozeti(degisik) != tablo_ozeti(virgullu)


def test_kapanis_tablo_degisince_bozulur(tmp_path):
    tablo_yolu = tablo_yaz(tmp_path / "gercek_dunya.csv", [SAHTE_SATIR, GERCEK_SATIR])
    kapanis_yolu = tmp_path / "kapanis.yaml"
    tablo = tablo_oku(tablo_yolu)
    assert "kapatılmamış" in kapanisi_denetle(tablo, None)
    with pytest.raises(ValueError):
        kapanisi_sart_kos(tablo_yolu, kapanis_yolu)
    kapanis_yolu.write_text(yaml.safe_dump(kapanis_kaydi(tablo, "2026-12-21")), encoding="utf-8")
    kapanisi_sart_kos(tablo_yolu, kapanis_yolu)
    tablo_yaz(tablo_yolu, [SAHTE_SATIR])
    with pytest.raises(ValueError, match="değişmiş"):
        kapanisi_sart_kos(tablo_yolu, kapanis_yolu)
