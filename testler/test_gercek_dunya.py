"""Gerçek dünya tablosunun okunmasını ve denetimlerini doğrular.

Kullanım (proje kökünden):
    pytest
"""

from deepfake_tespit.veri_isleme.video.gercek_dunya import (
    SUTUNLAR,
    dosya_bicimi,
    dosyalari_denetle,
    tablo_oku,
    tabloyu_denetle,
)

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
