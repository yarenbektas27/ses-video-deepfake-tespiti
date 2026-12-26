"""Yüz kırpmanın geometrisini (ölçekleme, en büyük yüz, kenar payı, siyah dolgu, eksik karelerin
doldurulması) ve video başına akışı, verilen konumda yüz "bulan" sahte bir bulucuyla doğrular.
Gerçek YuNet modeli testlerde indirilmez.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
from video_yardimci import SahteBulucu, zamanli_video

from deepfake_tespit.veri_isleme.video.kareler import seridi_oku
from deepfake_tespit.veri_isleme.video.yuzler import (
    dosya_ozeti,
    en_buyuk_yuz,
    kutulari_doldur,
    onceki_satir_gecerli_mi,
    videonun_yuzlerini_isle,
    yuz_kirp,
    yuz_modelini_hazirla,
)

BOYUT = 224


def test_en_buyuk_yuz_kucultulmus_karede_arar_kutuyu_geri_olcekler():
    kare = np.zeros((720, 1280, 3), dtype=np.uint8)
    bulucu = SahteBulucu([(100, 100, 80, 90, 0.95), (600, 200, 200, 220, 0.92)], 1280)
    kutu = en_buyuk_yuz(bulucu, kare, tespit_kenari=640, en_kucuk_yuz=40)
    assert bulucu.girdi_genisligi == 640
    assert kutu[:4] == pytest.approx((600, 200, 200, 220), abs=0.5)
    assert kutu[4] == pytest.approx(0.92)


def test_kucuk_yuzler_sayilmaz_yuz_yoksa_none():
    kare = np.zeros((360, 640, 3), dtype=np.uint8)
    assert en_buyuk_yuz(SahteBulucu([(10, 10, 30, 30, 0.99)], 640), kare, 640, 40) is None
    assert en_buyuk_yuz(SahteBulucu([], 640), kare, 640, 40) is None


def test_kutulari_doldur_en_yakin_yuzlu_kareyi_kullanir():
    ilk, ikinci = (1, 1, 1, 1, 0.9), (2, 2, 2, 2, 0.9)
    assert (kutulari_doldur([None, ilk, None, None, ikinci, None])
            == [ilk, ilk, ilk, ikinci, ikinci, ikinci])
    assert kutulari_doldur([None, None]) == [None, None]


def test_yuz_kirp_yuzu_ortalar_ve_boyuta_getirir():
    # Beyaz bir yüz kutusu; kenar payı 1 olunca kırpıntının tamamı beyaz olmalı.
    kare = np.zeros((400, 600, 3), dtype=np.uint8)
    kare[100:200, 300:400] = 255
    kirpinti = yuz_kirp(kare, (300, 100, 100, 100), kenar_payi=1.0, boyut=BOYUT)
    assert kirpinti.shape == (BOYUT, BOYUT, 3)
    assert kirpinti.min() == 255


def test_yuz_kirp_kenara_tasinca_siyahla_doldurur_ve_yuzu_ortada_tutar():
    kare = np.full((300, 300, 3), 255, dtype=np.uint8)
    # Yüz sol üst köşede; 2 kat payla kırpılan alanın sol üst çeyreği karenin dışında kalır.
    kirpinti = yuz_kirp(kare, (0, 0, 100, 100), kenar_payi=2.0, boyut=200)
    assert kirpinti[:40, :40].max() == 0
    assert kirpinti[100, 100].min() == 255


def test_model_ozeti_tutmazsa_hata_verir(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model")
    assert yuz_modelini_hazirla(model, "kullanilmaz", dosya_ozeti(model)) == model
    with pytest.raises(ValueError):
        yuz_modelini_hazirla(model, "kullanilmaz", "0" * 64)


# 10 kare/sn'de 30 karelik (3 sn) test videosunun karelerinin zamanları (milisaniye).
ZAMANLAR = [100 * numara for numara in range(30)]


# Testler için kare ve yüz ayarları.
def ayarlar():
    kare_ayarlari = {"kare_sayisi": 6, "pencere_suresi_araligi": [1.0, 2.0]}
    yuz_ayarlari = {"skor_esigi": 0.9, "tespit_kenari": 640, "en_kucuk_yuz": 10,
                    "kenar_payi": 1.3, "en_az_yuzlu_kare": 3, "boyut": BOYUT,
                    "jpeg_kalitesi": 90}
    return kare_ayarlari, yuz_ayarlari


def test_video_akisi_yuz_seridi_yazar(tmp_path):
    kare_ayarlari, yuz_ayarlari = ayarlar()
    gorev = {"dosya_id": "v", "yol": zamanli_video(tmp_path / "v.mp4", ZAMANLAR, genislik=128,
                                                   yukseklik=96),
             "cikti": tmp_path / "yuz" / "v.jpg", "sure_sn": 3.0, "kare_ayarlari": kare_ayarlari,
             "yuz_ayarlari": yuz_ayarlari, "model_yolu": None}
    sonuc = videonun_yuzlerini_isle(gorev, bulucu=SahteBulucu([(40, 30, 32, 32, 0.95)], 128))
    assert sonuc["durum"] == "tamam"
    assert sonuc["yuzlu_kare"] == 6
    assert sonuc["yuz_orani"] == pytest.approx(32 / 96, abs=0.01)
    assert seridi_oku(gorev["cikti"], BOYUT).shape == (6, BOYUT, BOYUT, 3)


def test_video_akisi_yuz_bulunamazsa_serit_yazmaz(tmp_path):
    kare_ayarlari, yuz_ayarlari = ayarlar()
    gorev = {"dosya_id": "v", "yol": zamanli_video(tmp_path / "v.mp4", ZAMANLAR),
             "cikti": tmp_path / "yuz" / "v.jpg", "sure_sn": 3.0, "kare_ayarlari": kare_ayarlari,
             "yuz_ayarlari": yuz_ayarlari, "model_yolu": None}
    sonuc = videonun_yuzlerini_isle(gorev, bulucu=SahteBulucu([], 64))
    assert sonuc["durum"] == "yuz_yok"
    assert sonuc["yuzlu_kare"] == 0
    assert not gorev["cikti"].exists()


def test_onceki_satir_yalnizca_bilgisi_varsa_kullanilir():
    tamam = {"durum": "tamam", "yuzlu_kare": 16, "ortalama_guven": 0.95, "yuz_orani": 0.4}
    assert onceki_satir_gecerli_mi(tamam, serit_var=True)
    assert not onceki_satir_gecerli_mi(tamam, serit_var=False)
    assert onceki_satir_gecerli_mi({"durum": "yuz_yok", "yuzlu_kare": 2}, serit_var=False)
    assert not onceki_satir_gecerli_mi({"durum": "tamam", "yuzlu_kare": float("nan")}, True)
    assert not onceki_satir_gecerli_mi({"durum": "tamam"}, serit_var=True)
    assert not onceki_satir_gecerli_mi({"durum": "okunamadi", "yuzlu_kare": 0}, False)
    assert not onceki_satir_gecerli_mi(None, serit_var=True)


def test_ayni_video_iki_kez_islenince_serit_bayt_bayt_ayni(tmp_path):
    kare_ayarlari, yuz_ayarlari = ayarlar()
    video = zamanli_video(tmp_path / "v.mp4", ZAMANLAR, genislik=128, yukseklik=96)
    seritler = []
    for ad in ["bir", "iki"]:
        gorev = {"dosya_id": "v", "yol": video, "cikti": tmp_path / ad / "v.jpg", "sure_sn": 3.0,
                 "kare_ayarlari": kare_ayarlari, "yuz_ayarlari": yuz_ayarlari, "model_yolu": None}
        videonun_yuzlerini_isle(gorev, bulucu=SahteBulucu([(40, 30, 32, 32, 0.95)], 128))
        seritler.append(gorev["cikti"].read_bytes())
    assert seritler[0] == seritler[1]
