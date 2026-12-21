"""Kare çıkarmanın her zamanda doğru kareyi aldığını (değişken kare hızlı videoda da), kareleri
aynı boyuta getirdiğini, şeridi renk sırası bozulmadan yazıp okuduğunu ve pencerenin
tekrarlanabilir olduğunu doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
from video_yardimci import kare_numarasi, zamanli_video

from deepfake_tespit.veri_isleme.video.kareler import (
    durum_tablosu_adi,
    hedef_zamanlar,
    kare_hazirla,
    kareleri_oku,
    kose_maskele,
    pencere_sec,
    satir_araligi,
    seridi_kaydet,
    seridi_oku,
    video_ureteci,
    videonun_penceresi,
    videoyu_isle,
)

BOYUT = 224
# 10 kare/sn'de 30 kare (3 sn): k. kare k * 100 ms'de başlıyor.
SABIT_ZAMANLAR = [100 * numara for numara in range(30)]
# Aralıkları düzensiz 9 kare.
DEGISKEN_ZAMANLAR = [0, 100, 150, 400, 420, 900, 1000, 1500, 1990]
AYARLAR = {"kare_sayisi": 6, "boyut": BOYUT, "jpeg_kalitesi": 90,
           "pencere_suresi_araligi": [1.0, 2.0]}


def test_kareleri_oku_her_zamanda_ekrandaki_kareyi_verir(tmp_path):
    yol = zamanli_video(tmp_path / "sabit.mp4", SABIT_ZAMANLAR)
    kareler = kareleri_oku(yol, [0.05, 0.55, 0.55, 1.75, 2.95])
    assert [kare_numarasi(kare) for kare in kareler] == [0, 5, 5, 17, 29]


def test_kareleri_oku_degisken_kare_hizinda_zamana_gore_secer(tmp_path):
    yol = zamanli_video(tmp_path / "degisken.mp4", DEGISKEN_ZAMANLAR)
    # 0,12 sn'de 1. kare (100 ms), 0,41'de 3. kare (400 ms), 0,95'te 5. kare (900 ms) ekranda.
    kareler = kareleri_oku(yol, [0.05, 0.12, 0.41, 0.95, 1.6])
    assert [kare_numarasi(kare) for kare in kareler] == [0, 1, 3, 5, 7]


def test_kareleri_oku_video_bitince_son_kareyi_kullanir(tmp_path):
    yol = zamanli_video(tmp_path / "sabit.mp4", SABIT_ZAMANLAR)
    kareler = kareleri_oku(yol, [1.0, 5.0, 9.0])
    assert [kare_numarasi(kare) for kare in kareler] == [10, 29, 29]


def test_pencere_tekrarlanabilir_ve_video_icinde():
    pencere = pencere_sec(10.0, video_ureteci("id0_0000"), [2.0, 4.0])
    assert pencere == pencere_sec(10.0, video_ureteci("id0_0000"), [2.0, 4.0])
    baslangic, bitis = pencere
    assert 0 <= baslangic < bitis <= 10.0
    assert 2.0 <= bitis - baslangic <= 4.0


def test_kisa_videoda_pencere_videonun_tamami():
    assert pencere_sec(1.5, video_ureteci("SVD_1"), [2.0, 4.0]) == (0.0, 1.5)


def test_araliksiz_pencere_degismedi():
    assert videonun_penceresi("gd_001", 10.0, AYARLAR) == pencere_sec(
        10.0, video_ureteci("gd_001"), AYARLAR["pencere_suresi_araligi"])


def test_aralikli_pencere_araligin_icinden_secilir():
    baslangic, bitis = videonun_penceresi("gd_001", 30.0, AYARLAR, (12.0, 20.0))
    beklenen = pencere_sec(8.0, video_ureteci("gd_001"), AYARLAR["pencere_suresi_araligi"])
    assert (baslangic, bitis) == pytest.approx((12.0 + beklenen[0], 12.0 + beklenen[1]))
    assert 12.0 <= baslangic < bitis <= 20.0
    assert videonun_penceresi("gd_001", 30.0, AYARLAR, (29.5, 40.0)) == (29.5, 30.0)
    with pytest.raises(ValueError):
        videonun_penceresi("gd_001", 30.0, AYARLAR, (31.0, 40.0))


def test_satir_araligi_ve_durum_tablosu_adi():
    assert satir_araligi({"dosya_id": "a"}) is None
    assert satir_araligi({"aralik_baslangic_sn": np.nan, "aralik_bitis_sn": np.nan}) is None
    assert satir_araligi({"aralik_baslangic_sn": 2, "aralik_bitis_sn": 5.5}) == (2.0, 5.5)
    assert durum_tablosu_adi("kare_bilgileri") == "kare_bilgileri.csv"
    assert durum_tablosu_adi("yuz_bilgileri", deneme=True) == "yuz_bilgileri_deneme.csv"
    assert (durum_tablosu_adi("kare_bilgileri", "gercek_dunya")
            == "kare_bilgileri_gercek_dunya.csv")


def test_hedef_zamanlar_pencereyi_esit_parcalarin_ortasindan_alir():
    assert np.allclose(hedef_zamanlar(1.0, 3.0, 4), [1.25, 1.75, 2.25, 2.75])


@pytest.mark.parametrize("yukseklik, genislik", [(360, 640), (640, 360), (100, 150), (224, 224)])
def test_kare_hazirla_her_kareyi_ayni_boyuta_getirir(yukseklik, genislik):
    kare = np.zeros((yukseklik, genislik, 3), dtype=np.uint8)
    assert kare_hazirla(kare, BOYUT).shape == (BOYUT, BOYUT, 3)


def test_kare_hazirla_ortadan_kirpar():
    # Sol ve sağ şeritler siyah, orta beyaz; ortadan kırpılınca yalnızca beyaz kalmalı.
    kare = np.zeros((224, 448, 3), dtype=np.uint8)
    kare[:, 112:336] = 255
    assert kare_hazirla(kare, BOYUT).min() == 255


def test_serit_renk_sirasini_koruyarak_yazilip_okunur(tmp_path):
    # OpenCV BGR tutar: (0, 0, 255) kırmızı. Okunan RGB dizide kırmızı ilk kanalda olmalı.
    kirmizi = np.zeros((BOYUT, BOYUT, 3), dtype=np.uint8)
    kirmizi[..., 2] = 255
    mavi = np.zeros((BOYUT, BOYUT, 3), dtype=np.uint8)
    mavi[..., 0] = 255
    yol = tmp_path / "serit.jpg"
    seridi_kaydet([kirmizi, mavi, kirmizi], yol, jpeg_kalitesi=90)
    kareler = seridi_oku(yol, BOYUT)
    assert kareler.shape == (3, BOYUT, BOYUT, 3)
    assert kareler[0, ..., 0].mean() > 200 and kareler[0, ..., 2].mean() < 50
    assert kareler[1, ..., 2].mean() > 200 and kareler[1, ..., 0].mean() < 50


def test_kose_maskele_yalnizca_sag_alt_koseyi_siyaha_boyar():
    kareler = np.full((3, BOYUT, BOYUT, 3), 200, dtype=np.uint8)
    maskeli = kose_maskele(kareler, 40)
    assert maskeli.shape == kareler.shape and maskeli.dtype == kareler.dtype
    assert (maskeli[:, -40:, -40:, :] == 0).all()
    assert (maskeli[:, :-40, :, :] == 200).all() and (maskeli[:, :, :-40, :] == 200).all()
    # Girdi değişmez; tek kare de maskelenir; kenar 0 ise hiçbir şey değişmez.
    assert (kareler == 200).all()
    assert (kose_maskele(kareler[0], 40)[-40:, -40:] == 0).all()
    assert (kose_maskele(kareler, 0) == kareler).all()


def test_videoyu_isle_seridi_yazar_ve_durumu_dondurur(tmp_path):
    gorev = {"dosya_id": "sabit", "yol": zamanli_video(tmp_path / "sabit.mp4", SABIT_ZAMANLAR),
             "cikti": tmp_path / "cikti" / "sabit.jpg", "sure_sn": 3.0, "ayarlar": AYARLAR}
    sonuc = videoyu_isle(gorev)
    assert sonuc["durum"] == "tamam"
    assert 1.0 <= sonuc["pencere_suresi_sn"] <= 2.0
    kareler = seridi_oku(gorev["cikti"], BOYUT)
    assert kareler.shape == (AYARLAR["kare_sayisi"], BOYUT, BOYUT, 3)
    # Kareler pencerenin içinden ve sırayla alınmış olmalı.
    numaralar = [kare_numarasi(kare) for kare in kareler]
    assert numaralar == sorted(numaralar)
    assert 10 * sonuc["pencere_baslangic_sn"] - 1 <= numaralar[0]
    assert numaralar[-1] <= 10 * (sonuc["pencere_baslangic_sn"] + sonuc["pencere_suresi_sn"])


def test_videoyu_isle_bozuk_videoda_okunamadi_der(tmp_path):
    bozuk = tmp_path / "bozuk.mp4"
    bozuk.write_bytes(b"video degil")
    gorev = {"dosya_id": "bozuk", "yol": bozuk, "cikti": tmp_path / "bozuk.jpg",
             "sure_sn": 3.0, "ayarlar": AYARLAR}
    assert videoyu_isle(gorev)["durum"] == "okunamadi"
    assert not (tmp_path / "bozuk.jpg").exists()
