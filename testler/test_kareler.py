"""Kare çıkarmanın doğru kareleri aldığını, aynı boyuta getirdiğini, şeridi renk sırası bozulmadan
yazıp okuduğunu ve pencerenin tekrarlanabilir olduğunu doğrular.

Kullanım (proje kökünden):
    pytest
"""

import cv2
import numpy as np
import pytest

from deepfake_tespit.veri_isleme.video.kareler import (
    kare_hazirla,
    kare_numaralari,
    kareleri_oku,
    pencere_sec,
    seridi_kaydet,
    seridi_oku,
    video_ureteci,
    videoyu_isle,
)

BOYUT = 224
KARE_HIZI = 10
KARE_SAYISI = 30
# Her kare tek renk gri; k. karenin parlaklığı k * PARLAKLIK_ADIMI. Sıkıştırmaya rağmen kareler
# parlaklıklarından ayırt edilebiliyor.
PARLAKLIK_ADIMI = 8
AYARLAR = {"kare_sayisi": 6, "boyut": BOYUT, "jpeg_kalitesi": 90,
           "pencere_suresi_araligi": [1.0, 2.0]}


# Geçici klasöre, karesinin parlaklığından numarası anlaşılan küçük bir video yazar.
def numarali_video(klasor, genislik=96, yukseklik=64):
    yol = klasor / "numarali.mp4"
    yazici = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"mp4v"), KARE_HIZI,
                             (genislik, yukseklik))
    for numara in range(KARE_SAYISI):
        yazici.write(np.full((yukseklik, genislik, 3), numara * PARLAKLIK_ADIMI, dtype=np.uint8))
    yazici.release()
    return yol


# Karenin ortalama parlaklığından numarasını tahmin eder.
def kare_numarasi(kare):
    return int(round(kare.mean() / PARLAKLIK_ADIMI))


def test_kareleri_oku_istenen_kareleri_sirayla_verir(tmp_path):
    yol = numarali_video(tmp_path)
    kareler = kareleri_oku(yol, [0, 5, 5, 17, 29])
    assert [kare_numarasi(kare) for kare in kareler] == [0, 5, 5, 17, 29]


def test_kareleri_oku_video_bitince_okunabilenleri_dondurur(tmp_path):
    yol = numarali_video(tmp_path)
    assert len(kareleri_oku(yol, [10, 25, 40])) == 2


def test_pencere_tekrarlanabilir_ve_video_icinde():
    pencere = pencere_sec(30, 300, video_ureteci("id0_0000"), [2.0, 4.0])
    assert pencere == pencere_sec(30, 300, video_ureteci("id0_0000"), [2.0, 4.0])
    baslangic, bitis = pencere
    assert 0 <= baslangic < bitis <= 300
    assert 60 <= bitis - baslangic <= 120


def test_kisa_videoda_pencere_videonun_tamami():
    assert pencere_sec(8, 16, video_ureteci("SVD_1"), [2.0, 4.0]) == (0, 16)


def test_kare_numaralari_pencereyi_esit_araliklarla_kapsar():
    numaralar = kare_numaralari(10, 40, 4)
    assert numaralar.tolist() == [10, 20, 29, 39]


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


def test_videoyu_isle_seridi_yazar_ve_durumu_dondurur(tmp_path):
    gorev = {"dosya_id": "numarali", "yol": numarali_video(tmp_path),
             "cikti": tmp_path / "cikti" / "numarali.jpg", "kare_hizi": KARE_HIZI,
             "kare_sayisi": KARE_SAYISI, "ayarlar": AYARLAR}
    sonuc = videoyu_isle(gorev)
    assert sonuc["durum"] == "tamam"
    assert 1.0 <= sonuc["pencere_suresi_sn"] <= 2.0
    kareler = seridi_oku(gorev["cikti"], BOYUT)
    assert kareler.shape == (AYARLAR["kare_sayisi"], BOYUT, BOYUT, 3)
    # Kareler pencerenin içinden ve sırayla alınmış olmalı.
    numaralar = [kare_numarasi(kare) for kare in kareler]
    baslangic = round(sonuc["pencere_baslangic_sn"] * KARE_HIZI)
    assert numaralar == sorted(numaralar)
    assert numaralar[0] == baslangic


def test_videoyu_isle_bozuk_videoda_okunamadi_der(tmp_path):
    bozuk = tmp_path / "bozuk.mp4"
    bozuk.write_bytes(b"video degil")
    gorev = {"dosya_id": "bozuk", "yol": bozuk, "cikti": tmp_path / "bozuk.jpg",
             "kare_hizi": KARE_HIZI, "kare_sayisi": KARE_SAYISI, "ayarlar": AYARLAR}
    assert videoyu_isle(gorev)["durum"] == "okunamadi"
    assert not (tmp_path / "bozuk.jpg").exists()
