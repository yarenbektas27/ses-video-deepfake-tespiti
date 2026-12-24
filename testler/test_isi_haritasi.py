"""Kapatma ısı haritasını doğrular: parçaların konumları, kapatılan kopyalar, yalnızca belli bir
bölgeye bakan oyuncak modelde haritanın o bölgeyi göstermesi ve haritanın kareye boyanması.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.degerlendirme.isi_haritasi import (
    haritayi_boya,
    kapatilmis_kopyalar,
    kapatma_haritasi,
    kapatma_konumlari,
)

BOYUT = 32
# Oyuncak modelin baktığı bölge (satır ve sütun aralığı)
BOLGE = slice(8, 16)


# Yalnızca BOLGE'deki kırmızı kanalın ortalamasına bakan oyuncak model.
def bolgeye_bakan_skor(kareler):
    return kareler[:, BOLGE, BOLGE, 0].astype(np.float64).mean(axis=(1, 2))


def test_konumlar_kenara_dayanir_her_pikseli_kapsar():
    assert kapatma_konumlari(10, 4, 3) == [0, 3, 6]
    assert kapatma_konumlari(10, 4, 4) == [0, 4, 6]
    assert kapatma_konumlari(8, 8, 4) == [0]
    for hatali in [(10, 0, 2), (10, 11, 2), (10, 4, 0)]:
        with pytest.raises(ValueError):
            kapatma_konumlari(*hatali)


def test_kopyalarda_yalnizca_parca_kapanir():
    kare = np.full((BOYUT, BOYUT, 3), 200, dtype=np.uint8)
    kopyalar = kapatilmis_kopyalar(kare, [(0, 0), (16, 8)], 8, np.array([1, 2, 3], np.uint8))
    assert kopyalar.shape == (2, BOYUT, BOYUT, 3)
    assert (kopyalar[0, :8, :8] == [1, 2, 3]).all() and (kopyalar[0, 8:] == 200).all()
    assert (kopyalar[1, 16:24, 8:16] == [1, 2, 3]).all() and (kopyalar[1, :16] == 200).all()
    assert (kare == 200).all()


def test_harita_modelin_baktigi_bolgeyi_gosterir():
    kare = np.full((BOYUT, BOYUT, 3), 200, dtype=np.uint8)
    harita, temel = kapatma_haritasi(bolgeye_bakan_skor, kare, 4, 2, np.zeros(3, np.uint8), 7)
    assert temel == pytest.approx(200.0)
    assert harita.shape == (BOYUT, BOYUT)
    assert harita[BOLGE, BOLGE].min() > 0
    assert np.unravel_index(np.argmax(harita), harita.shape)[0] in range(8, 16)
    disarisi = np.ones((BOYUT, BOYUT), dtype=bool)
    disarisi[4:20, 4:20] = False
    assert np.abs(harita[disarisi]).max() == 0


def test_boyama_isarete_gore_renk_verir():
    kare = np.full((4, 4, 3), 128, dtype=np.uint8)
    harita = np.zeros((4, 4))
    assert (haritayi_boya(kare, harita) == kare).all()
    harita[0, 0], harita[3, 3] = 1.0, -1.0
    boyali = haritayi_boya(kare, harita)
    assert boyali.dtype == np.uint8
    assert boyali[0, 0, 0] > 128 > boyali[0, 0, 2]
    assert boyali[3, 3, 2] > 128 > boyali[3, 3, 0]
    assert (boyali[1, 1] == 128).all()
