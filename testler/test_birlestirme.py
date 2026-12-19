"""Kare skorlarından video skoru çıkaran yöntemleri elle hesaplanabilen örneklerle doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.degerlendirme.birlestirme import (
    dallari_birlestir,
    ogrenilen_oznitelikler,
    video_skoru,
)

KARE_SKORLARI = np.array([[0.1, 0.2, 0.3, 0.9],
                          [0.5, 0.5, 0.5, 0.5]])


def test_ortalama_medyan_ve_en_yuksek():
    assert np.allclose(video_skoru(KARE_SKORLARI, "ortalama"), [0.375, 0.5])
    assert np.allclose(video_skoru(KARE_SKORLARI, "medyan"), [0.25, 0.5])
    assert np.allclose(video_skoru(KARE_SKORLARI, "en_yuksek"), [0.9, 0.5])


def test_en_yuksek_k_en_yuksek_k_skorun_ortalamasi():
    assert np.allclose(video_skoru(KARE_SKORLARI, "en_yuksek_k", en_yuksek_sayisi=2), [0.6, 0.5])
    # k kare sayısına eşitse ortalamayla aynı; k = 1 ise en yüksekle aynı
    assert np.allclose(video_skoru(KARE_SKORLARI, "en_yuksek_k", en_yuksek_sayisi=4),
                       video_skoru(KARE_SKORLARI, "ortalama"))
    assert np.allclose(video_skoru(KARE_SKORLARI, "en_yuksek_k", en_yuksek_sayisi=1),
                       video_skoru(KARE_SKORLARI, "en_yuksek"))


def test_hatali_girdiler_hata_verir():
    with pytest.raises(ValueError):
        video_skoru(KARE_SKORLARI, "bilinmeyen")
    with pytest.raises(ValueError):
        video_skoru(KARE_SKORLARI.ravel(), "ortalama")
    with pytest.raises(ValueError):
        video_skoru(KARE_SKORLARI, "en_yuksek_k", en_yuksek_sayisi=5)


def test_dallari_birlestir_yuzu_olmayan_videoda_kare_skorunu_kullanir():
    yuz = np.array([0.9, np.nan, 0.2])
    kare = np.array([0.3, 0.7, 0.6])
    assert np.allclose(dallari_birlestir(yuz, kare, "yalniz_kare"), [0.3, 0.7, 0.6])
    assert np.allclose(dallari_birlestir(yuz, kare, "en_yuksek"), [0.9, 0.7, 0.6])
    assert np.allclose(dallari_birlestir(yuz, kare, "ortalama"), [0.6, 0.7, 0.4])
    # Girdiler değişmez
    assert np.isnan(yuz[1])


def test_dallari_birlestir_hatali_girdiler():
    with pytest.raises(ValueError):
        dallari_birlestir([0.1, 0.2], [0.1], "en_yuksek")
    with pytest.raises(ValueError):
        dallari_birlestir([0.1], [np.nan], "en_yuksek")
    with pytest.raises(ValueError):
        dallari_birlestir([0.1], [0.2], "bilinmeyen")


def test_ogrenilen_oznitelikler_yuz_yoksa_kare_skorunu_kullanir():
    oznitelikler = ogrenilen_oznitelikler(np.array([2.0, np.nan]), np.array([5.0, -1.0]))
    assert np.array_equal(oznitelikler, [[5.0, 2.0, 1.0], [-1.0, -1.0, 0.0]])
    with pytest.raises(ValueError):
        ogrenilen_oznitelikler(np.array([1.0]), np.array([1.0, 2.0]))
