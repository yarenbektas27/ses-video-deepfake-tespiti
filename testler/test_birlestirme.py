"""Kare skorlarından video skoru çıkaran yöntemleri elle hesaplanabilen örneklerle doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.degerlendirme.birlestirme import video_skoru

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
