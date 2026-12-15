"""Ses bozulmalarının uzunluğu koruduğunu ve beklenen etkiyi yaptığını doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.veri_isleme.ses.bozulmalar import (
    bant_sinirla,
    gurultu_ekle,
    rastgele_boz,
    yanki_ekle,
)

ORNEKLEME_HIZI = 16000
AYARLAR = {
    "olasilik": 1.0,
    "snr_araligi": [10, 40],
    "kesim_frekansi_araligi": [3000, 7000],
    "yanki_suresi_araligi": [0.1, 0.6],
}


# 1 saniyelik, 6 kHz'e kadar bütün frekansları içeren gürültü sinyali.
def ornek_sinyal():
    return np.random.default_rng(0).standard_normal(ORNEKLEME_HIZI).astype(np.float32) * 0.3


# Sinyalin 4 kHz üstündeki enerjisinin toplam enerjiye oranı.
def yuksek_frekans_orani(y):
    guc = np.abs(np.fft.rfft(y)) ** 2
    frekanslar = np.fft.rfftfreq(len(y), 1 / ORNEKLEME_HIZI)
    return guc[frekanslar > 4000].sum() / guc.sum()


def test_gurultu_istenen_snr_ile_eklenir():
    y = ornek_sinyal()
    gurultulu = gurultu_ekle(y, 20, np.random.default_rng(1))
    gurultu = gurultulu - y
    snr = 10 * np.log10(np.mean(y ** 2) / np.mean(gurultu ** 2))
    assert snr == pytest.approx(20, abs=0.5)


def test_bant_sinirlama_yuksek_frekanslari_azaltir():
    y = ornek_sinyal()
    assert yuksek_frekans_orani(bant_sinirla(y, 3000, ORNEKLEME_HIZI)) < 0.01
    assert yuksek_frekans_orani(y) > 0.4


def test_yanki_uzunlugu_korur_ve_sinyali_degistirir():
    y = ornek_sinyal()
    yankili = yanki_ekle(y, 0.4, ORNEKLEME_HIZI, np.random.default_rng(2))
    assert yankili.shape == y.shape
    assert not np.allclose(yankili, y)


def test_rastgele_boz_uzunlugu_korur_ve_normalize_eder():
    bozuk = rastgele_boz(ornek_sinyal(), ORNEKLEME_HIZI, AYARLAR, np.random.default_rng(3))
    assert bozuk.shape == (ORNEKLEME_HIZI,)
    assert bozuk.dtype == np.float32
    assert np.abs(bozuk).max() == pytest.approx(1.0)


def test_olasilik_sifirsa_sinyal_degismez():
    y = ornek_sinyal() / np.abs(ornek_sinyal()).max()
    ayarlar = dict(AYARLAR, olasilik=0.0)
    assert np.allclose(rastgele_boz(y, ORNEKLEME_HIZI, ayarlar, np.random.default_rng(4)), y)


def test_sessiz_kayitta_hata_vermez():
    sessiz = np.zeros(ORNEKLEME_HIZI, dtype=np.float32)
    assert np.all(np.isfinite(rastgele_boz(sessiz, ORNEKLEME_HIZI, AYARLAR,
                                           np.random.default_rng(5))))
