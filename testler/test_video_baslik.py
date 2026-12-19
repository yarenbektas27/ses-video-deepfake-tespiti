"""CLIP başlıklarının kurulduğunu, dengesiz veride eğitildiğini ve iki sınıfı ayırdığını doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.mimariler.klasik import skor_hesapla
from deepfake_tespit.mimariler.video_baslik import (
    baslik_egit,
    baslik_olustur,
    ham_skor_hesapla,
    karelere_ac,
)

PARAMETRELER = {
    "lojistik_regresyon": {"C": 1.0, "max_iter": 500},
    "mlp": {"hidden_layer_sizes": [16], "max_iter": 2000},
}


# Gerçekleri az, sahteleri çok olan, ortalamaları farklı iki öbek üretir.
def dengesiz_veri():
    uretec = np.random.default_rng(0)
    gercekler = uretec.normal(-1.0, 1.0, (40, 8))
    sahteler = uretec.normal(1.0, 1.0, (360, 8))
    oznitelikler = np.vstack([gercekler, sahteler])
    etiketler = np.array([ETIKET_GERCEK] * 40 + [ETIKET_SAHTE] * 360)
    return oznitelikler, etiketler


@pytest.mark.parametrize("ad", list(PARAMETRELER))
def test_baslik_iki_sinifi_ayirir_ve_azinligi_kaybetmez(ad):
    oznitelikler, etiketler = dengesiz_veri()
    baslik = baslik_egit(baslik_olustur(ad, PARAMETRELER[ad]), oznitelikler, etiketler)
    skorlar = skor_hesapla(baslik, oznitelikler)
    assert skorlar.shape == (len(etiketler),)
    # Azınlıktaki gerçeklerin çoğu 0,5'in altında kalmalı (ağırlıklar dengeyi sağlıyor).
    assert np.mean(skorlar[etiketler == ETIKET_GERCEK] < 0.5) > 0.8
    assert np.mean(skorlar[etiketler == ETIKET_SAHTE] > 0.5) > 0.8


def test_bilinmeyen_baslik_hata_verir():
    with pytest.raises(ValueError):
        baslik_olustur("svm", {})


def test_karelere_ac_her_kareye_videonun_etiketini_verir():
    oznitelikler = np.arange(2 * 3 * 4, dtype=np.float16).reshape(2, 3, 4)
    kareler, etiketler = karelere_ac(oznitelikler, [ETIKET_GERCEK, ETIKET_SAHTE])
    assert kareler.shape == (6, 4) and kareler.dtype == np.float32
    assert list(etiketler) == [ETIKET_GERCEK] * 3 + [ETIKET_SAHTE] * 3
    # İkinci videonun ilk karesi, açılmış dizinin dördüncü satırı
    assert np.array_equal(kareler[3], oznitelikler[1, 0].astype(np.float32))


@pytest.mark.parametrize("ad", list(PARAMETRELER))
def test_ham_skor_olasiligin_logiti_ve_doygunlukta_siralamayi_korur(ad):
    oznitelikler, etiketler = dengesiz_veri()
    baslik = baslik_egit(baslik_olustur(ad, PARAMETRELER[ad]), oznitelikler.astype(np.float32),
                         etiketler)
    ham = ham_skor_hesapla(baslik, oznitelikler)
    olasilik = skor_hesapla(baslik, oznitelikler.astype(np.float32))
    assert np.allclose(1 / (1 + np.exp(-ham)), olasilik, atol=1e-5)
    # Öbekten çok uzaktaki sahteler: olasılık 1,0'a yapışıyor, logit sıralamayı koruyor.
    uzaklar = np.outer(np.arange(1, 6), np.full(8, 40.0))
    uzak_olasilik = skor_hesapla(baslik, uzaklar.astype(np.float32))
    uzak_ham = ham_skor_hesapla(baslik, uzaklar)
    assert np.all(uzak_olasilik > 1 - 1e-6)
    assert np.all(np.diff(uzak_ham) != 0)
