"""CLIP başlıklarının kurulduğunu, dengesiz veride eğitildiğini ve iki sınıfı ayırdığını doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.mimariler.klasik import skor_hesapla
from deepfake_tespit.mimariler.video_baslik import baslik_egit, baslik_olustur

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
