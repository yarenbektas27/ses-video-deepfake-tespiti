"""Klasik modellerin kurulup eğitilebildiğini ve geçerli P(sahte) skorları ürettiğini doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.ayar import ETIKET_SAHTE
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla
from deepfake_tespit.mimariler.klasik import MODEL_ADLARI, model_olustur, skor_hesapla

# Testler hızlı bitsin diye ayar dosyasındakilerden küçük parametreler.
TEST_PARAMETRELERI = {
    "lojistik_regresyon": {"max_iter": 500},
    "svm": {"C": 1.0, "kernel": "rbf"},
    "random_forest": {"n_estimators": 20},
    "xgboost": {"n_estimators": 20, "max_depth": 3},
}


# Sahte örneklerin öznitelikleri biraz kaydırılmış, kolay ayrılabilen dengesiz bir veri üretir.
def ornek_veri_uret(ornek_sayisi, tohum):
    uretec = np.random.default_rng(tohum)
    etiketler = (uretec.random(ornek_sayisi) < 0.8).astype(int)
    oznitelikler = uretec.normal(size=(ornek_sayisi, 10)) + 1.5 * etiketler[:, None]
    return oznitelikler, etiketler


@pytest.mark.parametrize("model_adi", MODEL_ADLARI)
def test_model_gecerli_skor_uretir_ve_sanstan_iyi_ayirir(model_adi):
    X_egitim, y_egitim = ornek_veri_uret(400, tohum=0)
    X_dev, y_dev = ornek_veri_uret(400, tohum=1)

    model = model_olustur(model_adi, TEST_PARAMETRELERI[model_adi], y_egitim)
    model.fit(X_egitim, y_egitim)
    skorlar = skor_hesapla(model, X_dev)

    assert skorlar.shape == (400,)
    assert np.all((skorlar >= 0) & (skorlar <= 1))
    # Skorlar P(sahte) olduğu için sahtelerin ortalaması gerçeklerinkinden yüksek olmalı.
    assert skorlar[y_dev == ETIKET_SAHTE].mean() > skorlar[y_dev != ETIKET_SAHTE].mean()
    eer, _ = eer_hesapla(y_dev, skorlar)
    assert eer < 0.2


def test_bilinmeyen_model_adi_hata_verir():
    with pytest.raises(ValueError):
        model_olustur("bilinmeyen", {}, np.array([0, 1]))
