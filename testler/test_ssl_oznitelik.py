"""XLS-R temsil çıkarma fonksiyonlarının doğru boyutta ve doğru ortalamayla çalıştığını doğrular.

Gerçek XLS-R indirilmiyor; conftest.py'deki küçük model kullanılıyor.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
import torch

from deepfake_tespit.oznitelikler.ssl_oznitelik import (
    katman_gruplarini_ortala,
    kayit_ortalamasi,
    temsil_cikar,
    xlsr_yukle,
)

ORNEKLEME_HIZI = 16000
# Testler hızlı olsun diye 1 saniyelik pencereler.
PENCERE_UZUNLUGU = 16000
# XLS-R'ın transformer katmanı sayısı; çıkış sayısı bunun bir fazlası (evrişim çıkışı da var).
KATMAN_SAYISI = 24
GRUPLAR = {"alt": [1, 8], "orta": [9, 16], "ust": [17, 24], "hepsi": [0, 24]}


# conftest.py'deki küçük XLS-R'ı ve özellik çıkarıcısını işlemcide yükler.
@pytest.fixture(scope="module")
def minik_xlsr(minik_xlsr_klasoru):
    return xlsr_yukle(minik_xlsr_klasoru, torch.device("cpu"))


# Rastgele gürültüden (pencere sayısı, pencere uzunluğu) boyutunda pencereler üretir.
def ornek_pencereler(pencere_sayisi):
    uretec = np.random.default_rng(0)
    return 0.3 * uretec.standard_normal((pencere_sayisi, PENCERE_UZUNLUGU)).astype(np.float32)


def test_katman_gruplari_dogru_ortalanir():
    # k. katmanın bütün değerleri k: zaman ortalaması da k olur, grup ortalaması katman
    # numaralarının ortalamasıdır.
    katman_ciktilari = [torch.full((2, 5, 3), float(katman)) for katman in range(KATMAN_SAYISI + 1)]
    sonuc = katman_gruplarini_ortala(katman_ciktilari, GRUPLAR)
    assert sonuc.shape == (2, len(GRUPLAR), 3)
    assert torch.allclose(sonuc[0, :, 0], torch.tensor([4.5, 12.5, 20.5, 12.0]))


def test_temsil_boyutu_ve_tipi(minik_xlsr):
    ozellik_cikarici, model = minik_xlsr
    temsiller = temsil_cikar(model, ozellik_cikarici, ornek_pencereler(5), ORNEKLEME_HIZI,
                             GRUPLAR, batch=2)
    assert temsiller.shape == (5, len(GRUPLAR), model.config.hidden_size)
    assert temsiller.dtype == np.float16
    assert np.isfinite(temsiller).all()


def test_batch_buyuklugu_sonucu_degistirmez(minik_xlsr):
    ozellik_cikarici, model = minik_xlsr
    pencereler = ornek_pencereler(5)
    tek_tek = temsil_cikar(model, ozellik_cikarici, pencereler, ORNEKLEME_HIZI, GRUPLAR, batch=1)
    toplu = temsil_cikar(model, ozellik_cikarici, pencereler, ORNEKLEME_HIZI, GRUPLAR, batch=5)
    assert np.allclose(tek_tek, toplu, atol=1e-2)


def test_kayit_ortalamasi_pencereleri_kayitlara_gore_ortalar():
    # Pencerelerin değerleri 0..5; kayıtların pencere sayıları 1, 3 ve 2.
    pencere_temsilleri = np.arange(6, dtype=np.float16).reshape(6, 1, 1)
    sonuc = kayit_ortalamasi(pencere_temsilleri, [1, 3, 2])
    assert sonuc.shape == (3, 1, 1)
    assert sonuc.dtype == np.float16
    assert np.allclose(sonuc[:, 0, 0], [0.0, 2.0, 4.5])
