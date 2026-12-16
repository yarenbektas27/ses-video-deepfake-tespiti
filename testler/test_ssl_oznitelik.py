"""XLS-R temsil çıkarma fonksiyonlarının doğru boyutta ve doğru ortalamayla çalıştığını doğrular.

Gerçek XLS-R indirilmiyor; aynı yapıda (24 katman, katman normalizasyonu önde) ama çok küçük ve
rastgele ağırlıklı bir model geçici klasöre kurulup oradan yükleniyor.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

from deepfake_tespit.oznitelikler.ssl_oznitelik import (
    katman_gruplarini_ortala,
    kayit_ortalamasi,
    temsil_cikar,
    xlsr_yukle,
)

ORNEKLEME_HIZI = 16000
# Testler hızlı olsun diye 1 saniyelik pencereler.
PENCERE_UZUNLUGU = 16000
KATMAN_SAYISI = 24
GIZLI_BOYUT = 16
GRUPLAR = {"alt": [1, 8], "orta": [9, 16], "ust": [17, 24], "hepsi": [0, 24]}


# XLS-R ile aynı yapıda ama çok küçük bir modeli geçici klasöre kaydedip yükler. Bütün testler
# aynı modeli kullansın diye modül başına bir kez kurulur.
@pytest.fixture(scope="module")
def minik_xlsr(tmp_path_factory):
    klasor = str(tmp_path_factory.mktemp("minik_xlsr"))
    torch.manual_seed(0)
    model_ayarlari = Wav2Vec2Config(hidden_size=GIZLI_BOYUT, num_hidden_layers=KATMAN_SAYISI,
                                    num_attention_heads=2, intermediate_size=32,
                                    conv_dim=(16,) * 7, feat_extract_norm="layer",
                                    do_stable_layer_norm=True, num_conv_pos_embeddings=16)
    Wav2Vec2Model(model_ayarlari).save_pretrained(klasor)
    Wav2Vec2FeatureExtractor(do_normalize=True, return_attention_mask=True).save_pretrained(klasor)
    return xlsr_yukle(klasor, torch.device("cpu"))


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
    assert temsiller.shape == (5, len(GRUPLAR), GIZLI_BOYUT)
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
