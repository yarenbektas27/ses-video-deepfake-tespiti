"""İnce ayarlanacak XLS-R modelinin doğru kurulduğunu ve eğitilebilir olduğunu doğrular.

Gerçek XLS-R indirilmiyor; conftest.py'deki küçük model kullanılıyor. Testler belirli olsun diye
katman atlama ve zaman maskeleme kapalı.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2FeatureExtractor

from deepfake_tespit.mimariler.ses_xlsr import dalga_normalize, model_olustur

ORNEKLEME_HIZI = 16000
# Testler hızlı olsun diye 1 saniyelik kayıtlar.
KAYIT_UZUNLUGU = 16000
AYARLAR = {"gizli_boyut": 8, "dropout": 0.3, "katman_atlama_olasiligi": 0.0,
           "zaman_maskesi_olasiligi": 0.0}
XLSR_OGRENME_ORANI = 1e-5
BAS_OGRENME_ORANI = 1e-3


# Her test kendi modelini kurar; bir testteki eğitim adımı diğerini etkilemesin.
@pytest.fixture
def model(minik_xlsr_klasoru):
    torch.manual_seed(0)
    return model_olustur(minik_xlsr_klasoru, AYARLAR)


# Rastgele gürültüden (kayıt sayısı, kayıt uzunluğu) boyutunda dalgalar üretir.
def ornek_dalgalar(kayit_sayisi):
    uretec = np.random.default_rng(0)
    return torch.from_numpy(0.3 * uretec.standard_normal((kayit_sayisi, KAYIT_UZUNLUGU))
                            .astype(np.float32))


def test_normalizasyon_ozellik_cikariciyla_ayni():
    dalgalar = ornek_dalgalar(3)
    ozellik_cikarici = Wav2Vec2FeatureExtractor(do_normalize=True)
    beklenen = ozellik_cikarici(list(dalgalar.numpy()), sampling_rate=ORNEKLEME_HIZI,
                                return_tensors="pt").input_values
    assert torch.allclose(dalga_normalize(dalgalar), beklenen, atol=1e-4)


def test_sessiz_kayitta_normalizasyon_sonlu():
    assert torch.isfinite(dalga_normalize(torch.zeros(2, KAYIT_UZUNLUGU))).all()


def test_her_kayit_icin_tek_logit(model):
    model.eval()
    with torch.no_grad():
        logitler = model(ornek_dalgalar(3))
    assert logitler.shape == (3,)
    assert torch.isfinite(logitler).all()


def test_evrisim_katmanlari_dondurulmus_transformer_egitilebilir(model):
    assert not any(parametre.requires_grad
                   for parametre in model.xlsr.feature_extractor.parameters())
    assert all(parametre.requires_grad for parametre in model.xlsr.encoder.layers.parameters())
    # Kodlayıcının son normalizasyonu hidden_states'e girmediği için dondurulmuş olmalı.
    assert not any(parametre.requires_grad
                   for parametre in model.xlsr.encoder.layer_norm.parameters())


def test_baslangicta_katman_agirliklari_esit(model):
    olasiliklar = model.katman_olasiliklari()
    katman_sayisi = model.xlsr.config.num_hidden_layers + 1
    assert olasiliklar.shape == (katman_sayisi,)
    assert torch.allclose(olasiliklar, torch.full((katman_sayisi,), 1 / katman_sayisi))


def test_parametre_gruplari_egitilebilirlerin_hepsini_bir_kez_kapsar(model):
    gruplar = model.parametre_gruplari(XLSR_OGRENME_ORANI, BAS_OGRENME_ORANI)
    assert [grup["lr"] for grup in gruplar] == [XLSR_OGRENME_ORANI, BAS_OGRENME_ORANI]
    gruptakiler = [id(parametre) for grup in gruplar for parametre in grup["params"]]
    egitilebilirler = {id(parametre) for parametre in model.parameters()
                       if parametre.requires_grad}
    assert len(gruptakiler) == len(set(gruptakiler))
    assert set(gruptakiler) == egitilebilirler


def test_geri_yayilimda_egitilebilir_parametreler_gradyan_alir(model):
    model.train()
    model(ornek_dalgalar(2)).sum().backward()
    # Maske gömmesi yalnızca zaman maskeleme açıkken kullanılır; burada kapalı.
    gradyansizlar = [ad for ad, parametre in model.named_parameters()
                     if parametre.requires_grad and parametre.grad is None
                     and "masked_spec_embed" not in ad]
    assert gradyansizlar == []
    assert model.katman_agirliklari.grad.abs().sum() > 0


def test_son_katman_cikisi_normalizasyondan_once_aliniyor(model):
    # Son normalizasyonu dondurma kararı bu davranışa dayanıyor; transformers sürümü değişir de
    # hidden_states'in son elemanı normalizasyon sonrasına dönerse bu test uyarır.
    model.eval()
    with torch.no_grad():
        cikti = model.xlsr(ornek_dalgalar(1), output_hidden_states=True)
    assert not torch.allclose(cikti.hidden_states[-1], cikti.last_hidden_state)
    normalize = model.xlsr.encoder.layer_norm(cikti.hidden_states[-1])
    assert torch.allclose(normalize, cikti.last_hidden_state, atol=1e-5)


def test_katman_atlama_acikken_hata_verir(minik_xlsr_klasoru):
    with pytest.raises(ValueError):
        model_olustur(minik_xlsr_klasoru, {**AYARLAR, "katman_atlama_olasiligi": 0.1})


def test_agirliksiz_kurulan_model_kayittan_yuklenince_ayni_ciktiyi_verir(
        minik_xlsr_klasoru, model):
    model.eval()
    yeni = model_olustur(minik_xlsr_klasoru, AYARLAR, onceden_egitilmis=False).eval()
    yeni.load_state_dict(model.state_dict())
    dalgalar = ornek_dalgalar(2)
    with torch.no_grad():
        assert torch.allclose(model(dalgalar), yeni(dalgalar))
