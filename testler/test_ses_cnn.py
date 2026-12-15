"""Ses CNN'inin beklenen boyutlarda çıktı verdiğini ve eğitilebilir olduğunu doğrular.

Kullanım (proje kökünden):
    pytest
"""

import torch

from deepfake_tespit.mimariler.ses_cnn import model_olustur, parametre_sayisi

MODEL_AYARLARI = {
    "kanal_sayilari": [16, 32, 64, 128],
    "dropout": 0.3,
    "fft_boyutu": 512,
    "pencere_uzunlugu": 400,
    "adim_uzunlugu": 160,
}
KESIT_UZUNLUGU = 64000


def test_spektrogram_boyutu():
    model = model_olustur(MODEL_AYARLARI)
    spektrogram = model.spektrogram(torch.randn(2, KESIT_UZUNLUGU))
    # 512 noktalı FFT -> 257 frekans; 64000 örnek / 160 adım + 1 -> 401 zaman dilimi.
    assert spektrogram.shape == (2, 1, 257, 401)
    assert torch.isfinite(spektrogram).all()


def test_her_kayit_icin_tek_logit_doner():
    model = model_olustur(MODEL_AYARLARI)
    model.eval()
    with torch.no_grad():
        logitler = model(torch.randn(4, KESIT_UZUNLUGU))
    assert logitler.shape == (4,)


def test_sessiz_kayitta_sonlu_cikti():
    model = model_olustur(MODEL_AYARLARI)
    model.eval()
    with torch.no_grad():
        logitler = model(torch.zeros(2, KESIT_UZUNLUGU))
    assert torch.isfinite(logitler).all()


def test_model_kucuk_kaliyor():
    # 4 GB VRAM'de rahat eğitilsin ve 25 bin kayıtla ezberlemesin diye küçük tutuldu.
    assert parametre_sayisi(model_olustur(MODEL_AYARLARI)) < 200_000


def test_geri_yayilimda_butun_agirliklar_gradyan_alir():
    model = model_olustur(MODEL_AYARLARI)
    kayip = model(torch.randn(2, KESIT_UZUNLUGU)).sum()
    kayip.backward()
    for ad, parametre in model.named_parameters():
        assert parametre.grad is not None, ad
