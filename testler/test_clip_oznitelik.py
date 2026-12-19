"""CLIP öznitelik fonksiyonlarını doğrular: normalizasyon doğru, sonuç batch büyüklüğünden
bağımsız, çıktı boyutu ve tipi doğru. Gerçek CLIP ağırlıkları testlerde indirilmez; küçük bir
CLIP mimarisi rastgele ağırlıklarla kurulur.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
import torch

from deepfake_tespit.oznitelikler.clip_oznitelik import (
    clip_oznitelikleri,
    clip_yukle,
    kareleri_hazirla,
)

# open_clip'in en küçük ViT yapılarından biri; testler hızlı olsun diye
KUCUK_MODEL = "ViT-S-32"
BOYUT = 224


# Küçük CLIP kodlayıcısını bir kez kurar; bütün testler aynısını kullanır.
@pytest.fixture(scope="module")
def kucuk_clip():
    torch.manual_seed(0)
    return clip_yukle(KUCUK_MODEL, None, "cpu")


def test_kareleri_hazirla_normalize_eder_ve_kanallari_one_alir():
    kareler = np.zeros((2, BOYUT, BOYUT, 3), dtype=np.uint8)
    kareler[..., 0] = 255
    ortalama = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
    sapma = torch.tensor([0.25, 0.5, 0.5]).view(1, 3, 1, 1)
    tensor = kareleri_hazirla(kareler, ortalama, sapma)
    assert tensor.shape == (2, 3, BOYUT, BOYUT)
    # Kırmızı kanal 1,0: (1 - 0,5) / 0,25 = 2; öteki kanallar 0: (0 - 0,5) / 0,5 = -1
    assert torch.allclose(tensor[:, 0], torch.tensor(2.0))
    assert torch.allclose(tensor[:, 1:], torch.tensor(-1.0))


def test_kodlayici_kare_boyutunda_cikti_verir(kucuk_clip):
    kodlayici, ortalama, sapma = kucuk_clip
    kareler = np.random.default_rng(0).integers(0, 255, (5, BOYUT, BOYUT, 3)).astype(np.uint8)
    oznitelikler = clip_oznitelikleri(kodlayici, kareler, ortalama, sapma, batch=2)
    assert oznitelikler.shape == (5, kodlayici.output_dim)
    assert oznitelikler.dtype == np.float16
    assert np.isfinite(oznitelikler).all()


def test_sonuc_batch_buyuklugunden_bagimsiz(kucuk_clip):
    kodlayici, ortalama, sapma = kucuk_clip
    kareler = np.random.default_rng(1).integers(0, 255, (6, BOYUT, BOYUT, 3)).astype(np.uint8)
    teker_teker = clip_oznitelikleri(kodlayici, kareler, ortalama, sapma, batch=1)
    toplu = clip_oznitelikleri(kodlayici, kareler, ortalama, sapma, batch=6)
    assert np.allclose(teker_teker.astype(float), toplu.astype(float), atol=1e-2)


def test_farkli_kareler_farkli_oznitelik_verir(kucuk_clip):
    kodlayici, ortalama, sapma = kucuk_clip
    siyah = np.zeros((1, BOYUT, BOYUT, 3), dtype=np.uint8)
    beyaz = np.full((1, BOYUT, BOYUT, 3), 255, dtype=np.uint8)
    oznitelikler = clip_oznitelikleri(kodlayici, np.concatenate([siyah, beyaz]), ortalama,
                                      sapma, batch=2)
    assert not np.allclose(oznitelikler[0], oznitelikler[1])
