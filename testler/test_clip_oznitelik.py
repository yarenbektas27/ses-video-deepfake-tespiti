"""CLIP öznitelik fonksiyonlarını doğrular: normalizasyon doğru, sonuç batch büyüklüğünden
bağımsız, çıktı boyutu ve tipi doğru. Ara katmanlarda: adım adım ileri yayılımın son çıktısı
kodlayıcının kendi çıktısıyla aynı, grup ortalamaları blok başına normalize edilmiş CLS
çıktılarının ortalaması, geçersiz gruplar reddediliyor. Gerçek CLIP ağırlıkları testlerde
indirilmez; küçük bir CLIP mimarisi rastgele ağırlıklarla kurulur.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
import torch

from deepfake_tespit.oznitelikler.clip_oznitelik import (
    blok_ciktilari,
    clip_ara_oznitelikleri,
    clip_oznitelikleri,
    clip_yukle,
    grup_ortalamalari,
    gruplari_denetle,
    kareleri_hazirla,
)

# open_clip'in en küçük ViT yapılarından biri; testler hızlı olsun diye
KUCUK_MODEL = "ViT-S-32"
BOYUT = 224
# ViT-S-32'nin 12 bloğu, video_clip.yaml'daki gibi üç gruba
GRUPLAR = {"alt": [1, 4], "orta": [5, 8], "ust": [9, 12]}


# Verilen tohumla rastgele uint8 kareler üretir.
def rastgele_kareler(sayi, tohum):
    return np.random.default_rng(tohum).integers(0, 255, (sayi, BOYUT, BOYUT, 3)).astype(np.uint8)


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


def test_blok_ciktilari_son_ciktiyi_kodlayicinin_kendisiyle_ayni_verir(kucuk_clip):
    kodlayici, ortalama, sapma = kucuk_clip
    girdi = kareleri_hazirla(rastgele_kareler(3, 2), ortalama, sapma)
    with torch.no_grad():
        cls_ciktilari, son = blok_ciktilari(kodlayici, girdi)
        beklenen = kodlayici(girdi)
    assert cls_ciktilari.shape == (len(kodlayici.transformer.resblocks), 3,
                                   kodlayici.transformer.width)
    assert torch.equal(son, beklenen)


def test_grup_ortalamalari_bloklari_normalize_edip_ortalar():
    cls_ciktilari = torch.randn(4, 2, 8, generator=torch.Generator().manual_seed(0))
    # İkinci bloğun ölçeği büyütülünce normalizasyondan sonraki sonuç değişmemeli
    olcekli = cls_ciktilari.clone()
    olcekli[1] = 100 * olcekli[1]
    gruplar = {"ilk_iki": [1, 2], "son": [4, 4]}
    sonuc = grup_ortalamalari(olcekli, gruplar)
    normalize = torch.nn.functional.layer_norm(cls_ciktilari, (8,))
    assert torch.allclose(sonuc["ilk_iki"], normalize[:2].mean(dim=0), atol=1e-5)
    assert torch.allclose(sonuc["son"], normalize[3], atol=1e-5)


def test_ara_oznitelikler_boyutu_tipi_ve_batchten_bagimsizligi(kucuk_clip):
    kodlayici, ortalama, sapma = kucuk_clip
    kareler = rastgele_kareler(5, 3)
    teker_teker = clip_ara_oznitelikleri(kodlayici, kareler, ortalama, sapma, 1, GRUPLAR)
    toplu = clip_ara_oznitelikleri(kodlayici, kareler, ortalama, sapma, 5, GRUPLAR)
    assert set(toplu) == set(GRUPLAR)
    for ad in GRUPLAR:
        assert toplu[ad].shape == (5, kodlayici.transformer.width)
        assert toplu[ad].dtype == np.float16
        assert np.isfinite(toplu[ad]).all()
        assert np.allclose(teker_teker[ad].astype(float), toplu[ad].astype(float), atol=1e-2)
    assert not np.allclose(toplu["alt"].astype(float), toplu["ust"].astype(float))


def test_ara_oznitelikler_tek_bloklu_grupta_o_blogun_normalize_cls_ciktisi(kucuk_clip):
    kodlayici, ortalama, sapma = kucuk_clip
    kareler = rastgele_kareler(2, 4)
    sonuc = clip_ara_oznitelikleri(kodlayici, kareler, ortalama, sapma, 2, {"yedi": [7, 7]})
    with torch.no_grad():
        cls_ciktilari, _ = blok_ciktilari(kodlayici, kareleri_hazirla(kareler, ortalama, sapma))
    beklenen = torch.nn.functional.layer_norm(cls_ciktilari[6], cls_ciktilari.shape[-1:])
    assert np.allclose(sonuc["yedi"].astype(float), beklenen.numpy(), atol=1e-2)


@pytest.mark.parametrize("grup", [[0, 4], [5, 4], [9, 13]])
def test_gecersiz_blok_grubu_reddedilir(grup):
    with pytest.raises(ValueError, match="Geçersiz blok grubu"):
        gruplari_denetle({"hatali": grup}, 12)
