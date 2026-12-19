"""Video bozulmalarının boyutu koruduğunu, beklenen etkiyi yaptığını ve tekrarlanabilir olduğunu
doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np

from deepfake_tespit.veri_isleme.video.bozulmalar import (
    bozulma_parametreleri,
    bozulma_ureteci,
    bulaniklastir,
    jpeg_sikistir,
    kareleri_boz,
    kucultup_buyut,
)

AYARLAR = {
    "olcek": {"olasilik": 0.5, "aralik": [0.4, 0.8]},
    "bulaniklik": {"olasilik": 0.5, "aralik": [0.5, 3.0]},
    "jpeg": {"olasilik": 0.5, "aralik": [30, 100]},
}


# İnce ayrıntısı (yüksek frekansı) bol, rastgele bir RGB kare yığını üretir.
def ayrintili_kareler():
    uretec = np.random.default_rng(0)
    return uretec.integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)


# Komşu pikseller arasındaki ortalama mutlak fark; bulanıklık ve küçültme bunu azaltır.
def keskinlik(kareler):
    return float(np.mean(np.abs(np.diff(kareler.astype(np.float64), axis=2))))


def test_her_bozulma_boyutu_ve_turu_korur_ve_ayrintiyi_azaltir():
    kareler = ayrintili_kareler()
    for bozuk in [np.stack([kucultup_buyut(kare, 0.5) for kare in kareler]),
                  np.stack([bulaniklastir(kare, 1.5) for kare in kareler]),
                  np.stack([jpeg_sikistir(kare, 30) for kare in kareler])]:
        assert bozuk.shape == kareler.shape and bozuk.dtype == np.uint8
        assert keskinlik(bozuk) < keskinlik(kareler)


def test_bozulmasiz_parametreler_kareleri_degistirmez():
    kareler = ayrintili_kareler()
    bozuk = kareleri_boz(kareler, {"olcek": None, "bulaniklik": None, "jpeg": None})
    assert np.array_equal(bozuk, kareler)


def test_parametreler_videoya_ve_kopyaya_bagli_ve_tekrarlanabilir():
    birinci = bozulma_parametreleri(bozulma_ureteci("video_1", 1), AYARLAR)
    assert birinci == bozulma_parametreleri(bozulma_ureteci("video_1", 1), AYARLAR)
    farkli = [bozulma_parametreleri(bozulma_ureteci("video_" + str(sira), 1), AYARLAR)
              for sira in range(50)]
    assert len({str(parametreler) for parametreler in farkli}) > 40
    assert bozulma_parametreleri(bozulma_ureteci("video_1", 2), AYARLAR) != birinci


def test_olasiliklar_ve_araliklar_tutuyor():
    secimler = [bozulma_parametreleri(bozulma_ureteci("video_" + str(sira), 1), AYARLAR)
                for sira in range(2000)]
    for ad, ayar in AYARLAR.items():
        degerler = [secim[ad] for secim in secimler if secim[ad] is not None]
        assert abs(len(degerler) / len(secimler) - ayar["olasilik"]) < 0.05
        assert min(degerler) >= ayar["aralik"][0] and max(degerler) <= ayar["aralik"][1]
    assert all(isinstance(secim["jpeg"], int) for secim in secimler if secim["jpeg"] is not None)
