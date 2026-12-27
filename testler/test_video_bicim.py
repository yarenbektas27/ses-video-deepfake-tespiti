"""Şeritlerin biçim ölçümlerini doğrular: siyah bantlar doğru yükseklikte bulunuyor, tamamen
koyu ya da hiç koyu olmayan kareler doğru sayılıyor, tekrar eden kareler sayılıyor ve küçük
JPEG farkları tekrar sayılıyor.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np

from deepfake_tespit.veri_isleme.video.bicim import (
    KOYU_ESIK,
    TEKRAR_ESIGI,
    bastaki_dogru_sayisi,
    serit_olcumleri,
    siyah_bantlar,
    tekrar_sayisi,
)

KARE_SAYISI = 4
BOYUT = 32


# Her karesi farklı, düzgün olmayan (satırları değişen) parlak kareler üretir.
def parlak_kareler(tohum=0):
    uretec = np.random.default_rng(tohum)
    return uretec.integers(60, 250, (KARE_SAYISI, BOYUT, BOYUT, 3)).astype(np.uint8)


def test_bastaki_dogru_sayisi():
    assert bastaki_dogru_sayisi([True, True, False, True]) == 2
    assert bastaki_dogru_sayisi([False, True]) == 0
    assert bastaki_dogru_sayisi([True, True, True]) == 3


def test_siyah_bantlar_ust_ve_alt_yuksekligini_bulur():
    kareler = parlak_kareler()
    kareler[:, :5] = 0
    kareler[:, -3:] = KOYU_ESIK - 2
    assert siyah_bantlar(kareler) == (5, 3)


def test_bantsiz_ve_tamamen_koyu_kareler():
    assert siyah_bantlar(parlak_kareler()) == (0, 0)
    koyu = np.zeros((KARE_SAYISI, BOYUT, BOYUT, 3), dtype=np.uint8)
    assert siyah_bantlar(koyu) == (BOYUT, BOYUT)


def test_koyu_ama_desenli_satir_bant_sayilmaz():
    kareler = parlak_kareler()
    # Ortalaması düşük ama satır içinde sapması büyük (yazı gibi) bir satır
    kareler[:, 0] = 0
    kareler[:, 0, ::4] = 120
    assert siyah_bantlar(kareler)[0] == 0


def test_tekrar_sayisi_ayni_ve_neredeyse_ayni_kareleri_sayar():
    kareler = parlak_kareler()
    kareler[1] = kareler[0]
    neredeyse = kareler[2].astype(np.int16)
    neredeyse[0, 0, 0] += 1 if neredeyse[0, 0, 0] < 255 else -1
    kareler[3] = neredeyse.astype(np.uint8)
    # 0-1 aynı, 2-3 tek pikselde farklı (ortalama fark eşiğin çok altında), 1-2 farklı
    assert tekrar_sayisi(kareler) == 2
    assert 1 / (BOYUT * BOYUT * 3) < TEKRAR_ESIGI


def test_serit_olcumleri_hepsini_birlikte_verir():
    kareler = parlak_kareler()
    kareler[:, :2] = 0
    kareler[2] = kareler[1]
    assert serit_olcumleri(kareler) == {"ust_bant": 2, "alt_bant": 0, "tekrar": 1}
