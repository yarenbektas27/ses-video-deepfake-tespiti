"""SBI harmanlamasının yalnızca yüz bölgesini değiştirdiğini ve tekrarlanabilir olduğunu doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.ayar import ayar_yukle
from deepfake_tespit.veri_isleme.video.sbi import (
    harmanlama_maskesi,
    kareleri_harmanla,
    sbi_parametreleri,
    sbi_ureteci,
)

BOYUT = 224


# Projenin SBI ayarlarıyla bir videonun parametrelerini döndürür; oran 1 sabitlenebilir.
def parametreler(dosya_id="video_1", kopya=1, oran=None):
    secilen = sbi_parametreleri(sbi_ureteci(dosya_id, kopya), ayar_yukle("video_clip.yaml")["sbi"])
    if oran is not None:
        secilen["oran"] = oran
    return secilen


# Ayrıntısı bol, rastgele bir yüz şeridi taklidi.
def kareler():
    return np.random.default_rng(0).integers(0, 256, (4, BOYUT, BOYUT, 3), dtype=np.uint8)


def test_maske_ortada_dolu_kenarlarda_bos():
    maske = harmanlama_maskesi(BOYUT, parametreler(oran=1.0))
    assert maske.shape == (BOYUT, BOYUT) and maske.dtype == np.float32
    assert maske[BOYUT // 2, BOYUT // 2] == pytest.approx(1.0, abs=1e-3)
    assert maske[:8, :8].max() < 1e-3 and maske[-8:, -8:].max() < 1e-3


def test_harmanlama_yalnizca_yuz_bolgesini_degistirir():
    girdi = kareler()
    cikti = kareleri_harmanla(girdi, parametreler(oran=1.0))
    assert cikti.shape == girdi.shape and cikti.dtype == np.uint8
    assert np.array_equal(cikti[:, :8, :8], girdi[:, :8, :8])
    orta = slice(BOYUT // 2 - 10, BOYUT // 2 + 10)
    assert np.abs(cikti[:, orta, orta].astype(int) - girdi[:, orta, orta].astype(int)).mean() > 5


def test_oran_harmanlamanin_gucunu_belirler():
    girdi = kareler()
    tam = kareleri_harmanla(girdi, parametreler(oran=1.0))
    yarim = kareleri_harmanla(girdi, parametreler(oran=0.5))
    fark_tam = np.abs(tam.astype(int) - girdi.astype(int)).mean()
    fark_yarim = np.abs(yarim.astype(int) - girdi.astype(int)).mean()
    assert 0 < fark_yarim < fark_tam


def test_parametreler_tekrarlanabilir_ve_videoya_bagli():
    birinci = parametreler()
    ayni = parametreler()
    assert all(np.array_equal(birinci[ad], ayni[ad]) for ad in birinci)
    farkli = parametreler("video_2")
    assert not all(np.array_equal(birinci[ad], farkli[ad]) for ad in birinci)
    assert not np.array_equal(parametreler(kopya=2)["yari_eksenler"], birinci["yari_eksenler"])
