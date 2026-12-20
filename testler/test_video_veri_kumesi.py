"""Şerit veri kümesinin şeritleri doğru biçimde ve gerekirse maskeli verdiğini doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
from torch.utils.data import DataLoader

from deepfake_tespit.ayar import ayar_yukle
from deepfake_tespit.veri_isleme.video.kareler import seridi_kaydet
from deepfake_tespit.veri_isleme.video.sbi import sbi_parametreleri, sbi_ureteci
from deepfake_tespit.veri_isleme.video.veri_kumesi import SeritVeriKumesi

BOYUT = 32
KARE_SAYISI = 4
JPEG_KALITESI = 95


# Her karesi tek renk olan bir şerit dosyası yazar ve yolunu döndürür.
def serit_yaz(klasor, ad, parlaklik):
    kareler = np.full((KARE_SAYISI, BOYUT, BOYUT, 3), parlaklik, dtype=np.uint8)
    yol = klasor / (ad + ".jpg")
    seridi_kaydet(kareler, yol, JPEG_KALITESI)
    return yol


def test_veri_kumesi_seritleri_sirayla_ve_dogru_boyutta_verir(tmp_path):
    yollar = [serit_yaz(tmp_path, "a", 50), serit_yaz(tmp_path, "b", 200)]
    veri_kumesi = SeritVeriKumesi(yollar, BOYUT)
    assert len(veri_kumesi) == 2
    serit = veri_kumesi[1]
    assert tuple(serit.shape) == (KARE_SAYISI, BOYUT, BOYUT, 3)
    assert abs(int(serit.float().mean()) - 200) <= 2


def test_maske_sag_alt_koseyi_siyaha_boyar(tmp_path):
    yol = serit_yaz(tmp_path, "a", 200)
    serit = SeritVeriKumesi([yol], BOYUT, maske=8)[0]
    assert (serit[:, -8:, -8:, :] == 0).all()
    assert serit[:, :-8, :, :].float().mean() > 190


def test_dataloader_seritleri_toplu_verir(tmp_path):
    yollar = [serit_yaz(tmp_path, str(sira), 10 * sira) for sira in range(5)]
    toplular = list(DataLoader(SeritVeriKumesi(yollar, BOYUT), batch_size=2))
    boyutlar = [tuple(toplu.shape)[0] for toplu in toplular]
    assert boyutlar == [2, 2, 1]
    assert all(tuple(toplu.shape)[1:] == (KARE_SAYISI, BOYUT, BOYUT, 3) for toplu in toplular)


def test_bozulma_maskeden_once_uygulanir_ve_kose_siyah_kalir(tmp_path):
    yol = serit_yaz(tmp_path, "a", 200)
    bozulma = {"olcek": 0.5, "bulaniklik": 2.0, "jpeg": 30}
    serit = SeritVeriKumesi([yol], BOYUT, maske=8, bozulmalar=[bozulma])[0]
    assert (serit[:, -8:, -8:, :] == 0).all()
    with pytest.raises(ValueError):
        SeritVeriKumesi([yol], BOYUT, bozulmalar=[])


def test_sbi_bozulmadan_once_uygulanir(tmp_path):
    yol = serit_yaz(tmp_path, "a", 200)
    sbi = sbi_parametreleri(sbi_ureteci("a", 1), ayar_yukle("video_clip.yaml")["sbi"])
    serit = SeritVeriKumesi([yol], BOYUT, sbi=[sbi])[0]
    assert tuple(serit.shape) == (KARE_SAYISI, BOYUT, BOYUT, 3)
    with pytest.raises(ValueError):
        SeritVeriKumesi([yol], BOYUT, sbi=[sbi, sbi])
