"""Ses veri kümesinin doğru boyutta dalga ve etiket verdiğini ve tabloyu doğru süzdüğünü doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.veri_isleme.ses.veri_kumesi import (
    PencereliSesVeriKumesi,
    SesVeriKumesi,
    tablo_oku,
)

ORNEKLEME_HIZI = 16000
AYARLAR = {
    "ornekleme_hizi": ORNEKLEME_HIZI,
    "kesit_suresi": 4.0,
    "uzatma_yontemi": "tekrar",
    "tepe_normalize": True,
    "sessizlik_kirp": True,
    "sessizlik_esigi_db": 40,
}
KESIT_UZUNLUGU = 64000


# Geçici klasöre biri kısa (1 sn), biri uzun (10 sn) iki ses dosyası yazar ve tablolarını döndürür.
def ornek_tablo_olustur(klasor):
    uretec = np.random.default_rng(0)
    satirlar = []
    for ad, sure, etiket in [("kisa.wav", 1.0, ETIKET_GERCEK), ("uzun.wav", 10.0, ETIKET_SAHTE)]:
        ses = 0.3 * uretec.standard_normal(int(sure * ORNEKLEME_HIZI)).astype(np.float32)
        sf.write(klasor / ad, ses, ORNEKLEME_HIZI)
        satirlar.append({"yol": ad, "etiket": etiket, "bolum": "train"})
    return pd.DataFrame(satirlar)


def test_ornek_dogru_boyutta_ve_etiketle_gelir(tmp_path):
    veri_kumesi = SesVeriKumesi(ornek_tablo_olustur(tmp_path), AYARLAR, veri_koku=tmp_path)
    assert len(veri_kumesi) == 2

    dalga, etiket = veri_kumesi[0]
    assert dalga.shape == (KESIT_UZUNLUGU,)
    assert dalga.dtype == torch.float32
    assert etiket.item() == ETIKET_GERCEK
    assert veri_kumesi[1][1].item() == ETIKET_SAHTE


def test_degerlendirmede_ayni_kayit_hep_ayni_gelir(tmp_path):
    veri_kumesi = SesVeriKumesi(ornek_tablo_olustur(tmp_path), AYARLAR, veri_koku=tmp_path)
    assert torch.equal(veri_kumesi[1][0], veri_kumesi[1][0])


def test_egitimde_uzun_kayittan_farkli_dilimler_kesilir(tmp_path):
    veri_kumesi = SesVeriKumesi(ornek_tablo_olustur(tmp_path), AYARLAR, egitim_mi=True,
                                veri_koku=tmp_path)
    assert not torch.equal(veri_kumesi[1][0], veri_kumesi[1][0])


def test_dataloader_batch_olusturur(tmp_path):
    veri_kumesi = SesVeriKumesi(ornek_tablo_olustur(tmp_path), AYARLAR, veri_koku=tmp_path)
    dalgalar, etiketler = next(iter(DataLoader(veri_kumesi, batch_size=2)))
    assert dalgalar.shape == (2, KESIT_UZUNLUGU)
    assert etiketler.shape == (2,)


def test_tablo_oku_bolume_gore_suzer(tmp_path):
    pd.DataFrame({
        "yol": ["a.flac", "b.flac", "c.flac"],
        "etiket": [0, 1, 1],
        "bolum": ["train", "dev", "train"],
    }).to_csv(tmp_path / "deneme_tablo.csv", index=False)
    tablo = tablo_oku("deneme", "train", tablo_klasoru=tmp_path)
    assert list(tablo["yol"]) == ["a.flac", "c.flac"]


def test_tablo_yoksa_hata_verir(tmp_path):
    with pytest.raises(FileNotFoundError):
        tablo_oku("olmayan", tablo_klasoru=tmp_path)


def test_pencereli_veri_kumesi_uzun_kaydi_pencerelere_boler(tmp_path):
    veri_kumesi = PencereliSesVeriKumesi(ornek_tablo_olustur(tmp_path), AYARLAR,
                                         pencere_adimi_sn=2.0, veri_koku=tmp_path)
    kisa, _ = veri_kumesi[0]
    uzun, etiket = veri_kumesi[1]
    assert kisa.shape == (1, KESIT_UZUNLUGU)
    # Gürültü kaydı kırpılmaz: 10 sn, 4 sn pencere, 2 sn adım -> 0, 2, 4, 6 -> 4 pencere.
    assert uzun.shape == (4, KESIT_UZUNLUGU)
    assert etiket.item() == ETIKET_SAHTE
