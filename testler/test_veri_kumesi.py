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
    TemsilVeriKumesi,
    pencereleri_birlestir,
    sinif_oraniyla_ornekle,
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
# Her bozulmanın kesin uygulandığı ayarlar; bozulmanın etkisi testlerde görünsün diye.
BOZULMA = {"acik": True, "olasilik": 1.0, "snr_araligi": [10, 10],
           "kesim_frekansi_araligi": [3000, 3000], "yanki_suresi_araligi": [0.3, 0.3],
           "sikistirma_duzeyi_araligi": [0.7, 0.7]}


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


def test_bozulma_yalnizca_egitimde_uygulanir(tmp_path):
    tablo = ornek_tablo_olustur(tmp_path)
    bozulma = {"acik": True, "olasilik": 1.0, "snr_araligi": [10, 10],
               "kesim_frekansi_araligi": [3000, 3000], "yanki_suresi_araligi": [0.3, 0.3]}
    temiz = SesVeriKumesi(tablo, AYARLAR, veri_koku=tmp_path)[0][0]
    degerlendirme = SesVeriKumesi(tablo, AYARLAR, veri_koku=tmp_path, bozulma_ayarlari=bozulma)
    egitim = SesVeriKumesi(tablo, AYARLAR, egitim_mi=True, veri_koku=tmp_path,
                           bozulma_ayarlari=bozulma)
    # Kısa kayıt eğitimde de baştan alınır; fark yalnızca bozulmadan gelir.
    assert torch.equal(degerlendirme[0][0], temiz)
    assert not torch.equal(egitim[0][0], temiz)
    assert egitim[0][0].shape == (KESIT_UZUNLUGU,)


def test_temsil_veri_kumesi_tek_pencere_ya_da_pencereler_verir(tmp_path):
    tablo = ornek_tablo_olustur(tmp_path)
    tek = TemsilVeriKumesi(tablo, AYARLAR, veri_koku=tmp_path)
    pencereli = TemsilVeriKumesi(tablo, AYARLAR, pencere_adimi_sn=2.0, veri_koku=tmp_path)
    assert tek[1].shape == (1, KESIT_UZUNLUGU)
    assert pencereli[1].shape == (4, KESIT_UZUNLUGU)
    # Tek pencere, değerlendirmedeki SesVeriKumesi ile aynı kesit olmalı.
    assert torch.equal(tek[1][0], SesVeriKumesi(tablo, AYARLAR, veri_koku=tmp_path)[1][0])


def test_bozulmali_kopya_tekrarlanabilir_ve_kopyalar_farkli(tmp_path):
    tablo = ornek_tablo_olustur(tmp_path)

    # Aynı kopya numarası, ayrı kurulmuş veri kümelerinde de aynı bozulmayı vermeli.
    def kopya(numara):
        return TemsilVeriKumesi(tablo, AYARLAR, bozulma_ayarlari=BOZULMA, kopya_no=numara,
                                veri_koku=tmp_path)[0]

    temiz = TemsilVeriKumesi(tablo, AYARLAR, veri_koku=tmp_path)[0]
    assert torch.equal(kopya(1), kopya(1))
    assert not torch.equal(kopya(1), kopya(2))
    assert not torch.equal(kopya(1), temiz)
    assert kopya(1).shape == temiz.shape


def test_bozulmali_kopya_ayarsiz_hata_verir(tmp_path):
    with pytest.raises(ValueError):
        TemsilVeriKumesi(ornek_tablo_olustur(tmp_path), AYARLAR, kopya_no=1, veri_koku=tmp_path)


def test_pencereleri_birlestir_kayitlarin_pencere_sayisini_tutar(tmp_path):
    veri_kumesi = TemsilVeriKumesi(ornek_tablo_olustur(tmp_path), AYARLAR, pencere_adimi_sn=2.0,
                                   veri_koku=tmp_path)
    yukleyici = DataLoader(veri_kumesi, batch_size=2, collate_fn=pencereleri_birlestir)
    pencereler, pencere_sayilari = next(iter(yukleyici))
    assert pencere_sayilari == [1, 4]
    assert pencereler.shape == (5, KESIT_UZUNLUGU)


def test_sinif_oraniyla_ornekle_orani_korur_ve_tekrarlanabilir():
    tablo = pd.DataFrame({"dosya_id": [str(sira) for sira in range(100)],
                          "etiket": [0] * 10 + [1] * 90})
    secilen = sinif_oraniyla_ornekle(tablo, 20)
    assert len(secilen) == 20
    assert (secilen["etiket"] == 0).sum() == 2
    assert secilen.equals(sinif_oraniyla_ornekle(tablo, 20))
    assert sinif_oraniyla_ornekle(tablo, None) is tablo
