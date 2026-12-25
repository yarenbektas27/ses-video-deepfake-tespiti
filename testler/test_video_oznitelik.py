"""Frekans spektrumunun ve halka ortalamasının doğru hesaplandığını doğrular: halkalar merkeze
uzaklığa göre ortalanıyor, tek frekanslı bir desen kendi halkasında tepe veriyor, bulanıklaştırma
yüksek frekansları azaltıyor.

Kullanım (proje kökünden):
    pytest
"""

import cv2
import numpy as np
import pandas as pd
import pytest

from deepfake_tespit.oznitelikler.video_oznitelik import (
    egitim_bolumleri,
    halka_ortalamasi,
    oznitelik_parcasi_oku,
    log_guc_spektrumu,
    merkez_uzakliklari,
    veri_setlerini_oku,
    video_spektrum_ozniteligi,
)

BOYUT = 64


def test_merkez_uzakliklari_ortada_sifir_ve_simetrik():
    uzaklik = merkez_uzakliklari(BOYUT, BOYUT)
    assert uzaklik[BOYUT // 2, BOYUT // 2] == 0
    assert uzaklik[BOYUT // 2, BOYUT // 2 + 10] == uzaklik[BOYUT // 2 - 10, BOYUT // 2] == 10


def test_halka_ortalamasi_her_halkanin_ortalamasini_verir():
    # Her pikselin değeri kendi uzaklığı: k. halkanın ortalaması k olmalı.
    goruntu = merkez_uzakliklari(BOYUT, BOYUT).astype(float)
    assert np.allclose(halka_ortalamasi(goruntu), np.arange(BOYUT // 2))
    yigin = np.broadcast_to(goruntu, (2, 3, BOYUT, BOYUT))
    assert halka_ortalamasi(yigin).shape == (2, 3, BOYUT // 2)


def test_tek_frekansli_desen_kendi_halkasinda_tepe_verir():
    frekans = 20
    sutunlar = np.arange(BOYUT)
    desen = np.tile(127 + 100 * np.cos(2 * np.pi * frekans * sutunlar / BOYUT), (BOYUT, 1))
    halkalar = halka_ortalamasi(log_guc_spektrumu(desen))
    # Halkanın ortalaması iki tepe noktasını ~125 pikselle ortaladığı için tepe yerel: kendi
    # halkası, 3 halka içerideki ve dışarıdaki halkalardan belirgin şekilde yüksek.
    assert halkalar[frekans] > halkalar[frekans - 3] + 2
    assert halkalar[frekans] > halkalar[frekans + 3] + 2


def test_rgb_ile_gri_ayni_spektrumu_verir():
    gri = np.random.default_rng(0).uniform(0, 255, (BOYUT, BOYUT))
    rgb = np.stack([gri, gri, gri], axis=-1)
    assert np.allclose(log_guc_spektrumu(rgb), log_guc_spektrumu(gri))


def test_bulaniklastirma_yuksek_frekanslari_azaltir():
    gurultu = np.random.default_rng(0).uniform(0, 255, (BOYUT, BOYUT))
    bulanik = cv2.GaussianBlur(gurultu, (0, 0), 2)
    keskin_halkalar = halka_ortalamasi(log_guc_spektrumu(gurultu))
    bulanik_halkalar = halka_ortalamasi(log_guc_spektrumu(bulanik))
    assert bulanik_halkalar[-8:].mean() < keskin_halkalar[-8:].mean() - 5


def test_video_ozniteligi_karelerin_ortalamasi():
    kareler = np.random.default_rng(0).integers(0, 255, (16, BOYUT, BOYUT, 3)).astype(np.uint8)
    oznitelik = video_spektrum_ozniteligi(kareler)
    assert oznitelik.shape == (BOYUT // 2,)
    beklenen = np.mean([halka_ortalamasi(log_guc_spektrumu(kare)) for kare in kareler], axis=0)
    assert np.allclose(oznitelik, beklenen)


def test_oznitelik_parcasi_oku_dosyalari_birlikte_okur_ve_denetler(tmp_path):
    np.save(tmp_path / "set_train_X.npy", np.zeros((3, 4)))
    pd.DataFrame({"dosya_id": ["a", "b", "c"], "etiket": [0, 1, 1]}).to_csv(
        tmp_path / "set_train_bilgi.csv", index=False)
    oznitelikler, bilgi = oznitelik_parcasi_oku(tmp_path, "set", "train")
    assert oznitelikler.shape == (3, 4) and list(bilgi["dosya_id"]) == ["a", "b", "c"]
    with pytest.raises(FileNotFoundError):
        oznitelik_parcasi_oku(tmp_path, "set", "val")
    kisa_bilgi = pd.DataFrame({"dosya_id": ["a"], "etiket": [0]})
    kisa_bilgi.to_csv(tmp_path / "set_train_bilgi.csv", index=False)
    with pytest.raises(ValueError):
        oznitelik_parcasi_oku(tmp_path, "set", "train")


def test_veri_setlerini_oku_parcalari_sirayla_ekler(tmp_path):
    for ad, sayi in [("bir", 2), ("iki", 3)]:
        np.save(tmp_path / (ad + "_val_X.npy"), np.full((sayi, 4), sayi))
        pd.DataFrame({"dosya_id": [ad + str(sira) for sira in range(sayi)],
                      "etiket": [0] * sayi}).to_csv(tmp_path / (ad + "_val_bilgi.csv"),
                                                    index=False)
    oznitelikler, bilgi = veri_setlerini_oku(tmp_path, ["iki", "bir"], "val")
    assert oznitelikler.shape == (5, 4)
    assert list(oznitelikler[:, 0]) == [3, 3, 3, 2, 2]
    assert list(bilgi["veri_seti"]) == ["iki"] * 3 + ["bir"] * 2
    assert list(bilgi.index) == list(range(5))


def test_egitim_bolumleri_bozulmali_kopyalari_ekler():
    assert egitim_bolumleri(False, 2) == ["train"]
    assert egitim_bolumleri(True, 2) == ["train", "train_bozulmali1", "train_bozulmali2"]
