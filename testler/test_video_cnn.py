"""EfficientNet karşılaştırmasının parçalarını doğrular: modelin çıkış boyutu ve normalizasyonu,
kare veri kümesinin sırası, normalizasyonu ve yatay çevirmesi, logit hesabı ve şeridi olan
videoların tablosu. ImageNet ağırlıkları testlerde indirilmez.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from deepfake_tespit.egitim.egitici import logitleri_hesapla
from deepfake_tespit.mimariler.video_cnn import KareSiniflandirici, normalizasyon
from deepfake_tespit.veri_isleme.video.kareler import seridi_kaydet
from deepfake_tespit.veri_isleme.video.serit_tablosu import serit_yollari, seritli_videolar
from deepfake_tespit.veri_isleme.video.veri_kumesi import KareVeriKumesi

BOYUT = 32
KARE_SAYISI = 4


# k. karesinin parlaklığı 40 * (k + 1) olan, sol yarısı sağ yarısından koyu bir şerit yazar.
def serit_yaz(yol):
    kareler = []
    for sira in range(KARE_SAYISI):
        kare = np.full((BOYUT, BOYUT, 3), 40 * (sira + 1), dtype=np.uint8)
        kare[:, :BOYUT // 2] //= 2
        kareler.append(kare)
    seridi_kaydet(kareler, yol, 95)
    return yol


def test_model_kare_basina_tek_logit_verir():
    model = KareSiniflandirici("efficientnet_b0", onceden_egitilmis=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(3, 3, 64, 64)).shape == (3,)
    ortalama, sapma = normalizasyon(model)
    assert ortalama.tolist() == pytest.approx([0.485, 0.456, 0.406])
    assert sapma.tolist() == pytest.approx([0.229, 0.224, 0.225])


def test_kare_kumesi_sirasi_ve_normalizasyonu(tmp_path):
    yollar = [serit_yaz(tmp_path / "a.jpg"), serit_yaz(tmp_path / "b.jpg")]
    kume = KareVeriKumesi(yollar, [0, 1], BOYUT, torch.zeros(3), torch.ones(3), KARE_SAYISI)
    assert len(kume) == 8
    assert kume.kare_etiketleri() == [0.0] * 4 + [1.0] * 4
    kare, etiket = kume[6]
    assert kare.shape == (3, BOYUT, BOYUT) and kare.dtype == torch.float32
    assert etiket.item() == 1.0
    assert float(kare[:, :, BOYUT // 2:].mean()) == pytest.approx(3 * 40 / 255, abs=0.03)
    normalize = KareVeriKumesi(yollar, [0, 1], BOYUT, torch.full((3,), 0.5),
                               torch.full((3,), 0.25), KARE_SAYISI)
    assert torch.allclose(normalize[6][0], (kare - 0.5) / 0.25)
    with pytest.raises(ValueError):
        KareVeriKumesi(yollar, [0], BOYUT, torch.zeros(3), torch.ones(3), KARE_SAYISI)


def test_cevirme_yalnizca_istenince_ve_yari_yariya(tmp_path):
    yollar = [serit_yaz(tmp_path / "a.jpg")]
    duz = KareVeriKumesi(yollar, [0], BOYUT, torch.zeros(3), torch.ones(3), KARE_SAYISI)
    cevrilen = KareVeriKumesi(yollar, [0], BOYUT, torch.zeros(3), torch.ones(3), KARE_SAYISI,
                              cevir=True)
    torch.manual_seed(0)
    sonuclar = []
    for _ in range(40):
        kare = cevrilen[0][0]
        sonuclar.append(bool(kare[:, :, 0].mean() > kare[:, :, -1].mean()))
    assert 10 < sum(sonuclar) < 30
    kare = duz[0][0]
    assert kare[:, :, 0].mean() < kare[:, :, -1].mean()


def test_logitler_modelin_ciktisi_ve_float64():
    girdiler = torch.randn(10, 4)
    etiketler = torch.tensor([0, 1] * 5)
    model = torch.nn.Sequential(torch.nn.Linear(4, 1), torch.nn.Flatten(0))
    yukleyici = DataLoader(list(zip(girdiler, etiketler)), batch_size=3)
    cikan_etiketler, logitler = logitleri_hesapla(model, yukleyici, torch.device("cpu"), False)
    assert logitler.dtype == np.float64
    assert cikan_etiketler.tolist() == etiketler.tolist()
    with torch.no_grad():
        np.testing.assert_allclose(logitler, model(girdiler).numpy(), rtol=1e-6)


def test_seritli_videolar_bolum_ve_durumla_birlesir(tmp_path):
    ortak = {"yol": "x", "kimlik": "k", "kaynak_kimlik": "", "alt_kume": "a", "uretici": "",
             "sahte_turu": "gercek", "etiket": 0, "bolum": "train", "genislik": 640,
             "yukseklik": 360}
    for veri_seti, kimlikler in [("celebdf_v2", ["c1", "c2"]), ("genvideo", ["00007"])]:
        pd.DataFrame([{**ortak, "dosya_id": kimlik, "veri_seti": veri_seti}
                      for kimlik in kimlikler]).to_csv(tmp_path / (veri_seti + "_tablo.csv"),
                                                       index=False)
    pd.DataFrame({"dosya_id": ["c1", "c2", "00007"], "veri_seti": ["celebdf_v2"] * 2
                  + ["genvideo"], "bolum": ["train", "val", "val"]}).to_csv(
        tmp_path / "video_bolumleri.csv", index=False)
    pd.DataFrame({"dosya_id": ["c1", "c2", "00007"], "veri_seti": ["celebdf_v2"] * 2
                  + ["genvideo"], "durum": ["tamam", "yuz_yok", "tamam"]}).to_csv(
        tmp_path / "yuz_bilgileri.csv", index=False)
    videolar = seritli_videolar("yuz", tablo_klasoru=tmp_path, bolum_klasoru=tmp_path)
    assert videolar["dosya_id"].tolist() == ["c1", "00007"]
    assert videolar["bolum"].tolist() == ["train", "val"]
    assert videolar["cozunurluk"].tolist() == ["640x360"] * 2
    yollar = serit_yollari(videolar, "yuz")
    assert [yol.parent.name + "/" + yol.name for yol in yollar] == ["celebdf_v2/c1.jpg",
                                                                    "genvideo/00007.jpg"]


def test_seritli_videolar_ayri_veri_setinde_kendi_tablolarini_okur(tmp_path):
    pd.DataFrame([{"dosya_id": kimlik, "yol": "x", "kimlik": kimlik, "kaynak_kimlik": "",
                   "alt_kume": "msrvtt", "uretici": "gercek", "sahte_turu": "gercek",
                   "etiket": 0, "bolum": "val", "veri_seti": "msrvtt", "genislik": 320,
                   "yukseklik": 240} for kimlik in ["video0", "video1"]]).to_csv(
        tmp_path / "msrvtt_tablo.csv", index=False)
    pd.DataFrame({"dosya_id": ["video0", "video1"], "veri_seti": ["msrvtt"] * 2,
                  "durum": ["yuz_yok", "tamam"]}).to_csv(tmp_path / "yuz_bilgileri_msrvtt.csv",
                                                         index=False)
    # Ortak tablolar ve bölme listesi okunmamalı; klasörde yoklar.
    videolar = seritli_videolar("yuz", "msrvtt", tablo_klasoru=tmp_path, bolum_klasoru=tmp_path)
    assert videolar["dosya_id"].tolist() == ["video1"]
    assert videolar["bolum"].tolist() == ["val"]
    assert videolar["cozunurluk"].tolist() == ["320x240"]
