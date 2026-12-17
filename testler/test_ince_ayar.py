"""XLS-R ince ayar döngüsünün parçalarını ve küçük bir modelle uçtan uca çalışmasını doğrular.

Gerçek XLS-R indirilmiyor; conftest.py'deki küçük model ve geçici klasörde üretilen kısa sahte ses
kayıtları kullanılıyor.

Kullanım (proje kökünden):
    pytest
"""

import csv

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from deepfake_tespit.ayar import ayar_yukle
from deepfake_tespit.egitim.egitici import epoch_egit, pencereli_skorlari_hesapla
from deepfake_tespit.egitim.ince_ayar import (
    EPOCH_SUTUNLARI,
    ince_ayar_egit,
    isinma_azalma_zamanlayicisi,
    yari_hassas_durum,
)
from deepfake_tespit.mimariler.ses_xlsr import model_olustur
from deepfake_tespit.veri_isleme.ses.veri_kumesi import (
    SesVeriKumesi,
    TemsilVeriKumesi,
    pencereleri_birlestir,
)

# Projenin gerçek ön işleme ayarları; testler hızlı olsun diye yalnızca kesit 1 saniyeye indirildi.
ON_ISLEME = {**ayar_yukle("ses_veri.yaml")["on_isleme"], "kesit_suresi": 1.0}
ORNEKLEME_HIZI = ON_ISLEME["ornekleme_hizi"]
MODEL_AYARLARI = {"gizli_boyut": 8, "dropout": 0.3, "katman_atlama_olasiligi": 0.0,
                  "zaman_maskesi_olasiligi": 0.0}
EGITIM_AYARLARI = {"epoch_sayisi": 2, "xlsr_ogrenme_orani": 1e-5, "bas_ogrenme_orani": 1e-3,
                   "agirlik_azalmasi": 0.01, "isinma_orani": 0.1, "gradyan_kirpma": 1.0,
                   "amp": False, "amp_veri_tipi": "bfloat16", "degerlendirme_batch": 4}


def test_zamanlayici_isinir_sonra_sifira_iner():
    parametre = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parametre], lr=1.0)
    zamanlayici = isinma_azalma_zamanlayicisi(optimizer, toplam_adim=10, isinma_adimi=2)
    oranlar = [optimizer.param_groups[0]["lr"]]
    for _ in range(10):
        optimizer.step()
        zamanlayici.step()
        oranlar.append(optimizer.param_groups[0]["lr"])
    assert oranlar[0] == 0.0
    assert oranlar[1] == pytest.approx(0.5)
    assert oranlar[2] == pytest.approx(1.0)
    assert oranlar[6] == pytest.approx(0.5)
    assert oranlar[10] == pytest.approx(0.0)


def test_epoch_egit_bfloat16_kirpma_ve_zamanlayiciyla_calisir():
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    girdiler = torch.randn(32, 4)
    etiketler = (girdiler[:, 0] > 0).float()
    yukleyici = DataLoader(TensorDataset(girdiler, etiketler), batch_size=8)

    # Modelin çıktısı (batch, 1); kayıp (batch,) etiketlerle karşılaştırılsın diye düzleştirilir.
    def kayip_fonksiyonu(logitler, hedefler):
        return nn.functional.binary_cross_entropy_with_logits(logitler.squeeze(1), hedefler)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    zamanlayici = isinma_azalma_zamanlayicisi(optimizer, toplam_adim=4, isinma_adimi=1)
    olcekleyici = torch.amp.GradScaler("cpu", enabled=False)
    kayip = epoch_egit(model, yukleyici, kayip_fonksiyonu, optimizer, olcekleyici,
                       torch.device("cpu"), amp=True, amp_veri_tipi=torch.bfloat16,
                       zamanlayici=zamanlayici, gradyan_kirpma=1.0)
    assert np.isfinite(kayip)
    assert zamanlayici.last_epoch == len(yukleyici)


def test_pencereli_skorlar_pencere_olasiliklarinin_ortalamasi():
    # Model her pencerenin ortalamasını logit olarak verir; pencereler sabit değerli.
    class OrtalamaModeli(nn.Module):

        # (pencere, örnek) boyutundaki girdinin satır ortalamalarını döndürür.
        def forward(self, pencereler):
            return pencereler.mean(dim=1)

    pencereler = torch.tensor([[0.0, 0.0], [2.0, 2.0], [-1.0, -1.0]])
    yukleyici = [(pencereler, [2, 1])]
    skorlar = pencereli_skorlari_hesapla(OrtalamaModeli(), yukleyici, torch.device("cpu"),
                                         amp=False, batch=2)
    beklenen = [(0.5 + torch.sigmoid(torch.tensor(2.0)).item()) / 2,
                torch.sigmoid(torch.tensor(-1.0)).item()]
    assert np.allclose(skorlar, beklenen)


# Geçici klasörde uzunlukları farklı sahte kayıtlar ve tablo oluşturur; yarısı gerçek, yarısı sahte.
def sahte_tablo_olustur(klasor, kayit_sayisi, on_ek):
    uretec = np.random.default_rng(len(on_ek))
    satirlar = []
    for sira in range(kayit_sayisi):
        sure = uretec.uniform(0.5, 3.0)
        dalga = 0.3 * uretec.standard_normal(int(sure * ORNEKLEME_HIZI))
        yol = on_ek + "_" + str(sira) + ".wav"
        sf.write(klasor / yol, dalga, ORNEKLEME_HIZI)
        satirlar.append({"dosya_id": on_ek + str(sira), "yol": yol, "etiket": sira % 2})
    return pd.DataFrame(satirlar)


def test_ince_ayar_uctan_uca_calisir_ve_en_iyi_modeli_kaydeder(tmp_path, minik_xlsr_klasoru):
    torch.manual_seed(0)
    egitim = sahte_tablo_olustur(tmp_path, 8, "egitim")
    dev = sahte_tablo_olustur(tmp_path, 4, "dev")
    gelistirme = sahte_tablo_olustur(tmp_path, 4, "gelistirme")
    yukleyiciler = {
        "egitim": DataLoader(SesVeriKumesi(egitim, ON_ISLEME, egitim_mi=True,
                                           veri_koku=tmp_path), batch_size=4, shuffle=True),
        "dev": DataLoader(SesVeriKumesi(dev, ON_ISLEME, veri_koku=tmp_path), batch_size=4),
        "gelistirme": DataLoader(TemsilVeriKumesi(gelistirme, ON_ISLEME, pencere_adimi_sn=0.5,
                                                  veri_koku=tmp_path),
                                 batch_size=2, collate_fn=pencereleri_birlestir),
    }
    model = model_olustur(minik_xlsr_klasoru, MODEL_AYARLARI)
    kayit_yolu = tmp_path / "model.pt"
    gunluk_yolu = tmp_path / "epochlar.csv"

    en_iyi = ince_ayar_egit(model, yukleyiciler, egitim["etiket"],
                            gelistirme["etiket"].to_numpy(), EGITIM_AYARLARI, torch.device("cpu"),
                            kayit_yolu, gunluk_yolu, ek_bilgi={"not": "deneme"})

    with open(gunluk_yolu, encoding="utf-8") as dosya:
        satirlar = list(csv.DictReader(dosya))
    assert len(satirlar) == EGITIM_AYARLARI["epoch_sayisi"]
    assert list(satirlar[0]) == EPOCH_SUTUNLARI
    assert en_iyi["epoch"] in (1, 2)
    assert len(en_iyi["katman_olasiliklari"]) == model.xlsr.config.num_hidden_layers + 1
    assert sum(en_iyi["katman_olasiliklari"]) == pytest.approx(1.0, abs=1e-3)

    kayit = torch.load(kayit_yolu, weights_only=False)
    assert kayit["epoch"] == en_iyi["epoch"]
    assert kayit["not"] == "deneme"
    assert kayit["model"]["katman_agirliklari"].dtype == torch.float16
    # Kaydedilen yarım hassasiyetli ağırlıklar aynı mimariye geri yüklenebilmeli.
    yeni_model = model_olustur(minik_xlsr_klasoru, MODEL_AYARLARI)
    yeni_model.load_state_dict({ad: deger.float() if deger.is_floating_point() else deger
                                for ad, deger in kayit["model"].items()})


def test_yari_hassas_durum_kayan_noktalilari_float16_yapar():
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    durum = yari_hassas_durum(model)
    assert durum["0.weight"].dtype == torch.float16
    # Sayaç gibi tam sayı değerler olduğu gibi kalmalı.
    assert durum["1.num_batches_tracked"].dtype == torch.int64
