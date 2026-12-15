"""Eğitim döngüsünün ve erken durdurmanın küçük bir yapay veride doğru çalıştığını doğrular.

Kullanım (proje kökünden):
    pytest
"""

import csv

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from deepfake_tespit.egitim.egitici import egit
from deepfake_tespit.egitim.erken_durdurma import ErkenDurdurma

AYARLAR = {
    "epoch_sayisi": 3,
    "ogrenme_orani": 0.05,
    "agirlik_azalmasi": 0.0,
    "sabir": 5,
    "amp": True,
}


# Sahte örneklerde ilk özelliği 6 birim kaydırılmış, kolay ayrılabilir yapay veri ve yükleyicisini
# döndürür. Bu ayrımda en iyi modelin bile EER'si yaklaşık %0,1; eşik (%10) bol pay bırakıyor.
def yapay_yukleyici(ornek_sayisi, tohum):
    uretec = torch.Generator().manual_seed(tohum)
    etiketler = (torch.rand(ornek_sayisi, generator=uretec) < 0.8).float()
    girdiler = torch.randn(ornek_sayisi, 8, generator=uretec)
    girdiler[:, 0] += 6 * etiketler
    return DataLoader(TensorDataset(girdiler, etiketler), batch_size=16), etiketler


# Girişten tek logit üreten en basit model.
class DogrusalModel(nn.Module):

    # Sekiz girişli tek bir doğrusal katman.
    def __init__(self):
        super().__init__()
        self.katman = nn.Linear(8, 1)

    # (batch, 8) girişten (batch,) logit döndürür.
    def forward(self, girdiler):
        return self.katman(girdiler).squeeze(1)


def test_erken_durdurma_sabir_dolunca_durur():
    erken_durdurma = ErkenDurdurma(sabir=2)
    assert erken_durdurma.guncelle(0.30) is True
    assert erken_durdurma.guncelle(0.20) is True
    assert erken_durdurma.guncelle(0.25) is False
    assert not erken_durdurma.durmali_mi()
    assert erken_durdurma.guncelle(0.21) is False
    assert erken_durdurma.durmali_mi()


def test_egitim_ogrenir_en_iyi_modeli_ve_gunlugu_kaydeder(tmp_path):
    # Modelin başlangıç ağırlıkları her çalıştırmada aynı olsun diye.
    torch.manual_seed(0)
    egitim_yukleyici, egitim_etiketleri = yapay_yukleyici(400, tohum=0)
    dev_yukleyici, _ = yapay_yukleyici(200, tohum=1)
    kayit_yolu = tmp_path / "model.pt"
    gunluk_yolu = tmp_path / "epochlar.csv"

    en_iyi = egit(DogrusalModel(), egitim_yukleyici, dev_yukleyici, egitim_etiketleri.numpy(),
                  AYARLAR, torch.device("cpu"), kayit_yolu, gunluk_yolu,
                  ek_bilgi={"not": "deneme"})

    assert en_iyi["metrikler"]["eer"] < 0.1
    assert len(en_iyi["skorlar"]) == 200
    assert kayit_yolu.exists()
    kayit = torch.load(kayit_yolu)
    assert kayit["not"] == "deneme" and kayit["epoch"] == en_iyi["epoch"]

    with open(gunluk_yolu, encoding="utf-8") as dosya:
        satirlar = list(csv.DictReader(dosya))
    assert len(satirlar) == AYARLAR["epoch_sayisi"]
