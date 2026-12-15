"""Konuşmacı bazlı bölmenin sızıntısız, dengeli ve tekrarlanabilir olduğunu doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK
from deepfake_tespit.veri_isleme.bolme import TARAFLAR, konusmaci_bazli_bol


# Biri çok kalabalık olmak üzere, kayıt sayıları ve gerçek oranları farklı 30 konuşmacılık tablo.
def ornek_tablo():
    uretec = np.random.default_rng(0)
    satirlar = []
    for numara in range(30):
        kayit_sayisi = 2000 if numara == 0 else int(uretec.integers(50, 600))
        gercek_orani = uretec.uniform(0.3, 0.9)
        for _ in range(kayit_sayisi):
            satirlar.append({"konusmaci": "k" + str(numara),
                             "etiket": int(uretec.random() > gercek_orani)})
    return pd.DataFrame(satirlar)


def test_her_konusmaci_tek_tarafta():
    atamalar = konusmaci_bazli_bol(ornek_tablo())
    assert set(atamalar.values()) == set(TARAFLAR)
    assert len(atamalar) == 30


def test_taraflar_dengeli():
    tablo = ornek_tablo()
    tablo["taraf"] = tablo["konusmaci"].map(konusmaci_bazli_bol(tablo))
    paylar = tablo["taraf"].value_counts(normalize=True)
    oranlar = tablo.groupby("taraf")["etiket"].apply(
        lambda etiketler: (etiketler == ETIKET_GERCEK).mean())
    assert abs(paylar.iloc[0] - paylar.iloc[1]) < 0.05
    assert abs(oranlar.iloc[0] - oranlar.iloc[1]) < 0.05


def test_ayni_tohumla_ayni_sonuc():
    tablo = ornek_tablo()
    assert konusmaci_bazli_bol(tablo, tohum=7) == konusmaci_bazli_bol(tablo, tohum=7)
