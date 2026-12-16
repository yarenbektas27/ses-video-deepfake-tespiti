"""Konuşmacı bazlı bölmenin sızıntısız, dengeli ve tekrarlanabilir olduğunu doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pandas as pd
import pytest

from deepfake_tespit.ayar import ETIKET_GERCEK
from deepfake_tespit.veri_isleme.bolme import TARAFLAR, itw_yarisi_sec, konusmaci_bazli_bol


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


def test_itw_yarisi_sec_listedekileri_secer_ve_sirayi_korur(tmp_path):
    liste = pd.DataFrame({"dosya_id": ["c", "a"]})
    liste.to_csv(tmp_path / "in_the_wild_gelistirme.csv", index=False)
    tablo = pd.DataFrame({"dosya_id": ["a", "b", "c"], "etiket": [0, 1, 0]})
    secilen = itw_yarisi_sec(tablo, "gelistirme", bolum_klasoru=tmp_path)
    assert list(secilen["dosya_id"]) == ["a", "c"]


def test_itw_yarisi_sec_hatali_taraf_ve_eksik_liste(tmp_path):
    tablo = pd.DataFrame({"dosya_id": ["a"], "etiket": [0]})
    with pytest.raises(ValueError):
        itw_yarisi_sec(tablo, "egitim", bolum_klasoru=tmp_path)
    with pytest.raises(FileNotFoundError):
        itw_yarisi_sec(tablo, "test", bolum_klasoru=tmp_path)
