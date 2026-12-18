"""Metrik fonksiyonlarının elle hesaplanabilen küçük örneklerde doğru sonuç verdiğini doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.degerlendirme.metrikler import (
    eer_hesapla,
    grup_metrikleri,
    metrikleri_hesapla,
)


def test_mukemmel_ayrimda_eer_sifir_auc_bir():
    etiketler = [ETIKET_GERCEK] * 3 + [ETIKET_SAHTE] * 3
    skorlar = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    eer, esik = eer_hesapla(etiketler, skorlar)
    assert eer == 0.0
    # Eşik iki sınıfın skorları arasında kalmalı.
    assert 0.3 < esik <= 0.7
    assert metrikleri_hesapla(etiketler, skorlar)["auc"] == 1.0


def test_ters_skorlarda_eer_bir_auc_sifir():
    etiketler = [ETIKET_GERCEK] * 3 + [ETIKET_SAHTE] * 3
    skorlar = [0.7, 0.8, 0.9, 0.1, 0.2, 0.3]
    eer, _ = eer_hesapla(etiketler, skorlar)
    assert eer == 1.0
    assert metrikleri_hesapla(etiketler, skorlar)["auc"] == 0.0


def test_elle_hesaplanan_ornek():
    # Eşik 0.6 iken: gerçeklerden biri (0.6) sahte sayılır -> yanlış alarm 1/2;
    # sahtelerden biri (0.4) kaçar -> kaçırma 1/2. İkisi eşit, EER 0.5.
    # AUC: 4 gerçek-sahte çiftinden 3'ünde sahtenin skoru daha yüksek -> 0.75.
    etiketler = [ETIKET_GERCEK] * 2 + [ETIKET_SAHTE] * 2
    skorlar = [0.1, 0.6, 0.4, 0.9]
    eer, _ = eer_hesapla(etiketler, skorlar)
    assert eer == pytest.approx(0.5)
    assert metrikleri_hesapla(etiketler, skorlar)["auc"] == pytest.approx(0.75)


def test_rastgele_skorlarda_eer_yarim_civarinda():
    uretec = np.random.default_rng(42)
    etiketler = uretec.integers(0, 2, size=20000)
    skorlar = uretec.random(20000)
    eer, _ = eer_hesapla(etiketler, skorlar)
    assert eer == pytest.approx(0.5, abs=0.02)


def test_dengesiz_veride_dogruluk_yaniltici_dengeli_dogruluk_degil():
    # 1 gerçek, 9 sahte; model her şeye "sahte" diyor. Doğruluk 0.9 görünse de
    # gerçek sınıfı hiç bilemediği için dengeli doğruluk 0.5 çıkmalı.
    etiketler = [ETIKET_GERCEK] + [ETIKET_SAHTE] * 9
    skorlar = [0.9] * 10
    metrikler = metrikleri_hesapla(etiketler, skorlar)
    assert metrikler["dogruluk"] == pytest.approx(0.9)
    assert metrikler["dengeli_dogruluk"] == pytest.approx(0.5)


def test_metrik_sozlugunde_beklenen_anahtarlar_var():
    etiketler = [ETIKET_GERCEK, ETIKET_SAHTE, ETIKET_GERCEK, ETIKET_SAHTE]
    metrikler = metrikleri_hesapla(etiketler, [0.2, 0.8, 0.3, 0.6])
    beklenen = {"auc", "eer", "eer_esigi", "esik", "dogruluk", "dengeli_dogruluk", "f1"}
    assert set(metrikler) == beklenen


def test_tek_sinifta_hata_verir():
    with pytest.raises(ValueError):
        eer_hesapla([ETIKET_SAHTE, ETIKET_SAHTE, ETIKET_SAHTE], [0.1, 0.5, 0.9])


def test_grup_metrikleri_tek_sinifli_grubu_oteki_sinifin_tamamiyla_karsilastirir():
    # İki gerçek, iki "kolay" sahte (A), iki "zor" sahte (B).
    etiketler = [ETIKET_GERCEK] * 2 + [ETIKET_SAHTE] * 4
    skorlar = [0.1, 0.3, 0.9, 0.8, 0.2, 0.05]
    gruplar = ["gercek", "gercek", "A", "A", "B", "B"]
    satirlar = {satir["grup"]: satir for satir in grup_metrikleri(etiketler, skorlar, gruplar)}
    assert (satirlar["A"]["gercek"], satirlar["A"]["sahte"]) == (2, 2)
    assert satirlar["A"]["eer"] == 0.0 and satirlar["A"]["auc"] == 1.0
    assert satirlar["B"]["auc"] == 0.25
    # Yalnızca gerçeklerden oluşan grup, bütün sahtelerle karşılaştırılır.
    assert (satirlar["gercek"]["gercek"], satirlar["gercek"]["sahte"]) == (2, 4)


def test_grup_metrikleri_iki_sinifli_grupta_yalnizca_grubu_kullanir():
    etiketler = [ETIKET_GERCEK, ETIKET_SAHTE, ETIKET_GERCEK, ETIKET_SAHTE]
    skorlar = [0.1, 0.9, 0.8, 0.2]
    satirlar = grup_metrikleri(etiketler, skorlar, ["x", "x", "y", "y"])
    assert [(satir["grup"], satir["auc"]) for satir in satirlar] == [("x", 1.0), ("y", 0.0)]
