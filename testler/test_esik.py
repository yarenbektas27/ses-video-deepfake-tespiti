"""Eşik seçme fonksiyonlarını elle hesaplanabilen örneklerle doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.degerlendirme.esik import (
    aday_esikler,
    dengeli_esik_sec,
    hata_oranlari,
    ortalama_dengeli_hata,
)


def test_hata_oranlari_esigin_ustunu_sahte_sayar():
    etiketler = np.array([0, 0, 0, 0, 1, 1])
    skorlar = np.array([0.1, 0.2, 0.5, 0.7, 0.5, 0.9])
    yanlis_alarm, kacirilan = hata_oranlari(etiketler, skorlar, 0.5)
    # Eşiğe eşit skor "gerçek" sayılır: 0,5'teki gerçek alarm değil, 0,5'teki sahte kaçırılmış.
    assert yanlis_alarm == pytest.approx(0.25)
    assert kacirilan == pytest.approx(0.5)


def test_gruplar_buyukluklerinden_bagimsiz_esit_agirlikli():
    # A grubu kalabalık ve 0,5 eşiğinde hatasız; B grubu küçük ve bütün gerçeklerine alarm var.
    etiketler = np.array([0] * 100 + [1] * 100 + [0, 1])
    skorlar = np.array([0.2] * 100 + [0.8] * 100 + [0.6, 0.9])
    gruplar = np.array(["A"] * 200 + ["B"] * 2)
    # A: 0; B: (1 + 0) / 2 = 0,5; ortalama 0,25. Tek havuzda dengeli hata ~0,005 olurdu.
    assert ortalama_dengeli_hata(etiketler, skorlar, gruplar, 0.5) == pytest.approx(0.25)


def test_tek_sinifli_grup_hata_verir():
    with pytest.raises(ValueError):
        ortalama_dengeli_hata(np.array([0, 0, 1]), np.array([0.1, 0.2, 0.9]),
                              np.array(["A", "A", "B"]), 0.5)


def test_aday_esikler_uclari_ve_ortalari_kapsar():
    adaylar = aday_esikler(np.array([0.2, 0.8, 0.2, 0.5]))
    assert len(adaylar) == 4
    assert adaylar[0] < 0.2 and adaylar[-1] > 0.8
    assert np.allclose(adaylar[1:3], [0.35, 0.65])


def test_dengeli_esik_iki_grubu_birden_ayirir():
    # İki grubun skor aralıkları farklı; tek eşik ikisini de hatasız ayırabilir: 0,5 ile 0,6 arası.
    etiketler = np.array([0, 0, 1, 1, 0, 1])
    skorlar = np.array([0.1, 0.2, 0.8, 0.9, 0.5, 0.6])
    gruplar = np.array(["A", "A", "A", "A", "B", "B"])
    esik = dengeli_esik_sec(etiketler, skorlar, gruplar)
    assert 0.5 < esik < 0.6
    assert ortalama_dengeli_hata(etiketler, skorlar, gruplar, esik) == 0


def test_esitlikte_en_iyi_adaylardan_birini_her_seferinde_ayni_secer():
    # 0,2 ve 0,7 eşiklerinin dengeli hatası aynı (0,25); ikisinin arasında hata daha yüksek.
    etiketler = np.array([0, 1, 0, 1])
    skorlar = np.array([0.1, 0.3, 0.5, 0.9])
    gruplar = np.array(["A"] * 4)
    esik = dengeli_esik_sec(etiketler, skorlar, gruplar)
    assert esik == pytest.approx(0.7)
    assert dengeli_esik_sec(etiketler, skorlar, gruplar) == esik
