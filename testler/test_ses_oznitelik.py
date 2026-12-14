"""Ses öznitelik fonksiyonlarının beklenen boyutlarda ve doğru biçimde çalıştığını doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest

from deepfake_tespit.oznitelikler.ses_oznitelik import (
    delta_ekle,
    dogrusal_filtre_bankasi,
    istatistik_havuzla,
    oznitelik_cikar,
    oznitelik_vektoru,
)

ORNEKLEME_HIZI = 16000
ORNEK_SAYISI = 64000

# ayarlar/ses_klasik.yaml'daki oznitelik bölümüyle aynı yapıda, testlere özel ayarlar.
TEST_AYARLARI = {
    "tur": "lfcc",
    "katsayi_sayisi": 20,
    "filtre_sayisi": 40,
    "fft_boyutu": 512,
    "pencere_uzunlugu": 400,
    "adim_uzunlugu": 160,
    "delta": True,
}


# 4 saniyelik rastgele bir test sinyali üretir.
def ornek_sinyal_uret():
    return np.random.default_rng(0).normal(0, 0.1, ORNEK_SAYISI).astype(np.float32)


# Filtre bankasının boyutunu, değer aralığını ve filtrelerin frekans ekseninde sırayla dizildiğini
# kontrol eder.
def test_dogrusal_filtre_bankasi_dogru_sekilde_kurulur():
    banka = dogrusal_filtre_bankasi(ORNEKLEME_HIZI, 512, 40)
    assert banka.shape == (40, 257)
    assert (banka >= 0).all() and (banka <= 1).all()

    # Filtre merkezleri FFT kutularına tam denk gelmediği için tepeler 1'e yakın ama tam 1 değil.
    assert (banka.max(axis=1) > 0.9).all()
    assert (np.diff(np.argmax(banka, axis=1)) > 0).all()


# MFCC ve LFCC'nin delta eklenince beklenen satır sayısını verdiğini kontrol eder.
@pytest.mark.parametrize("tur", ["mfcc", "lfcc"])
def test_katsayilar_beklenen_boyutta(tur):
    ayarlar = dict(TEST_AYARLARI, tur=tur)
    oznitelik = oznitelik_cikar(ornek_sinyal_uret(), ORNEKLEME_HIZI, ayarlar)
    # 20 katsayı x 3 (kendisi, delta, delta-delta); 4 sn / 10 ms adım + 1 = 401 çerçeve.
    assert oznitelik.shape == (60, 401)
    assert np.isfinite(oznitelik).all()


# Log-spektrogramın delta eklenmeden frekans x zaman boyutunda döndüğünü kontrol eder.
def test_log_spektrogram_boyutu():
    ayarlar = dict(TEST_AYARLARI, tur="log_spektrogram")
    oznitelik = oznitelik_cikar(ornek_sinyal_uret(), ORNEKLEME_HIZI, ayarlar)
    assert oznitelik.shape == (257, 401)


# Delta eklemenin satır sayısını üç katına çıkardığını kontrol eder.
def test_delta_ekle_satir_sayisini_uc_katina_cikarir():
    sonuc = delta_ekle(np.random.default_rng(0).normal(size=(20, 50)))
    assert sonuc.shape == (60, 50)


# İstatistik havuzlamanın her satır için ortalama ve standart sapma döndürdüğünü kontrol eder.
def test_istatistik_havuzla_ortalama_ve_standart_sapma_dondurur():
    oznitelik = np.array([[1.0, 3.0], [2.0, 2.0]])
    assert np.allclose(istatistik_havuzla(oznitelik), [2.0, 2.0, 1.0, 0.0])


# Klasik modeller için çıkan vektörün uzunluğunu kontrol eder: 60 satır x 2 istatistik.
def test_oznitelik_vektoru_uzunlugu():
    vektor = oznitelik_vektoru(ornek_sinyal_uret(), ORNEKLEME_HIZI, TEST_AYARLARI)
    assert vektor.shape == (120,)
    assert vektor.dtype == np.float32


# Bilinmeyen bir öznitelik türünde hata verildiğini kontrol eder.
def test_bilinmeyen_oznitelik_turu_hata_verir():
    with pytest.raises(ValueError):
        oznitelik_cikar(ornek_sinyal_uret(), ORNEKLEME_HIZI, dict(TEST_AYARLARI, tur="cqcc"))
