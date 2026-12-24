"""Ses ön işleme fonksiyonlarının beklenen şekilde çalıştığını doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
import soundfile as sf

from deepfake_tespit.veri_isleme.ses.on_isleme import (
    on_isle,
    pencere_baslangiclari,
    pencere_ortalamasi,
    pencerelere_bol,
    sessizlik_kirp,
    ses_yukle,
    tepe_normalize,
    uzunluk_sabitle,
)

ORNEKLEME_HIZI = 16000

# ayarlar/ses_veri.yaml'daki on_isleme bölümüyle aynı yapıda, testlere özel ayarlar.
TEST_AYARLARI = {
    "ornekleme_hizi": ORNEKLEME_HIZI,
    "kesit_suresi": 4.0,
    "uzatma_yontemi": "tekrar",
    "tepe_normalize": True,
    "sessizlik_kirp": True,
    "sessizlik_esigi_db": 40,
}


# Başında ve sonunda yarım saniye sessizlik, ortasında bir saniye gürültü olan bir sinyal üretir.
def sessizlikli_sinyal_uret():
    uretec = np.random.default_rng(0)
    sessizlik = np.zeros(ORNEKLEME_HIZI // 2, dtype=np.float32)
    konusma = uretec.normal(0, 0.3, ORNEKLEME_HIZI).astype(np.float32)
    return np.concatenate([sessizlik, konusma, sessizlik])


# Normalizasyondan sonra en yüksek genliğin 1 olduğunu kontrol eder.
def test_tepe_normalize_en_yuksek_genligi_bir_yapar():
    sonuc = tepe_normalize(np.array([0.1, -0.5, 0.25], dtype=np.float32))
    assert np.max(np.abs(sonuc)) == pytest.approx(1.0)


# Tamamen sessiz bir kayıtta sıfıra bölme olmadığını kontrol eder.
def test_tepe_normalize_sessiz_kayitta_nan_uretmez():
    sonuc = tepe_normalize(np.zeros(100, dtype=np.float32))
    assert not np.isnan(sonuc).any()


# Baştaki ve sondaki sessizliğin kırpıldığını, konuşmanın kaldığını kontrol eder.
def test_sessizlik_kirp_bastaki_ve_sondaki_sessizligi_atar():
    sonuc = sessizlik_kirp(sessizlikli_sinyal_uret())
    # trim() çerçeve çerçeve çalıştığı için kenarlarda birkaç milisaniyelik pay bırakıyoruz.
    assert abs(len(sonuc) - ORNEKLEME_HIZI) < 0.1 * ORNEKLEME_HIZI


# Tamamen sessiz bir kayıtta hata çıkmadığını ve kaydın olduğu gibi kaldığını kontrol eder.
def test_sessizlik_kirp_tamamen_sessiz_kaydi_degistirmez():
    sonuc = sessizlik_kirp(np.zeros(1000, dtype=np.float32))
    assert len(sonuc) == 1000


# Kısa kaydın kendini tekrar ederek uzatıldığını kontrol eder.
def test_kisa_kayit_tekrar_edilerek_uzatilir():
    sonuc = uzunluk_sabitle(np.array([1, 2, 3], dtype=np.float32), 7, "tekrar")
    assert np.array_equal(sonuc, np.array([1, 2, 3, 1, 2, 3, 1], dtype=np.float32))


# Kısa kaydın sonuna sıfır eklenerek uzatıldığını kontrol eder.
def test_kisa_kayit_sifirla_doldurulur():
    sonuc = uzunluk_sabitle(np.array([1, 2, 3], dtype=np.float32), 5, "sifir")
    assert np.array_equal(sonuc, np.array([1, 2, 3, 0, 0], dtype=np.float32))


# Testte uzun kaydın baştan kesildiğini kontrol eder.
def test_uzun_kayit_testte_bastan_kesilir():
    y = np.arange(10000, dtype=np.float32)
    sonuc = uzunluk_sabitle(y, 4000, rastgele_kes=False)
    assert np.array_equal(sonuc, y[:4000])


# Eğitimde rastgele kesilen parçanın kayıttan kesintisiz bir dilim olduğunu kontrol eder.
def test_uzun_kayit_egitimde_kesintisiz_bir_dilim_olarak_kesilir():
    y = np.arange(10000, dtype=np.float32)
    sonuc = uzunluk_sabitle(y, 4000, rastgele_kes=True, uretec=np.random.default_rng(0))
    assert len(sonuc) == 4000
    assert np.all(np.diff(sonuc) == 1)


# Boş bir kaydın sıfırlardan oluşan bir diziye dönüştüğünü kontrol eder.
def test_bos_kayit_sifir_dizisine_donusur():
    sonuc = uzunluk_sabitle(np.array([], dtype=np.float32), 100)
    assert len(sonuc) == 100
    assert not sonuc.any()


# Geçersiz bir uzatma yönteminde hata verildiğini kontrol eder.
def test_gecersiz_uzatma_yontemi_hata_verir():
    with pytest.raises(ValueError):
        uzunluk_sabitle(np.ones(3, dtype=np.float32), 5, "ayna")


# Farklı örnekleme hızındaki çift kanallı bir dosyanın 16 kHz mono olarak yüklendiğini kontrol eder.
def test_ses_yukle_ornekleme_hizini_ve_kanal_sayisini_duzeltir(tmp_path):
    ses_yolu = tmp_path / "stereo_8k.wav"
    stereo = np.random.default_rng(0).normal(0, 0.1, (8000, 2)).astype(np.float32)
    sf.write(ses_yolu, stereo, 8000)

    y = ses_yukle(ses_yolu)
    assert y.ndim == 1
    assert len(y) == ORNEKLEME_HIZI
    assert y.dtype == np.float32


# Bütün adımlar uygulandıktan sonra çıktının tam 4 saniye olduğunu kontrol eder.
@pytest.mark.parametrize("egitim_mi", [False, True])
def test_on_isle_ciktisi_her_zaman_kesit_uzunlugunda(tmp_path, egitim_mi):
    ses_yolu = tmp_path / "ornek.wav"
    sf.write(ses_yolu, sessizlikli_sinyal_uret(), ORNEKLEME_HIZI)

    y = on_isle(ses_yolu, TEST_AYARLARI, egitim_mi=egitim_mi, uretec=np.random.default_rng(0))
    assert len(y) == int(TEST_AYARLARI["kesit_suresi"] * ORNEKLEME_HIZI)
    assert y.dtype == np.float32


def test_kisa_kayit_tek_pencere_olur():
    pencereler = pencerelere_bol(np.ones(100, dtype=np.float32), 400, 200)
    assert pencereler.shape == (1, 400)


def test_pencereler_kaydin_tamamini_kapsar():
    # 1000 örnek, 400'lük pencere, 200 adım: 0, 200, 400 ve sona hizalı 600 -> 4 pencere.
    y = np.arange(1000, dtype=np.float32)
    pencereler = pencerelere_bol(y, 400, 200)
    assert pencereler.shape == (4, 400)
    assert pencereler[0, 0] == 0
    assert pencereler[-1, -1] == 999


def test_pencere_tam_oturuyorsa_fazladan_pencere_eklenmez():
    # 1000 örnek, 400'lük pencere, 300 adım: 0, 300, 600 (600 + 400 = 1000) -> 3 pencere.
    assert pencerelere_bol(np.zeros(1000, dtype=np.float32), 400, 300).shape == (3, 400)


def test_pencere_ortalamasi_skorlari_ve_temsilleri_kayitlara_gore_ortalar():
    # Pencerelerin değerleri 0..5; kayıtların pencere sayıları 1, 3 ve 2.
    skorlar = np.arange(6, dtype=np.float32)
    assert np.allclose(pencere_ortalamasi(skorlar, [1, 3, 2]), [0.0, 2.0, 4.5])
    temsiller = np.arange(6, dtype=np.float16).reshape(6, 1, 1)
    sonuc = pencere_ortalamasi(temsiller, [1, 3, 2])
    assert sonuc.shape == (3, 1, 1)
    assert sonuc.dtype == np.float32
    assert np.allclose(sonuc[:, 0, 0], [0.0, 2.0, 4.5])


def test_pencere_ortalamasi_float64_skorlari_eski_hesapla_ayni_verir():
    # degerlendir.py'nin 3B.2'deki hesabı: float64 toplam, tam sayı bölen. Sonuç birebir aynı.
    uretec = np.random.default_rng(0)
    pencere_sayilari = uretec.integers(1, 6, 300)
    skorlar = uretec.random(pencere_sayilari.sum())
    baslangiclar = np.concatenate([[0], np.cumsum(pencere_sayilari)[:-1]])
    eski = np.add.reduceat(skorlar, baslangiclar) / np.array(pencere_sayilari)
    yeni = pencere_ortalamasi(skorlar, pencere_sayilari)
    assert yeni.dtype == np.float64
    assert np.array_equal(yeni, eski)


def test_pencere_baslangiclari_pencerelerle_ayni():
    assert pencere_baslangiclari(10, 4, 3) == [0, 3, 6]
    assert pencere_baslangiclari(10, 4, 4) == [0, 4, 6]
    assert pencere_baslangiclari(3, 4, 1) == [0]
    sinyal = np.arange(10, dtype=np.float32)
    pencereler = pencerelere_bol(sinyal, 4, 3)
    assert [int(pencere[0]) for pencere in pencereler] == pencere_baslangiclari(10, 4, 3)
