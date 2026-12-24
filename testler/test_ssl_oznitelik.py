"""XLS-R temsil çıkarma fonksiyonlarının doğru boyutta ve doğru ortalamayla çalıştığını doğrular.

Gerçek XLS-R indirilmiyor; conftest.py'deki küçük model kullanılıyor.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
import torch
import yaml
from sklearn.linear_model import LogisticRegression

from deepfake_tespit.oznitelikler.ssl_oznitelik import (
    grup_adlari,
    katman_gruplarini_ortala,
    parca_skorlari,
    temsil_cikar,
    xlsr_yukle,
)

ORNEKLEME_HIZI = 16000
# Testler hızlı olsun diye 1 saniyelik pencereler.
PENCERE_UZUNLUGU = 16000
# XLS-R'ın transformer katmanı sayısı; çıkış sayısı bunun bir fazlası (evrişim çıkışı da var).
KATMAN_SAYISI = 24
GRUPLAR = {"alt": [1, 8], "orta": [9, 16], "ust": [17, 24], "hepsi": [0, 24]}


# conftest.py'deki küçük XLS-R'ı ve özellik çıkarıcısını işlemcide yükler.
@pytest.fixture(scope="module")
def minik_xlsr(minik_xlsr_klasoru):
    return xlsr_yukle(minik_xlsr_klasoru, torch.device("cpu"))


# Rastgele gürültüden (pencere sayısı, pencere uzunluğu) boyutunda pencereler üretir.
def ornek_pencereler(pencere_sayisi):
    uretec = np.random.default_rng(0)
    return 0.3 * uretec.standard_normal((pencere_sayisi, PENCERE_UZUNLUGU)).astype(np.float32)


def test_katman_gruplari_dogru_ortalanir():
    # k. katmanın bütün değerleri k: zaman ortalaması da k olur, grup ortalaması katman
    # numaralarının ortalamasıdır.
    katman_ciktilari = [torch.full((2, 5, 3), float(katman)) for katman in range(KATMAN_SAYISI + 1)]
    sonuc = katman_gruplarini_ortala(katman_ciktilari, GRUPLAR)
    assert sonuc.shape == (2, len(GRUPLAR), 3)
    assert torch.allclose(sonuc[0, :, 0], torch.tensor([4.5, 12.5, 20.5, 12.0]))


def test_temsil_boyutu_ve_tipi(minik_xlsr):
    ozellik_cikarici, model = minik_xlsr
    temsiller = temsil_cikar(model, ozellik_cikarici, ornek_pencereler(5), ORNEKLEME_HIZI,
                             GRUPLAR, batch=2)
    assert temsiller.shape == (5, len(GRUPLAR), model.config.hidden_size)
    assert temsiller.dtype == np.float16
    assert np.isfinite(temsiller).all()


def test_batch_buyuklugu_sonucu_degistirmez(minik_xlsr):
    ozellik_cikarici, model = minik_xlsr
    pencereler = ornek_pencereler(5)
    tek_tek = temsil_cikar(model, ozellik_cikarici, pencereler, ORNEKLEME_HIZI, GRUPLAR, batch=1)
    toplu = temsil_cikar(model, ozellik_cikarici, pencereler, ORNEKLEME_HIZI, GRUPLAR, batch=5)
    assert np.allclose(tek_tek, toplu, atol=1e-2)


def test_grup_adlari_dosyadaki_sirayla_okunur(tmp_path):
    # Alfabetik olmayan sıra korunmalı; temsil dizisindeki grup sırası buna bağlı.
    (tmp_path / "ayarlar.yaml").write_text(
        "temsil:\n  katman_gruplari:\n    orta: [9, 16]\n    alt: [1, 8]\n    ust: [17, 24]\n",
        encoding="utf-8")
    assert grup_adlari(tmp_path) == ["orta", "alt", "ust"]


def test_parca_skorlari_kimliklerle_eslesir_eksikte_durur(tmp_path):
    uretec = np.random.default_rng(0)
    temsiller = uretec.normal(size=(4, 2, 3)).astype(np.float16)
    np.save(tmp_path / "p_X.npy", temsiller)
    np.save(tmp_path / "p_dosya_id.npy", np.array(["a", "b", "c", "d"]))
    with open(tmp_path / "ayarlar.yaml", "w", encoding="utf-8") as dosya:
        yaml.safe_dump({"temsil": {"katman_gruplari": {"alt": [1, 8], "orta": [9, 16]}}}, dosya,
                       sort_keys=False)
    model = LogisticRegression().fit(uretec.normal(size=(20, 3)), [0, 1] * 10)
    skorlar = parca_skorlari(model, tmp_path, "p", "orta", ["c", "a"])
    beklenen = model.predict_proba(temsiller[[2, 0], 1].astype(np.float32))[:, 1]
    np.testing.assert_allclose(skorlar, beklenen)
    with pytest.raises(KeyError):
        parca_skorlari(model, tmp_path, "p", "orta", ["a", "z"])
