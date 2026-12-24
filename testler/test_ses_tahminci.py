"""Ses tahmincisini küçük, rastgele ağırlıklı bir XLS-R ve oyuncak bir sınıflandırıcıyla doğrular:
pencerelerin ve kararın ölçümdeki adımlarla aynı hesaplanması ve videonun sesinin çıkarılması.
Gerçek XLS-R testlerde indirilmez (conftest.py).

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pytest
import soundfile
import torch
from sklearn.linear_model import LogisticRegression
from video_yardimci import sesli_video, zamanli_video

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.oznitelikler.ssl_oznitelik import temsil_cikar, xlsr_yukle
from deepfake_tespit.tahmin.ses_tahminci import (
    KARAR_GERCEK,
    KARAR_SAHTE,
    SesTahminci,
    videonun_sesini_cikar,
)
from deepfake_tespit.veri_isleme.ses.on_isleme import on_isle_pencereli

ORNEKLEME_HIZI = 16000
AYARLAR = {"ornekleme_hizi": ORNEKLEME_HIZI, "kesit_suresi": 1.0, "uzatma_yontemi": "tekrar",
           "tepe_normalize": True, "sessizlik_kirp": False, "sessizlik_esigi_db": 40}
KATMANLAR = [9, 16]
GIZLI_BOYUT = 16


# Küçük XLS-R ve oyuncak sınıflandırıcıyla tahminci kurar (pencere adımı 0,5 sn).
def tahminci(minik_xlsr_klasoru):
    uretec = np.random.default_rng(0)
    oznitelikler = uretec.normal(size=(60, GIZLI_BOYUT))
    etiketler = np.where(oznitelikler[:, 0] > 0, ETIKET_SAHTE, ETIKET_GERCEK)
    model = LogisticRegression().fit(oznitelikler, etiketler)
    return SesTahminci(AYARLAR, 0.5, xlsr_yukle(minik_xlsr_klasoru, torch.device("cpu")),
                       KATMANLAR, model, batch=4)


# Gürültülü bir sinüs sesini WAV olarak yazar.
def ornek_ses(yol, sure_sn):
    uretec = np.random.default_rng(1)
    zaman = np.arange(int(sure_sn * ORNEKLEME_HIZI)) / ORNEKLEME_HIZI
    dalga = 0.4 * np.sin(2 * np.pi * 220 * zaman) + 0.05 * uretec.normal(size=len(zaman))
    soundfile.write(str(yol), dalga.astype(np.float32), ORNEKLEME_HIZI)
    return yol


def test_karar_olcumdeki_adimlarla_ayni(tmp_path, minik_xlsr_klasoru):
    model = tahminci(minik_xlsr_klasoru)
    yol = ornek_ses(tmp_path / "s.wav", 3.5)
    sonuc = model.tahmin_et(yol)
    assert sonuc["sure_sn"] == pytest.approx(3.5)
    assert sonuc["pencere_baslangiclari"] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    pencereler = on_isle_pencereli(yol, AYARLAR, 0.5)
    temsiller = temsil_cikar(model.xlsr, model.ozellik_cikarici, pencereler, ORNEKLEME_HIZI,
                             {"orta": KATMANLAR}, 4)
    ortalama = temsiller.astype(np.float32).mean(axis=0).astype(np.float16).astype(np.float32)
    beklenen = model.model.predict_proba(ortalama[None, 0])[0, 1]
    assert sonuc["olasilik"] == pytest.approx(beklenen, abs=1e-6)
    assert len(sonuc["pencere_olasiliklari"]) == 6
    assert sonuc["karar"] == (KARAR_SAHTE if sonuc["olasilik"] > 0.5 else KARAR_GERCEK)


def test_kisa_kayit_tek_pencere(tmp_path, minik_xlsr_klasoru):
    sonuc = tahminci(minik_xlsr_klasoru).tahmin_et(ornek_ses(tmp_path / "k.wav", 0.6))
    assert sonuc["pencere_baslangiclari"] == [0.0]
    assert 0.0 <= sonuc["olasilik"] <= 1.0


def test_videonun_sesi_cikarilir_sessiz_videoda_none(tmp_path, minik_xlsr_klasoru):
    hedef = tmp_path / "ses.wav"
    assert videonun_sesini_cikar(sesli_video(tmp_path / "v.mkv", 1.0), hedef, ORNEKLEME_HIZI)
    dalga, hiz = soundfile.read(str(hedef))
    assert hiz == ORNEKLEME_HIZI
    assert len(dalga) == pytest.approx(ORNEKLEME_HIZI, rel=0.02)
    sessiz = zamanli_video(tmp_path / "s.mp4", list(range(0, 1000, 40)))
    assert not videonun_sesini_cikar(sessiz, tmp_path / "yok.wav", ORNEKLEME_HIZI)
    model = tahminci(minik_xlsr_klasoru)
    assert model.videoyu_degerlendir(sessiz) is None
    assert model.videoyu_degerlendir(tmp_path / "v.mkv")["pencere_baslangiclari"] == [0.0]


def test_dosya_bicimine_gore_okunur(tmp_path, minik_xlsr_klasoru):
    model = tahminci(minik_xlsr_klasoru)
    wav = ornek_ses(tmp_path / "s.wav", 2.0)
    assert model.dosyayi_degerlendir(wav)["olasilik"] == model.tahmin_et(wav)["olasilik"]
    mkv = sesli_video(tmp_path / "v.mkv", 1.5)
    assert (model.dosyayi_degerlendir(mkv)["olasilik"]
            == model.videoyu_degerlendir(mkv)["olasilik"])
    sessiz = zamanli_video(tmp_path / "s.mp4", list(range(0, 1000, 40)))
    assert model.dosyayi_degerlendir(sessiz) is None
