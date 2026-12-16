"""Deney günlüğüne satır eklemenin başlığı bir kez yazdığını ve notu doğru yere koyduğunu doğrular.

Kullanım (proje kökünden):
    pytest
"""

from deepfake_tespit.degerlendirme.kayit import GUNLUK_BASLIGI, gunluge_yaz

METRIKLER = {"eer": 0.1234, "auc": 0.95}


def test_baslik_bir_kez_yazilir_ve_satirlar_eklenir(tmp_path):
    gunluk_yolu = tmp_path / "deney_gunlugu.md"
    gunluge_yaz("2026-12-16 14:00", "lfcc", "svm", METRIKLER, 12.34, gunluk_yolu=gunluk_yolu)
    gunluge_yaz("2026-12-16 14:05", "lfcc", "xgboost", METRIKLER, 5.0, gunluk_yolu=gunluk_yolu)
    metin = gunluk_yolu.read_text(encoding="utf-8")
    assert metin.startswith(GUNLUK_BASLIGI)
    assert metin.count("# Deney günlüğü") == 1
    assert "| lfcc | svm | 12.34% | 0.95 | 12.3 |" in metin
    assert "| lfcc | xgboost |" in metin


def test_not_model_adinin_yanina_yazilir(tmp_path):
    gunluk_yolu = tmp_path / "deney_gunlugu.md"
    gunluge_yaz("2026-12-16 14:00", "xlsr_orta", "lojistik_regresyon", METRIKLER, 1.0,
                not_metni="In-the-Wild geliştirme EER %25", gunluk_yolu=gunluk_yolu)
    metin = gunluk_yolu.read_text(encoding="utf-8")
    assert "| lojistik_regresyon (In-the-Wild geliştirme EER %25) |" in metin
