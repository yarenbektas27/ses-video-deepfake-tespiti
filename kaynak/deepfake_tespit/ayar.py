"""Proje genelinde kullanılan yolları ve sabitleri tek bir yerde toplar."""

from pathlib import Path

# Bu dosya kaynak/deepfake_tespit/ içinde duruyor; iki seviye yukarısı proje kökü.
PROJE_KOKU = Path(__file__).resolve().parents[2]

VERI_KOKU = PROJE_KOKU / "veri" / "ham"
ARA_VERI_KLASORU = PROJE_KOKU / "veri" / "ara"
ISLENMIS_VERI_KLASORU = PROJE_KOKU / "veri" / "islenmis"
MODEL_KLASORU = PROJE_KOKU / "modeller"
RAPOR_KLASORU = PROJE_KOKU / "raporlar"

# Etiket sözleşmesi: Kodda 0 ve 1 elle yazılmaz, bu sabitler kullanılır.
ETIKET_GERCEK = 0
ETIKET_SAHTE = 1

TOHUM = 42
