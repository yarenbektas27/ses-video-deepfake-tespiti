"""Proje genelinde kullanılan yolları ve sabitleri tek bir yerde toplar, ayar dosyalarını okur."""

from pathlib import Path

import yaml

# Bu dosya kaynak/deepfake_tespit/ içinde duruyor; iki seviye yukarısı proje kökü.
PROJE_KOKU = Path(__file__).resolve().parents[2]

VERI_KOKU = PROJE_KOKU / "veri" / "ham"
ARA_VERI_KLASORU = PROJE_KOKU / "veri" / "ara"
ISLENMIS_VERI_KLASORU = PROJE_KOKU / "veri" / "islenmis"
BOLUM_KLASORU = PROJE_KOKU / "veri" / "bolumler"
MODEL_KLASORU = PROJE_KOKU / "modeller"
RAPOR_KLASORU = PROJE_KOKU / "raporlar"
AYAR_KLASORU = PROJE_KOKU / "ayarlar"

# Etiket sözleşmesi: Kodda 0 ve 1 elle yazılmaz, bu sabitler kullanılır.
ETIKET_GERCEK = 0
ETIKET_SAHTE = 1

TOHUM = 42


# ayarlar/ klasöründeki bir YAML dosyasını okuyup sözlük olarak döndürür.
# Dosya yoksa hangi yolda arandığını söyleyen bir hata verir.
def ayar_yukle(dosya_adi):
    ayar_yolu = AYAR_KLASORU / dosya_adi
    if not ayar_yolu.exists():
        raise FileNotFoundError("Ayar dosyası bulunamadı: " + str(ayar_yolu))

    # safe_load yalnızca sayı, metin, liste ve sözlük okur; dosyadaki kodu çalıştırmaz.
    with open(ayar_yolu, encoding="utf-8") as dosya:
        return yaml.safe_load(dosya)
