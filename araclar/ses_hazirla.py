"""Ses veri setlerinin metadata tablolarını oluşturur, özetler ve veri/ara/ses/ altına kaydeder.

Kullanım:
    python araclar/ses_hazirla.py
"""

import pandas as pd

from deepfake_tespit.ayar import ARA_VERI_KLASORU, VERI_KOKU
from deepfake_tespit.veri_isleme.ses.tablo import asvspoof_tablosu, in_the_wild_tablosu

CIKTI_KLASORU = ARA_VERI_KLASORU / "ses"


# Tablodaki yollardan diskte bulunmayanların listesini döndürür.
def eksik_dosyalari_bul(tablo):
    return [yol for yol in tablo["yol"] if not (VERI_KOKU / yol).exists()]


# Tablonun kayıt ve konuşmacı sayısını, bölüm ve saldırı dağılımını ve eksik dosyaları yazdırır.
def ozet_yaz(tablo, baslik):
    print("=" * 50)
    print(baslik)
    print("=" * 50)
    print("Toplam kayıt:", len(tablo))
    print("Konuşmacı sayısı:", tablo["konusmaci"].nunique())

    print()
    print("Bölüm x etiket (0 = gerçek, 1 = sahte):")
    print(pd.crosstab(tablo["bolum"], tablo["etiket"]))

    print()
    print("Saldırı x bölüm:")
    print(pd.crosstab(tablo["saldiri"], tablo["bolum"]))

    eksikler = eksik_dosyalari_bul(tablo)
    print()
    print("Eksik dosya sayısı:", len(eksikler))
    if eksikler:
        print("İlk birkaç eksik dosya:", eksikler[:5])
    print()


# İki veri setinin tablolarını oluşturur, özetler ve ayrı CSV dosyaları olarak kaydeder.
# Ayrı tutuyoruz ki eğitim verisi (ASVspoof) ile genelleme testi verisi (In-the-Wild) karışmasın.
def main():
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)

    asvspoof = asvspoof_tablosu()
    ozet_yaz(asvspoof, "ASVspoof 2019 LA")
    asvspoof.to_csv(CIKTI_KLASORU / "asvspoof2019_tablo.csv", index=False)

    itw = in_the_wild_tablosu()
    ozet_yaz(itw, "In-the-Wild")
    itw.to_csv(CIKTI_KLASORU / "in_the_wild_tablo.csv", index=False)

    print("Tablolar kaydedildi:", CIKTI_KLASORU)


if __name__ == "__main__":
    main()
