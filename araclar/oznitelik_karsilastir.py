"""Yeniden çıkarılan CLIP özniteliklerini yedekteki eski özniteliklerle karşılaştırır
(PLAN.md 5.8e).

Yeni üreticiler eklenince GenVideo'nun train ve val parçaları (temiz ve bozulmalı) baştan
çıkarıldı; eski videoların öznitelikleri değişmemiş olmalı. Her (kaynak, bölüm) için iki parça
dosya kimliğiyle eşleştirilir: eski videolardan yeni dosyada olmayan, bilgisi (etiket, alt küme,
bozulma parametreleri) değişen video sayısı, özniteliklerin en büyük mutlak farkı ve en düşük
kosinüs benzerliği. Yeni dosyada fazladan olan videolar (yeni üreticiler) yalnızca sayılır.
Kabul: kaybolan ve bilgisi değişen video yok, en büyük fark 0,01'den küçük, en düşük kosinüs
benzerliği 0,9999'dan büyük. Öznitelikler float16; GPU'da aynı batch'le tam aynı çıkmaları
beklenir.

Kullanım (proje kökünden):
    python araclar/oznitelik_karsilastir.py
    python araclar/oznitelik_karsilastir.py --yedek veri/islenmis/video/clip_yedek_5_8e
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ISLENMIS_VERI_KLASORU, PROJE_KOKU
from deepfake_tespit.oznitelikler.video_oznitelik import oznitelik_parcasi_oku

CLIP_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "clip"
VARSAYILAN_YEDEK = ISLENMIS_VERI_KLASORU / "video" / "clip_yedek_5_8e"
VERI_SETI = "genvideo"
KAYNAKLAR = ["kare", "yuz"]
BOLUMLER = ["train", "val", "train_bozulmali1", "val_bozulmali1"]
# Eşleşen videolarda aynı olması gereken bilgi sütunları (bozulma parametreleri yalnızca
# bozulmalı parçalarda var)
BILGI_SUTUNLARI = ["etiket", "alt_kume", "olcek", "bulaniklik", "jpeg"]
EN_BUYUK_FARK = 0.01
EN_DUSUK_BENZERLIK = 0.9999


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Yeniden çıkarılan CLIP özniteliklerini "
                                                      "yedektekilerle karşılaştırır.")
    ayristirici.add_argument("--yedek", type=Path, default=VARSAYILAN_YEDEK,
                             help="Eski öznitelik dosyalarının taşındığı klasör (içinde kare/ "
                                  "ve yuz/).")
    return ayristirici.parse_args()


# İki bilgi sütununun eşleşen satırlarda aynı olup olmadığını döndürür; iki tarafta da boş olan
# değerler aynı sayılır.
def sutunlar_ayni(eski, yeni):
    ikisi_de_bos = eski.isna().to_numpy() & yeni.isna().to_numpy()
    esit = (eski.astype(str).to_numpy() == yeni.astype(str).to_numpy())
    return ikisi_de_bos | esit


# Bir (kaynak, bölüm) için eski ve yeni parçaları karşılaştırıp sonuç satırını döndürür.
def parcalari_karsilastir(yedek_klasoru, kaynak, bolum):
    eski_oznitelikler, eski_bilgi = oznitelik_parcasi_oku(yedek_klasoru / kaynak, VERI_SETI, bolum)
    yeni_oznitelikler, yeni_bilgi = oznitelik_parcasi_oku(CLIP_KLASORU / kaynak, VERI_SETI, bolum)
    yeni_sira = pd.Series(np.arange(len(yeni_bilgi)), index=yeni_bilgi["dosya_id"].astype(str))
    eski_kimlikler = eski_bilgi["dosya_id"].astype(str)
    bulunan = eski_kimlikler.isin(yeni_sira.index).to_numpy()
    eski_sira = np.flatnonzero(bulunan)
    yeni_karsilik = yeni_sira[eski_kimlikler[bulunan]].to_numpy()

    degisen = np.zeros(len(eski_sira), dtype=bool)
    for sutun in BILGI_SUTUNLARI:
        if sutun in eski_bilgi and sutun in yeni_bilgi:
            degisen |= ~sutunlar_ayni(eski_bilgi[sutun].iloc[eski_sira].reset_index(drop=True),
                                      yeni_bilgi[sutun].iloc[yeni_karsilik]
                                      .reset_index(drop=True))
    eski_vektorler = eski_oznitelikler[eski_sira].astype(np.float32)
    yeni_vektorler = yeni_oznitelikler[yeni_karsilik].astype(np.float32)
    farklar = np.abs(eski_vektorler - yeni_vektorler)
    benzerlikler = ((eski_vektorler * yeni_vektorler).sum(axis=-1)
                    / (np.linalg.norm(eski_vektorler, axis=-1)
                       * np.linalg.norm(yeni_vektorler, axis=-1)))
    return {
        "kaynak": kaynak, "bolum": bolum, "eski": len(eski_bilgi), "yeni": len(yeni_bilgi),
        "eslesen": int(bulunan.sum()), "kaybolan": int((~bulunan).sum()),
        "fazladan": len(yeni_bilgi) - int(bulunan.sum()),
        "bilgisi_degisen": int(degisen.sum()),
        "en_buyuk_fark": float(farklar.max()) if farklar.size else 0.0,
        "en_dusuk_benzerlik": float(benzerlikler.min()) if benzerlikler.size else 1.0,
        "birebir_ayni_video": int((farklar.reshape(len(eski_sira), -1).max(axis=1) == 0).sum()),
    }


# Bütün parçaları karşılaştırır, tabloyu ve kabul sonucunu yazdırır.
def main():
    secenekler = secenekleri_oku()
    yedek_klasoru = secenekler.yedek if secenekler.yedek.is_absolute() else (PROJE_KOKU
                                                                             / secenekler.yedek)
    sonuc = pd.DataFrame([parcalari_karsilastir(yedek_klasoru, kaynak, bolum)
                          for kaynak in KAYNAKLAR for bolum in BOLUMLER])
    print(sonuc.to_string(index=False))
    uyumlu = ((sonuc["kaybolan"] == 0).all() and (sonuc["bilgisi_degisen"] == 0).all()
              and (sonuc["en_buyuk_fark"] < EN_BUYUK_FARK).all()
              and (sonuc["en_dusuk_benzerlik"] > EN_DUSUK_BENZERLIK).all())
    print("\nSonuç:", "uyumlu" if uyumlu else "UYUMSUZ (ayrıntılar yukarıda)",
          "| kabul: kaybolan ve bilgisi değişen 0, en büyük fark <", EN_BUYUK_FARK,
          ", en düşük kosinüs benzerliği >", EN_DUSUK_BENZERLIK)


if __name__ == "__main__":
    main()
