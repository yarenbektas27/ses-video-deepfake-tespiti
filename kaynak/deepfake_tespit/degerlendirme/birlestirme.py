"""Kare skorlarını video skoruna çevirir (PLAN.md 5.5).

Model her kareye ayrı bir P(sahte) verir; videonun skoru bu 16 skordan çıkarılır. Hangi yöntemin
daha iyi olduğu val kümesinde karşılaştırılır: ortalama bütün karelere eşit güvenir; en yüksek
skor yalnızca bir karede görünen bir kusuru yakalar ama tek bir yanlış kareye de kanar; en
yüksek k skorun ortalaması ikisinin arası.
"""

import numpy as np

BIRLESTIRME_YONTEMLERI = ("ortalama", "medyan", "en_yuksek", "en_yuksek_k")


# Kare skorlarından (video sayısı, kare sayısı) video skorlarını (video sayısı,) hesaplar.
# en_yuksek_k yönteminde en yüksek en_yuksek_sayisi kare skorunun ortalaması alınır.
def video_skoru(kare_skorlari, yontem="ortalama", en_yuksek_sayisi=4):
    kare_skorlari = np.asarray(kare_skorlari, dtype=np.float64)
    if kare_skorlari.ndim != 2:
        raise ValueError("Kare skorları (video sayısı, kare sayısı) boyutunda olmalı: "
                         + str(kare_skorlari.shape))
    if yontem == "ortalama":
        return kare_skorlari.mean(axis=1)
    if yontem == "medyan":
        return np.median(kare_skorlari, axis=1)
    if yontem == "en_yuksek":
        return kare_skorlari.max(axis=1)
    if yontem == "en_yuksek_k":
        if not 1 <= en_yuksek_sayisi <= kare_skorlari.shape[1]:
            raise ValueError("en_yuksek_sayisi, 1 ile kare sayısı arasında olmalı: "
                             + str(en_yuksek_sayisi))
        return np.sort(kare_skorlari, axis=1)[:, -en_yuksek_sayisi:].mean(axis=1)
    raise ValueError("Bilinmeyen birleştirme yöntemi: " + str(yontem) + ". Seçenekler: "
                     + str(BIRLESTIRME_YONTEMLERI))
