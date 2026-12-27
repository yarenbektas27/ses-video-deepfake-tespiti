"""Bir videonun kare şeridinden biçimle ilgili ölçümler çıkarır: üstteki ve alttaki siyah
bantların yüksekliği (satır) ve art arda tekrar eden kare sayısı (PLAN.md 4.6, 5.8e).

Ölçümler 04_video_kesif.ipynb'de tanımlandı; biçim modeli de (araclar/bicim_modeli.py)
kullandığı için buraya taşındı. Şerit, modelin gördüğü kırpılmış karelerden oluşuyor; köşe maskesi
uygulanmamış hâli kullanılır.
"""

import numpy as np

# Bir satırın ortalama parlaklığı ve satır içindeki sapması bunun altındaysa satır koyu sayılır
# (gri seviye, 0–255)
KOYU_ESIK = 16
# İki ardışık karenin piksel başına ortalama farkı bunun altındaysa kare tekrar etmiş sayılır
# (gri seviye; şeritler JPEG olduğu için aynı iki kare tam sıfır vermeyebilir)
TEKRAR_ESIGI = 0.5


# Dizinin başındaki art arda True değerlerin sayısını döndürür.
def bastaki_dogru_sayisi(dizi):
    dizi = np.asarray(dizi, dtype=bool)
    return len(dizi) if dizi.all() else int(np.argmax(~dizi))


# Karelerin (kare, yükseklik, genişlik, kanal) ortalama gri görüntüsünde üstteki ve alttaki art
# arda koyu satır sayısını döndürür.
def siyah_bantlar(kareler):
    gri = np.asarray(kareler).mean(axis=(0, 3))
    koyu = (gri.mean(axis=1) < KOYU_ESIK) & (gri.std(axis=1) < KOYU_ESIK)
    return bastaki_dogru_sayisi(koyu), bastaki_dogru_sayisi(koyu[::-1])


# Art arda gelen kare çiftlerinden kaçının aynı kare olduğunu döndürür.
def tekrar_sayisi(kareler):
    kareler = np.asarray(kareler, dtype=np.float32)
    farklar = np.abs(np.diff(kareler, axis=0)).mean(axis=(1, 2, 3))
    return int((farklar < TEKRAR_ESIGI).sum())


# Bir şeridin biçim ölçümlerini sözlük olarak döndürür: üst bant, alt bant, tekrar.
def serit_olcumleri(kareler):
    ust, alt = siyah_bantlar(kareler)
    return {"ust_bant": ust, "alt_bant": alt, "tekrar": tekrar_sayisi(kareler)}
