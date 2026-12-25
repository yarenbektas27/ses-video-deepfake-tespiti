"""Kare skorlarını video skoruna, iki dalın skorlarını son skora çevirir (PLAN.md 5.5).

Model her kareye ayrı bir P(sahte) verir; videonun skoru bu 16 skordan çıkarılır. Hangi yöntemin
daha iyi olduğu val kümesinde karşılaştırılır: ortalama bütün karelere eşit güvenir; en yüksek
skor yalnızca bir karede görünen bir kusuru yakalar ama tek bir yanlış kareye de kanar; en
yüksek k skorun ortalaması ikisinin arası.

Yüz dalı ve kare dalı ayrı skorlar verir. Yüzü olmayan videoda yalnızca kare dalının skoru var;
öteki videolarda iki skor sabit bir kuralla (büyüğü ya da ortalaması) birleştirilir.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

BIRLESTIRME_YONTEMLERI = ("ortalama", "medyan", "en_yuksek", "en_yuksek_k")
DAL_YONTEMLERI = ("yalniz_kare", "en_yuksek", "ortalama")
# Val'de öğrenilen dal birleştirmesinin adı (sabit kurallardan ayrı; video_birlestir.py eğitir).
OGRENILEN = "ogrenilen"


# Bir yüz ve kare başlığı çiftinin val video skorlarını tutan tablonun dosya adı
# (video_birlestir.py yazar, video_esik_sec.py okur). val dışındaki bölümlerde (ör. val'in
# bozulmalı kopyası) bölümün adı da eklenir.
def skor_tablosu_adi(yuz_basligi, kare_basligi, bolum="val"):
    ek = "" if bolum == "val" else "_" + bolum
    return "video_dal_skorlari_" + yuz_basligi + "_" + kare_basligi + ek + ".csv"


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


# Yüz ve kare dallarının video skorlarını tek skora çevirir. Yüzü olmayan videolarda yüz skoru
# NaN'dır ve yalnızca kare skoru kullanılır. "en_yuksek": iki daldan biri sahte derse sahte;
# "ortalama": iki dalın ortalaması; "yalniz_kare": yüz dalı kullanılmaz (karşılaştırma için).
def dallari_birlestir(yuz_skorlari, kare_skorlari, yontem):
    yuz_skorlari = np.asarray(yuz_skorlari, dtype=np.float64)
    kare_skorlari = np.asarray(kare_skorlari, dtype=np.float64)
    if yuz_skorlari.shape != kare_skorlari.shape:
        raise ValueError("Yüz ve kare skorlarının boyutları farklı.")
    if np.isnan(kare_skorlari).any():
        raise ValueError("Her videonun kare skoru olmalı.")
    yuzu_olan = ~np.isnan(yuz_skorlari)
    sonuc = kare_skorlari.copy()
    if yontem == "yalniz_kare":
        return sonuc
    if yontem == "en_yuksek":
        sonuc[yuzu_olan] = np.maximum(yuz_skorlari[yuzu_olan], kare_skorlari[yuzu_olan])
        return sonuc
    if yontem == "ortalama":
        sonuc[yuzu_olan] = (yuz_skorlari[yuzu_olan] + kare_skorlari[yuzu_olan]) / 2
        return sonuc
    raise ValueError("Bilinmeyen dal birleştirme yöntemi: " + str(yontem) + ". Seçenekler: "
                     + str(DAL_YONTEMLERI))


# Öğrenilen dal birleştirmesinin girdilerini döndürür: kare skoru, yüz skoru (yüz yoksa kare
# skoru) ve yüzün olup olmadığı (1 ya da 0). Skorlar logit.
def ogrenilen_oznitelikler(yuz_skorlari, kare_skorlari):
    yuz_skorlari = np.asarray(yuz_skorlari, dtype=np.float64)
    kare_skorlari = np.asarray(kare_skorlari, dtype=np.float64)
    if yuz_skorlari.shape != kare_skorlari.shape:
        raise ValueError("Yüz ve kare skorlarının boyutları farklı.")
    yuzu_olan = ~np.isnan(yuz_skorlari)
    return np.column_stack([kare_skorlari, np.where(yuzu_olan, yuz_skorlari, kare_skorlari),
                            yuzu_olan.astype(np.float64)])


# Öğrenilen birleştirmenin modelini kurar: girdileri ogrenilen_oznitelikler'in verdiği, sınıf
# ağırlıklı küçük bir lojistik regresyon.
def birlestirici_olustur():
    return LogisticRegression(class_weight="balanced", max_iter=1000)


# Öğrenilen birleştiriciyi verilen videoların dal skorları (logit) ve etiketleriyle eğitip
# döndürür.
def birlestirici_egit(yuz_skorlari, kare_skorlari, etiketler):
    model = birlestirici_olustur()
    return model.fit(ogrenilen_oznitelikler(yuz_skorlari, kare_skorlari), np.asarray(etiketler))
