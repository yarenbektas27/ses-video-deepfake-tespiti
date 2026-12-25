"""Video karelerinin frekans spektrumunu ve onun halka ortalamasını (azimutal ortalama) hesaplar.

Üretici modellerin yukarı örnekleme adımları görüntüde periyodik izler bırakır; bunlar spektrumda
yüksek frekanslarda tepe ya da çukur olarak görünür (Durall vd., 2020). Kare, gri tona çevrilip
Hann penceresiyle çarpılır (kenarlardaki süreksizlik spektruma yatay ve dikey bir çizgi olarak
geçmesin diye), iki boyutlu güç spektrumunun logaritması alınır. Halka ortalaması, merkeze aynı
uzaklıktaki frekansların ortalamasıdır: yönden bağımsız, tek boyutlu bir öznitelik.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

# Logaritmadan önce eklenen küçük sayı; log(0) hesaplanmasın diye.
KUCUK_SAYI = 1e-10
# RGB'den gri tona çevirme katsayıları (ITU-R BT.601).
GRI_KATSAYILARI = np.array([0.299, 0.587, 0.114])


# Kare boyutundaki iki boyutlu Hann penceresini döndürür.
@lru_cache(maxsize=8)
def hann_penceresi(yukseklik, genislik):
    return np.outer(np.hanning(yukseklik), np.hanning(genislik))


# Her pikselin, ortaya kaydırılmış spektrumun merkezine olan uzaklığını tam sayı olarak döndürür.
@lru_cache(maxsize=8)
def merkez_uzakliklari(yukseklik, genislik):
    satirlar, sutunlar = np.indices((yukseklik, genislik))
    uzaklik = np.hypot(satirlar - yukseklik // 2, sutunlar - genislik // 2)
    return np.round(uzaklik).astype(int)


# Kareleri (..., yükseklik, genişlik, 3) RGB ya da (..., yükseklik, genişlik) gri alır; her kare
# için ortaya kaydırılmış log güç spektrumunu (..., yükseklik, genişlik) döndürür.
def log_guc_spektrumu(kareler):
    kareler = np.asarray(kareler, dtype=np.float64)
    if kareler.shape[-1] == 3:
        kareler = kareler @ GRI_KATSAYILARI
    kareler = kareler * hann_penceresi(*kareler.shape[-2:])
    spektrum = np.fft.fftshift(np.fft.fft2(kareler), axes=(-2, -1))
    return np.log(np.abs(spektrum) ** 2 + KUCUK_SAYI)


# Spektrumların (..., yükseklik, genişlik) halka ortalamasını döndürür: k. eleman, merkeze
# uzaklığı k olan frekansların ortalaması. Köşelerdeki eksik halkalar alınmaz; uzunluk kısa
# kenarın yarısı (Nyquist frekansına kadar).
def halka_ortalamasi(spektrumlar):
    spektrumlar = np.asarray(spektrumlar)
    yukseklik, genislik = spektrumlar.shape[-2:]
    uzaklik = merkez_uzakliklari(yukseklik, genislik).ravel()
    halka_sayisi = min(yukseklik, genislik) // 2
    duz = spektrumlar.reshape(-1, yukseklik * genislik)
    toplamlar = np.stack([np.bincount(uzaklik, weights=satir, minlength=halka_sayisi + 1)
                          for satir in duz])
    sayilar = np.bincount(uzaklik, minlength=halka_sayisi + 1)
    ortalamalar = toplamlar[:, :halka_sayisi] / sayilar[:halka_sayisi]
    return ortalamalar.reshape(spektrumlar.shape[:-2] + (halka_sayisi,))


# Bir videonun karelerinden (kare sayısı, yükseklik, genişlik, 3) tek bir öznitelik vektörü
# döndürür: karelerin log güç spektrumlarının halka ortalamalarının ortalaması.
def video_spektrum_ozniteligi(kareler):
    return halka_ortalamasi(log_guc_spektrumu(kareler)).mean(axis=0)


# Video öznitelik çıkarma script'lerinin (FFT, CLIP) yazdığı bir parçayı okur: öznitelik matrisi
# <veri seti>_<bölüm>_X.npy ve aynı sıradaki video bilgileri <veri seti>_<bölüm>_bilgi.csv.
def oznitelik_parcasi_oku(klasor, veri_seti, bolum):
    on_ek = veri_seti + "_" + bolum
    oznitelik_yolu = klasor / (on_ek + "_X.npy")
    if not oznitelik_yolu.exists():
        raise FileNotFoundError("Öznitelik dosyası bulunamadı: " + str(oznitelik_yolu)
                                + ". Önce öznitelik çıkarma script'i çalıştırılmalı.")
    oznitelikler = np.load(oznitelik_yolu)
    bilgi = pd.read_csv(klasor / (on_ek + "_bilgi.csv"))
    if len(bilgi) != len(oznitelikler):
        raise ValueError("Öznitelik ve bilgi dosyalarının satır sayıları farklı: " + on_ek)
    return oznitelikler, bilgi


# Birden fazla veri setinin aynı bölümünü okuyup art arda ekler; bilgi tablosuna veri seti
# sütunu eklenir. Satırlar verilen veri seti sırasıyla gelir.
def veri_setlerini_oku(klasor, veri_setleri, bolum):
    parcalar = [oznitelik_parcasi_oku(klasor, ad, bolum) for ad in veri_setleri]
    oznitelikler = np.concatenate([parca[0] for parca in parcalar])
    bilgi = pd.concat([parca[1].assign(veri_seti=ad) for ad, parca in zip(veri_setleri, parcalar)],
                      ignore_index=True)
    return oznitelikler, bilgi


# Eğitim bölümlerinin adlarını döndürür: train ve bozulmalıysa train'in bozulmalı kopyaları
# (train_bozulmali1, train_bozulmali2, ...).
def egitim_bolumleri(bozulmali, kopya_sayisi):
    ekler = ["train_bozulmali" + str(kopya) for kopya in range(1, kopya_sayisi + 1)]
    return ["train"] + (ekler if bozulmali else [])
