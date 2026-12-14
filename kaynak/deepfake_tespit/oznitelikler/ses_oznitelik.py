"""Ön işlenmiş ses sinyallerinden MFCC, LFCC ve log-spektrogram öznitelikleri çıkarır."""

from functools import lru_cache

import librosa
import numpy as np
from scipy.fft import dct

# Logaritmadan önce eklenen küçük sayı; log(0) hesaplanmasın diye.
KUCUK_SAYI = 1e-10
OZNITELIK_TURLERI = ("mfcc", "lfcc", "log_spektrogram")


# 0 Hz ile Nyquist frekansı arasına eşit aralıklarla yerleştirilmiş üçgen filtrelerden oluşan
# bir filtre bankası döndürür. MFCC'deki mel filtrelerinin doğrusal karşılığıdır.
@lru_cache(maxsize=8)
def dogrusal_filtre_bankasi(ornekleme_hizi, fft_boyutu, filtre_sayisi):
    frekanslar = np.linspace(0, ornekleme_hizi / 2, fft_boyutu // 2 + 1)
    kenarlar = np.linspace(0, ornekleme_hizi / 2, filtre_sayisi + 2)

    banka = np.zeros((filtre_sayisi, len(frekanslar)), dtype=np.float32)
    for i in range(filtre_sayisi):
        sol, orta, sag = kenarlar[i], kenarlar[i + 1], kenarlar[i + 2]
        yukselen = (frekanslar - sol) / (orta - sol)
        dusen = (sag - frekanslar) / (sag - orta)
        banka[i] = np.maximum(0, np.minimum(yukselen, dusen))
    return banka


# Sinyalin güç spektrogramını döndürür: satırlar frekans, sütunlar zaman çerçeveleri.
def guc_spektrogrami(y, fft_boyutu, pencere_uzunlugu, adim_uzunlugu):
    stft = librosa.stft(y, n_fft=fft_boyutu, win_length=pencere_uzunlugu, hop_length=adim_uzunlugu)
    return np.abs(stft) ** 2


# MFCC katsayılarını döndürür: (katsayı sayısı, çerçeve sayısı).
def mfcc_hesapla(y, ornekleme_hizi, katsayi_sayisi, filtre_sayisi, fft_boyutu,
                 pencere_uzunlugu, adim_uzunlugu):
    return librosa.feature.mfcc(y=y, sr=ornekleme_hizi, n_mfcc=katsayi_sayisi, n_mels=filtre_sayisi,
                                n_fft=fft_boyutu, win_length=pencere_uzunlugu,
                                hop_length=adim_uzunlugu)


# LFCC katsayılarını döndürür: (katsayı sayısı, çerçeve sayısı).
# Adımlar MFCC ile aynı, yalnızca mel filtreleri yerine doğrusal filtreler kullanılıyor;
# böylece sentez izlerinin yoğunlaştığı yüksek frekanslar sıkıştırılmıyor.
def lfcc_hesapla(y, ornekleme_hizi, katsayi_sayisi, filtre_sayisi, fft_boyutu,
                 pencere_uzunlugu, adim_uzunlugu):
    guc = guc_spektrogrami(y, fft_boyutu, pencere_uzunlugu, adim_uzunlugu)
    banka = dogrusal_filtre_bankasi(ornekleme_hizi, fft_boyutu, filtre_sayisi)
    log_enerji = np.log(banka @ guc + KUCUK_SAYI)
    return dct(log_enerji, type=2, axis=0, norm="ortho")[:katsayi_sayisi]


# Log-güç spektrogramını döndürür: (fft_boyutu // 2 + 1, çerçeve sayısı).
# Faz 3'teki CNN'in girdisi olacak.
def log_spektrogram_hesapla(y, fft_boyutu, pencere_uzunlugu, adim_uzunlugu):
    guc = guc_spektrogrami(y, fft_boyutu, pencere_uzunlugu, adim_uzunlugu)
    return np.log(guc + KUCUK_SAYI)


# Özniteliklere zamansal değişimi gösteren delta ve delta-delta katsayılarını ekler.
# Satır sayısı üç katına çıkar.
def delta_ekle(oznitelik):
    birinci = librosa.feature.delta(oznitelik)
    ikinci = librosa.feature.delta(oznitelik, order=2)
    return np.concatenate([oznitelik, birinci, ikinci], axis=0)


# Zamana yayılmış öznitelikleri her satırın ortalaması ve standart sapmasıyla tek vektöre indirir.
# Klasik modeller sabit uzunlukta girdi beklediği için gerekli.
def istatistik_havuzla(oznitelik):
    return np.concatenate([oznitelik.mean(axis=1), oznitelik.std(axis=1)])


# Ayar dosyasındaki öznitelik türüne göre iki boyutlu öznitelik matrisini döndürür.
def oznitelik_cikar(y, ornekleme_hizi, ayarlar):
    tur = ayarlar["tur"]
    pencere = {
        "fft_boyutu": ayarlar["fft_boyutu"],
        "pencere_uzunlugu": ayarlar["pencere_uzunlugu"],
        "adim_uzunlugu": ayarlar["adim_uzunlugu"],
    }

    if tur == "mfcc":
        oznitelik = mfcc_hesapla(y, ornekleme_hizi, ayarlar["katsayi_sayisi"],
                                 ayarlar["filtre_sayisi"], **pencere)
    elif tur == "lfcc":
        oznitelik = lfcc_hesapla(y, ornekleme_hizi, ayarlar["katsayi_sayisi"],
                                 ayarlar["filtre_sayisi"], **pencere)
    elif tur == "log_spektrogram":
        return log_spektrogram_hesapla(y, **pencere).astype(np.float32)
    else:
        raise ValueError("Bilinmeyen öznitelik türü: " + str(tur)
                         + ". Geçerli değerler: " + str(OZNITELIK_TURLERI))

    if ayarlar["delta"]:
        oznitelik = delta_ekle(oznitelik)
    return oznitelik.astype(np.float32)


# Klasik modeller için tek bir ses sinyalinden sabit uzunlukta öznitelik vektörü döndürür.
def oznitelik_vektoru(y, ornekleme_hizi, ayarlar):
    return istatistik_havuzla(oznitelik_cikar(y, ornekleme_hizi, ayarlar)).astype(np.float32)
