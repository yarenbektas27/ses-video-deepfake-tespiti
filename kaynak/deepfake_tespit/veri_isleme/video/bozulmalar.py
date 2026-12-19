"""Kare ve yüz şeritlerine sosyal medya videolarının hâlini taklit eden bozulmalar (PLAN.md 5.2).

İnternete yüklenen videolar küçültülür, yeniden sıkıştırılır ve çoğu zaman bulanıklaşır. Bu
bozulmalar sahteliğin ince izlerini silebilir; model yalnızca temiz videoları görürse gerçek
dünyada şaşırır. Burada üç bozulma var: küçültüp yeniden büyütme, Gauss bulanıklığı ve JPEG
sıkıştırması. Bulanıklık ve JPEG için olasılık ve aralıklar Wang vd.'nin (2020) kullandıklarına
yakın.

Bir videonun 16 karesine aynı parametreler uygulanır; gerçek bir yükleme de bütün videoyu aynı
şekilde bozar. Parametreler videonun kimliğine ve kopya numarasına bağlı bir üreteçle seçilir:
her çalıştırmada ve işçi sayısından bağımsız olarak aynı. Bozulmalar etikete bakmaz; gerçek ve
sahte videolara aynı dağılımdan uygulanır.

Sınırlılık: bozulmalar 224x224'lük kırpılmış karelere uygulanıyor; asıl videonun H.264 ile
yeniden sıkıştırılması değil, onun yaklaşık bir taklidi.
"""

import zlib

import cv2
import numpy as np

from deepfake_tespit.ayar import TOHUM

BOZULMA_ADLARI = ("olcek", "bulaniklik", "jpeg")


# Videoya ve kopya numarasına özgü, her çalıştırmada aynı rastgele sayı üretecini döndürür.
def bozulma_ureteci(dosya_id, kopya):
    return np.random.default_rng([TOHUM, kopya, zlib.crc32(dosya_id.encode("utf-8"))])


# Bir videonun bozulma parametrelerini seçer: her bozulma kendi olasılığıyla uygulanır, değeri
# aralığından düzgün dağılımla seçilir; uygulanmayan bozulmanın değeri None. JPEG kalitesi tam
# sayıya yuvarlanır.
def bozulma_parametreleri(uretec, ayarlar):
    parametreler = {}
    # Değer, bozulma uygulanmasa da çekilir; böylece bir bozulmanın olasılığı değişince ötekilerin
    # değerleri değişmez.
    for ad in BOZULMA_ADLARI:
        uygula = uretec.random() < ayarlar[ad]["olasilik"]
        deger = uretec.uniform(*ayarlar[ad]["aralik"])
        parametreler[ad] = (int(round(deger)) if ad == "jpeg" else float(deger)) if uygula else None
    return parametreler


# Kareyi oran kadar küçültüp eski boyutuna geri büyütür; düşük çözünürlüklü yüklemeyi taklit eder.
def kucultup_buyut(kare, oran):
    yukseklik, genislik = kare.shape[:2]
    kucuk = cv2.resize(kare, (max(1, round(genislik * oran)), max(1, round(yukseklik * oran))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(kucuk, (genislik, yukseklik), interpolation=cv2.INTER_LINEAR)


# Kareye standart sapması sigma piksel olan Gauss bulanıklığı uygular.
def bulaniklastir(kare, sigma):
    return cv2.GaussianBlur(kare, (0, 0), sigma)


# RGB kareyi verilen kalitede JPEG'e sıkıştırıp geri açar. OpenCV renkleri BGR beklediği için
# kodlamadan önce çevrilir.
def jpeg_sikistir(kare, kalite):
    basarili, kodlanmis = cv2.imencode(".jpg", cv2.cvtColor(kare, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, kalite])
    if not basarili:
        raise ValueError("Kare JPEG'e sıkıştırılamadı.")
    return cv2.cvtColor(cv2.imdecode(kodlanmis, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# (kare sayısı, yükseklik, genişlik, 3) uint8 RGB karelere seçilen bozulmaları uygular ve yeni dizi
# döndürür. Sıra bir yüklemedeki gibi: önce küçültme, sonra bulanıklık, en son sıkıştırma.
def kareleri_boz(kareler, parametreler):
    bozuk = []
    for kare in kareler:
        if parametreler["olcek"] is not None:
            kare = kucultup_buyut(kare, parametreler["olcek"])
        if parametreler["bulaniklik"] is not None:
            kare = bulaniklastir(kare, parametreler["bulaniklik"])
        if parametreler["jpeg"] is not None:
            kare = jpeg_sikistir(kare, parametreler["jpeg"])
        bozuk.append(kare)
    return np.stack(bozuk).astype(np.uint8)
