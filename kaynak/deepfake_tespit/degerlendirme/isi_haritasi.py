"""Bir karenin hangi bölgesinin modelin kararını etkilediğini kapatma yöntemiyle gösterir (Faz 6.2,
Faz 7 demosu).

Yöntem (Zeiler ve Fergus, 2014): karenin küçük bir kare parçası düz bir renkle kapatılır ve
skorun (logit) ne kadar değiştiğine bakılır; parça kare boyunca kaydırılarak tekrarlanır. Bir
pikselin değeri, onu kapatan parçaların ortalama skor düşüşüdür: pozitif değer o bölgenin skoru
"sahte" yönüne ittiğini, negatif değer "gerçek" yönüne ittiğini gösterir. Model değiştirilmez
ve gradyan gerekmez; yalnızca modelin girdiye verdiği tepkiye bakılır.

Dolgu rengi CLIP'in normalizasyon ortalaması: kapatılan bölge normalize edilmiş girdide sıfır
olur. Tam karelerde kapatma köşe maskesinden önce yapılır; maskelenen köşe her kopyada yine siyah
kalır ve haritada sıfır gösterilir (model o bölgeyi hiç görmüyor; video_tahminci.py).

Sınırlılık: kapatma, modelin bölgeye tek başına verdiği tepkiyi ölçer. Model kararını bütün
kareye yayılmış bir dokudan (ör. sıkıştırma izleri) veriyorsa hiçbir parça tek başına skoru
belirgin değiştirmez ve harita zayıf çıkar.
"""

import numpy as np

# Görselleştirmede haritanın kareyle karışma oranı (en güçlü bölgede)
KARISIM_ORANI = 0.6
# Pozitif (sahte yönü) kırmızı, negatif (gerçek yönü) mavi; RGB.
SAHTE_RENGI = np.array([220, 40, 40], dtype=np.float64)
GERCEK_RENGI = np.array([40, 90, 220], dtype=np.float64)


# Kapatma parçalarının sol üst köşelerini döndürür; son parça karenin kenarına dayanır, böylece
# her piksel en az bir parçayla kapatılır.
def kapatma_konumlari(boyut, pencere, adim):
    if not 0 < pencere <= boyut or adim <= 0:
        raise ValueError("Pencere 1 ile kare boyutu arasında, adım pozitif olmalı.")
    konumlar = list(range(0, boyut - pencere + 1, adim))
    if konumlar[-1] != boyut - pencere:
        konumlar.append(boyut - pencere)
    return konumlar


# Karenin, verilen konumlardaki parçaları dolgu rengiyle kapatılmış kopyalarını döndürür:
# (konum sayısı, yükseklik, genişlik, 3) uint8.
def kapatilmis_kopyalar(kare, konumlar, pencere, dolgu):
    kopyalar = np.repeat(kare[None], len(konumlar), axis=0)
    for sira, (ust, sol) in enumerate(konumlar):
        kopyalar[sira, ust:ust + pencere, sol:sol + pencere] = dolgu
    return kopyalar


# Karenin kapatma haritasını hesaplar. skorla, uint8 kareleri (N, yükseklik, genişlik, 3) alıp
# skorlarını (N,) döndüren bir fonksiyon; maskeleme gibi modelin girdi hazırlığı onun içinde
# yapılır. (harita (yükseklik, genişlik) float64, karenin kapatılmamış skoru) döndürür.
def kapatma_haritasi(skorla, kare, pencere, adim, dolgu, batch):
    yukseklik, genislik = kare.shape[:2]
    konumlar = [(ust, sol) for ust in kapatma_konumlari(yukseklik, pencere, adim)
                for sol in kapatma_konumlari(genislik, pencere, adim)]
    temel = float(np.asarray(skorla(kare[None]))[0])
    toplam = np.zeros((yukseklik, genislik), dtype=np.float64)
    sayi = np.zeros((yukseklik, genislik), dtype=np.float64)
    for bas in range(0, len(konumlar), batch):
        parca = konumlar[bas:bas + batch]
        skorlar = np.asarray(skorla(kapatilmis_kopyalar(kare, parca, pencere, dolgu)),
                             dtype=np.float64)
        for (ust, sol), skor in zip(parca, skorlar):
            toplam[ust:ust + pencere, sol:sol + pencere] += temel - skor
            sayi[ust:ust + pencere, sol:sol + pencere] += 1
    return toplam / sayi, temel


# Haritayı karenin üstüne boyar: pozitif bölgeler kırmızı, negatifler mavi; renk yoğunluğu
# değerin olcek'e oranı (olcek verilmezse haritanın en büyük mutlak değeri). uint8 RGB döndürür.
def haritayi_boya(kare, harita, olcek=None):
    olcek = olcek or float(np.abs(harita).max())
    if olcek == 0:
        return kare.copy()
    oran = np.clip(harita / olcek, -1.0, 1.0)
    renk = np.where(oran[..., None] >= 0, SAHTE_RENGI, GERCEK_RENGI)
    agirlik = KARISIM_ORANI * np.abs(oran)[..., None]
    boyali = (1 - agirlik) * kare.astype(np.float64) + agirlik * renk
    return np.clip(np.rint(boyali), 0, 255).astype(np.uint8)
