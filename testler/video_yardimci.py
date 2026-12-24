"""Video testlerinde kullanılan küçük test videolarını üretir."""

from fractions import Fraction

import av
import numpy as np

# Her karenin parlaklığı numarası * PARLAKLIK_ADIMI; sıkıştırmaya rağmen kareler parlaklıklarından
# ayırt edilebiliyor.
PARLAKLIK_ADIMI = 8
MILISANIYE = Fraction(1, 1000)


# Verilen zamanlarda (milisaniye) birer kare içeren, k. karesinin parlaklığı k * PARLAKLIK_ADIMI
# olan bir mp4 yazar. Zamanlar eşit aralıklı değilse video değişken kare hızlı olur.
def zamanli_video(yol, zamanlar_ms, genislik=64, yukseklik=48):
    with av.open(str(yol), "w") as kap:
        akis = kap.add_stream("mpeg4", rate=50)
        akis.width, akis.height, akis.pix_fmt = genislik, yukseklik, "yuv420p"
        akis.codec_context.time_base = MILISANIYE
        akis.time_base = MILISANIYE
        for numara, zaman in enumerate(zamanlar_ms):
            dizi = np.full((yukseklik, genislik, 3), numara * PARLAKLIK_ADIMI, dtype=np.uint8)
            kare = av.VideoFrame.from_ndarray(dizi, format="rgb24")
            kare.pts = zaman
            kare.time_base = MILISANIYE
            for paket in akis.encode(kare):
                kap.mux(paket)
        for paket in akis.encode():
            kap.mux(paket)
    return yol


# Karenin ortalama parlaklığından numarasını tahmin eder.
def kare_numarasi(kare):
    return int(round(kare.mean() / PARLAKLIK_ADIMI))


# YuNet'in arayüzünü taklit eden bulucu: setInputSize ile verilen boyuta göre, kendisine verilen
# kutuları (tam boyutlu karede) ölçekleyip YuNet biçiminde (x, y, g, y, 10 nokta, güven) döndürür.
class SahteBulucu:

    # kutular: tam boyutlu karede (x, y, genişlik, yükseklik, güven) listesi; tam_genislik: karenin
    # genişliği.
    def __init__(self, kutular, tam_genislik):
        self.kutular = kutular
        self.tam_genislik = tam_genislik
        self.girdi_genisligi = None

    # Aranacak karenin boyutunu kaydeder.
    def setInputSize(self, boyut):
        self.girdi_genisligi = boyut[0]

    # Kutuları aranan karenin ölçeğine çevirip döndürür; kutu yoksa (1, None).
    def detect(self, kare):
        if not self.kutular:
            return 1, None
        oran = self.girdi_genisligi / self.tam_genislik
        satirlar = [[sol * oran, ust * oran, genislik * oran, yukseklik * oran] + [0.0] * 10
                    + [guven] for sol, ust, genislik, yukseklik, guven in self.kutular]
        return 1, np.array(satirlar, dtype=np.float32)
