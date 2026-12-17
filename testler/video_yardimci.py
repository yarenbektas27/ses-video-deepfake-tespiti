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
