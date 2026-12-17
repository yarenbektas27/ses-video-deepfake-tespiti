"""Video dosyalarının biçim bilgilerini (çözünürlük, kare hızı, süre, kodek, bit hızı) okur."""

import cv2
import pandas as pd

from deepfake_tespit.yardimci.bildirim import sessiz

BAYT_MB = 1e6
BIT_KBPS = 1e3
# Tam sayı sütunları; okunamayan videolarda boş kaldıkları için ondalığa dönmesinler.
TAM_SAYI_SUTUNLARI = ["genislik", "yukseklik", "kare_sayisi"]


# Videonun dört karakterlik kodek adını (ör. "avc1") döndürür; OpenCV bunu tek sayı olarak veriyor.
def kodek_adi(fourcc):
    return "".join(chr((int(fourcc) >> (8 * sira)) & 0xFF) for sira in range(4)).strip("\x00 ")


# Videonun biçim bilgilerini sözlük olarak döndürür; dosya açılamazsa veya hiç karesi yoksa None.
# Kare sayısı dosyanın başlığından okunur, kareler tek tek sayılmaz; bu yüzden hızlıdır.
def video_bilgisi_oku(yol):
    video = cv2.VideoCapture(str(yol))
    try:
        if not video.isOpened():
            return None
        kare_hizi = video.get(cv2.CAP_PROP_FPS)
        kare_sayisi = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if kare_hizi <= 0 or kare_sayisi <= 0:
            return None
        sure = kare_sayisi / kare_hizi
        boyut = yol.stat().st_size
        return {
            "genislik": int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "yukseklik": int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "kare_hizi": round(kare_hizi, 3),
            "kare_sayisi": kare_sayisi,
            "sure_sn": round(sure, 3),
            "kodek": kodek_adi(video.get(cv2.CAP_PROP_FOURCC)),
            "boyut_mb": round(boyut / BAYT_MB, 3),
            "bit_hizi_kbps": round(8 * boyut / sure / BIT_KBPS, 1),
        }
    finally:
        video.release()


# Yollardaki videoların bilgilerini sırayla okur; yollarla aynı sırada, durum sütunlu (tamam,
# okunamadi, eksik) bir tablo döndürür. Her ilerleme_araligi videoda bir bildir çağrılır.
def bilgileri_oku(yollar, ilerleme_araligi=1000, bildir=sessiz):
    satirlar = []
    for sira, yol in enumerate(yollar, 1):
        if not yol.exists():
            satirlar.append({"durum": "eksik"})
        else:
            bilgi = video_bilgisi_oku(yol)
            satirlar.append({"durum": "tamam" if bilgi else "okunamadi", **(bilgi or {})})
        if sira % ilerleme_araligi == 0:
            bildir("  ", sira, "/", len(yollar))
    tablo = pd.DataFrame(satirlar)
    for sutun in TAM_SAYI_SUTUNLARI:
        if sutun in tablo:
            tablo[sutun] = tablo[sutun].astype("Int64")
    return tablo
