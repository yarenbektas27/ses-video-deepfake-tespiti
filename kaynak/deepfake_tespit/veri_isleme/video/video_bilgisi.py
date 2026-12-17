"""Video dosyalarının biçim bilgilerini (çözünürlük, kare sayısı, süre, kare hızı, kodek, bit hızı)
PyAV ile okur.

OpenCV bu iş için kullanılmıyor: GenVideo'nun gerçek videolarında (değişken kare hızlı) kare hızını
ve kare sayısını yanlış veriyor, kareleri de yarıda kesiyordu (PLAN.md 4.3). Kare sayısı, videonun
akışındaki paketler sayılarak bulunur; kareler çözülmediği için hızlıdır. Kare hızı ortalamadır
(kare sayısı / süre).
"""

import av
import pandas as pd

from deepfake_tespit.yardimci.bildirim import sessiz

BAYT_MB = 1e6
BIT_KBPS = 1e3
# Tam sayı sütunları; okunamayan videolarda boş kaldıkları için ondalığa dönmesinler.
TAM_SAYI_SUTUNLARI = ["genislik", "yukseklik", "kare_sayisi"]


# Video akışının süresini saniye olarak döndürür; akışta yazmıyorsa dosyanın süresini kullanır.
def akis_suresi(kap, akis):
    if akis.duration:
        return float(akis.duration * akis.time_base)
    if kap.duration:
        return kap.duration / av.time_base
    return 0.0


# Videonun ilk karesinin çözülebildiğini doğrular; dosya açılıyor ama kodeği çözülemiyorsa False.
def ilk_kare_cozuluyor_mu(yol):
    try:
        with av.open(str(yol)) as kap:
            for _ in kap.decode(video=0):
                return True
    except av.error.FFmpegError:
        return False
    return False


# Videonun biçim bilgilerini sözlük olarak döndürür. Dosya açılamazsa, video akışı yoksa, hiç
# karesi yoksa ya da ilk karesi çözülemiyorsa None döndürür.
def video_bilgisi_oku(yol):
    try:
        with av.open(str(yol)) as kap:
            if not kap.streams.video:
                return None
            akis = kap.streams.video[0]
            genislik = akis.codec_context.width
            yukseklik = akis.codec_context.height
            kodek = akis.codec_context.name
            sure = akis_suresi(kap, akis)
            kare_sayisi = sum(1 for paket in kap.demux(akis) if paket.size > 0)
    except av.error.FFmpegError:
        return None
    if kare_sayisi == 0 or sure <= 0 or not ilk_kare_cozuluyor_mu(yol):
        return None
    boyut = yol.stat().st_size
    return {
        "genislik": genislik,
        "yukseklik": yukseklik,
        "kare_hizi": round(kare_sayisi / sure, 3),
        "kare_sayisi": kare_sayisi,
        "sure_sn": round(sure, 3),
        "kodek": kodek,
        "boyut_mb": round(boyut / BAYT_MB, 3),
        "bit_hizi_kbps": round(8 * boyut / sure / BIT_KBPS, 1),
    }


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
