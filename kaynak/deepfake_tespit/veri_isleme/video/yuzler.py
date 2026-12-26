"""Videoların karelerinde yüz bulur (OpenCV YuNet), yüzü kare bir alanla kırpar ve aynı boyuta
getirir.

Yüzler, kare şeritleriyle aynı 16 andan (aynı pencere ve hedef zamanlar) ama kırpılmamış karelerden
alınır; böylece yüz şeridindeki k. kare, kare şeridindeki k. kareyle aynı andır. Her karede en büyük
yüz seçilir; yüz bulunamayan karelerde en yakın karenin yüz kutusu kullanılır.
"""

import hashlib
import os
import urllib.request

import av
import cv2
import numpy as np

from deepfake_tespit.ayar import MODEL_KLASORU
from deepfake_tespit.veri_isleme.video.kareler import (
    hedef_zamanlar,
    kareleri_oku,
    seridi_kaydet,
    videonun_penceresi,
)

# YuNet modelinin yerel yolu; yoksa video_veri.yaml'daki adresten indirilir (yuz_modelini_hazirla).
YUZ_MODEL_YOLU = MODEL_KLASORU / "yuz" / "face_detection_yunet_2023mar.onnx"
# YuNet'in yüz kutularının birbirinin içine geçtiği durumda eleme eşiği ve en fazla aday sayısı;
# OpenCV örneklerindeki değerler.
NMS_ESIGI = 0.3
EN_FAZLA_ADAY = 5000
# Her paralel işlemde yüz bulucu bir kez kurulur; kurulması pahalı ve işlemler arasında taşınamıyor.
_BULUCULAR = {}


# Dosyanın SHA-256 özetini döndürür.
def dosya_ozeti(yol):
    with open(yol, "rb") as dosya:
        return hashlib.sha256(dosya.read()).hexdigest()


# Yüz bulucu modelini yoksa adresten indirir; dosyanın özeti beklenenle aynı değilse hata verir.
# İndirme önce geçici dosyaya yapılır; yarıda kalan indirme model dosyası gibi görünmez.
def yuz_modelini_hazirla(model_yolu, adres, beklenen_ozet):
    if not model_yolu.exists():
        model_yolu.parent.mkdir(parents=True, exist_ok=True)
        gecici = model_yolu.with_name(model_yolu.name + ".indiriliyor")
        urllib.request.urlretrieve(adres, gecici)
        os.replace(gecici, model_yolu)
    ozet = dosya_ozeti(model_yolu)
    if ozet != beklenen_ozet:
        raise ValueError("Yüz bulucu modelinin özeti beklenenden farklı (" + ozet + "); dosyayı "
                         "silip yeniden indirin: " + str(model_yolu))
    return model_yolu


# Verilen model dosyasıyla YuNet yüz bulucusunu kurar; aynı işlemde ikinci çağrıda kurulmuşu
# döndürür.
def yuz_bulucu(model_yolu, skor_esigi):
    anahtar = (str(model_yolu), skor_esigi)
    if anahtar not in _BULUCULAR:
        _BULUCULAR[anahtar] = cv2.FaceDetectorYN.create(str(model_yolu), "", (320, 320),
                                                        skor_esigi, NMS_ESIGI, EN_FAZLA_ADAY)
    return _BULUCULAR[anahtar]


# Karedeki en büyük yüzün kutusunu (x, y, genişlik, yükseklik) ve güvenini orijinal kare
# koordinatlarında döndürür; kenarı en_kucuk_yuz'dan küçük yüzler sayılmaz, yüz yoksa None.
# Kare, uzun kenarı tespit_kenari'nı geçmeyecek şekilde küçültülüp aranır (hız için).
def en_buyuk_yuz(bulucu, kare, tespit_kenari, en_kucuk_yuz):
    yukseklik, genislik = kare.shape[:2]
    oran = min(1.0, tespit_kenari / max(yukseklik, genislik))
    if oran < 1.0:
        kare = cv2.resize(kare, (round(genislik * oran), round(yukseklik * oran)),
                          interpolation=cv2.INTER_AREA)
    bulucu.setInputSize((kare.shape[1], kare.shape[0]))
    _, yuzler = bulucu.detect(kare)
    if yuzler is None:
        return None
    adaylar = []
    for yuz in yuzler:
        sol, ust, yuz_genisligi, yuz_yuksekligi = (yuz[:4] / oran).tolist()
        if min(yuz_genisligi, yuz_yuksekligi) >= en_kucuk_yuz:
            adaylar.append((sol, ust, yuz_genisligi, yuz_yuksekligi, float(yuz[-1])))
    if not adaylar:
        return None
    return max(adaylar, key=lambda aday: aday[2] * aday[3])


# Yüz bulunamayan karelerin (None) yerine en yakın yüzlü karenin kutusunu koyar; eşitlikte önceki
# kare seçilir. Hiç yüz yoksa listeyi olduğu gibi döndürür.
def kutulari_doldur(kutular):
    yuzlu_siralar = [sira for sira, kutu in enumerate(kutular) if kutu is not None]
    if not yuzlu_siralar:
        return list(kutular)
    return [kutu if kutu is not None
            else kutular[min(yuzlu_siralar, key=lambda yuzlu: abs(yuzlu - sira))]
            for sira, kutu in enumerate(kutular)]


# Yüzü ortalayan, kenarı yüz kutusunun uzun kenarının kenar_payi katı olan kare alanı kırpar ve
# boyut x boyut'a getirir. Karenin dışına taşan kısım siyahla doldurulur; yüz hep ortada kalır.
def yuz_kirp(kare, kutu, kenar_payi, boyut):
    kutu_solu, kutu_ustu, genislik, yukseklik = kutu[:4]
    kenar = max(1, int(round(max(genislik, yukseklik) * kenar_payi)))
    sol = int(round(kutu_solu + genislik / 2 - kenar / 2))
    ust = int(round(kutu_ustu + yukseklik / 2 - kenar / 2))
    kare_yuksekligi, kare_genisligi = kare.shape[:2]
    dolgu = max(0, -sol, -ust, sol + kenar - kare_genisligi, ust + kenar - kare_yuksekligi)
    if dolgu:
        kare = cv2.copyMakeBorder(kare, dolgu, dolgu, dolgu, dolgu, cv2.BORDER_CONSTANT, value=0)
    kirpilmis = kare[ust + dolgu:ust + dolgu + kenar, sol + dolgu:sol + dolgu + kenar]
    yontem = cv2.INTER_AREA if kenar > boyut else cv2.INTER_CUBIC
    return cv2.resize(kirpilmis, (boyut, boyut), interpolation=yontem)


# Tek bir videonun yüz şeridini çıkarır. Paralel işlemlerde çağrılmak üzere tek sözlük alır ve
# döndürür: girdide dosya_id, yol, cikti, sure_sn, kare_ayarlari, yuz_ayarlari, model_yolu ve
# isteğe bağlı aralik (kare şeridiyle aynı pencere için); çıktıda dosya_id, durum (tamam, yuz_yok,
# okunamadi), yüzlü kare sayısı, ortalama güven ve yüzün karenin kısa kenarına oranı. bulucu
# verilmezse işlemin kendi bulucusu kullanılır (testler için).
def videonun_yuzlerini_isle(gorev, bulucu=None):
    kare_ayarlari = gorev["kare_ayarlari"]
    yuz_ayarlari = gorev["yuz_ayarlari"]
    sonuc = {"dosya_id": gorev["dosya_id"]}
    baslangic, bitis = videonun_penceresi(gorev["dosya_id"], gorev["sure_sn"], kare_ayarlari,
                                          gorev.get("aralik"))
    try:
        kareler = kareleri_oku(gorev["yol"], hedef_zamanlar(baslangic, bitis,
                                                            kare_ayarlari["kare_sayisi"]))
    except (av.error.FFmpegError, ValueError):
        return {**sonuc, "durum": "okunamadi"}
    if len(kareler) < kare_ayarlari["kare_sayisi"]:
        return {**sonuc, "durum": "okunamadi"}

    if bulucu is None:
        bulucu = yuz_bulucu(gorev["model_yolu"], yuz_ayarlari["skor_esigi"])
    kutular = [en_buyuk_yuz(bulucu, kare, yuz_ayarlari["tespit_kenari"],
                            yuz_ayarlari["en_kucuk_yuz"]) for kare in kareler]
    yuzluler = [kutu for kutu in kutular if kutu is not None]
    sonuc["yuzlu_kare"] = len(yuzluler)
    if yuzluler:
        kisa_kenar = min(kareler[0].shape[:2])
        sonuc["ortalama_guven"] = round(float(np.mean([kutu[4] for kutu in yuzluler])), 3)
        sonuc["yuz_orani"] = round(float(np.mean([max(kutu[2:4]) for kutu in yuzluler]))
                                   / kisa_kenar, 3)
    if len(yuzluler) < yuz_ayarlari["en_az_yuzlu_kare"]:
        return {**sonuc, "durum": "yuz_yok"}

    kirpintilar = [yuz_kirp(kare, kutu, yuz_ayarlari["kenar_payi"], yuz_ayarlari["boyut"])
                   for kare, kutu in zip(kareler, kutulari_doldur(kutular))]
    seridi_kaydet(kirpintilar, gorev["cikti"], yuz_ayarlari["jpeg_kalitesi"])
    return {**sonuc, "durum": "tamam"}


# Önceki durum tablosundaki bir videonun satırı yeniden işlemeden kullanılabilir mi: yüz bilgileri
# (yüzlü kare sayısı) yazılmış olmalı; durum "tamam" ise yüz şeridi de diskte olmalı, "yuz_yok" ise
# şerit zaten yok. Öteki durumlar (okunamadi) ve yüz bilgisi olmayan satırlar yeniden işlenir. Eski
# bir sürüm, şeridi olan videolara yalnızca "tamam" yazıyordu; o satırların bilgileri böyle geri
# gelir (PLAN.md 5.8e).
def onceki_satir_gecerli_mi(onceki_satir, serit_var):
    if onceki_satir is None:
        return False
    yuzlu_kare = onceki_satir.get("yuzlu_kare")
    if yuzlu_kare is None or np.isnan(float(yuzlu_kare)):
        return False
    if onceki_satir.get("durum") == "tamam":
        return serit_var
    return onceki_satir.get("durum") == "yuz_yok"
