"""Video tablolarını train, val ve test bölümlerine ayırır (PLAN.md 4.5).

Celeb-DF'de bölme kişi bazlıdır: bir sahte video iki kişiye bağlıdır (videonun kişisi ve yüzü
kullanılan kişi); iki kişisi aynı taraftaysa o tarafa girer, farklı taraflardaysa dışarıda
bırakılır. GenVideo'da kişi bilgisi olmadığı için bölme video bazında rastgeledir. Resmi test
kümeleri değişmez.
"""

import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK, TOHUM

DISLANDI = "dislandi"
# YouTube-real videolarının kimlik ön eki; her biri kendi kişisi sayılır (tablo.py).
YOUTUBE_ONEKI = "yt"


# Videonun bağlı olduğu kişileri küme olarak döndürür (kaynak kimlik boşsa yalnızca kimlik).
def video_kisileri(kimlik, kaynak_kimlik):
    kisiler = {kimlik}
    if isinstance(kaynak_kimlik, str) and kaynak_kimlik:
        kisiler.add(kaynak_kimlik)
    return kisiler


# Adlardan tohuma bağlı, oran kadarını (yuvarlanmış) seçip küme olarak döndürür. Adlar önce
# sıralanır; seçim verilen sıradan bağımsızdır.
def rastgele_sec(adlar, oran, tohum):
    adlar = sorted(set(adlar))
    sayi = int(round(oran * len(adlar)))
    return set(np.random.default_rng(tohum).permutation(adlar)[:sayi].tolist())


# Celeb-DF tablosunun bölümlerini döndürür (tabloyla aynı sırada). Test bölümü değişmez. Eğitim
# havuzunda ünlülerin ve YouTube videolarının ayrı ayrı val_orani kadarı val'e ayrılır (tek havuzdan
# seçilse sayıca çok olan YouTube videoları ağır basar, val'e az ünlü ve az sahte düşerdi).
# Videonun bütün kişileri val'deyse val, hiçbiri val'de değilse train, karışıksa "dislandi" olur.
def celebdf_bol(tablo, val_orani, tohum=TOHUM):
    havuz = tablo["bolum"] == "train"
    kisiler = [video_kisileri(kimlik, kaynak) for kimlik, kaynak
               in zip(tablo["kimlik"], tablo["kaynak_kimlik"])]
    havuz_kisileri = set().union(*[kisi for kisi, havuzda in zip(kisiler, havuz) if havuzda])
    youtube = {kisi for kisi in havuz_kisileri if kisi.startswith(YOUTUBE_ONEKI)}
    val_kisileri = (rastgele_sec(havuz_kisileri - youtube, val_orani, tohum)
                    | rastgele_sec(youtube, val_orani, tohum))
    bolumler = []
    for kisi, havuzda in zip(kisiler, havuz):
        if not havuzda:
            bolumler.append("test")
        elif kisi <= val_kisileri:
            bolumler.append("val")
        elif kisi.isdisjoint(val_kisileri):
            bolumler.append("train")
        else:
            bolumler.append(DISLANDI)
    return pd.Series(bolumler, index=tablo.index)


# GenVideo tablosunun bölümlerini döndürür (tabloyla aynı sırada). Test üreticilerinin videoları
# testte kalır. Eğitim üreticilerinin videolarının val_orani kadarı val olur; gerçek videoların
# gercek_test_orani kadarı test, val_orani kadarı val olur. Seçimler videonun kimliğine göre ve
# tohuma bağlı.
def genvideo_bol(tablo, val_orani, gercek_test_orani, tohum=TOHUM):
    bolumler = tablo["bolum"].copy()
    gercek = (tablo["etiket"] == ETIKET_GERCEK) & (tablo["bolum"] == "train")
    sahte = (tablo["etiket"] != ETIKET_GERCEK) & (tablo["bolum"] == "train")

    gercek_idleri = sorted(tablo.loc[gercek, "dosya_id"])
    karisik = np.random.default_rng(tohum).permutation(gercek_idleri).tolist()
    test_sayisi = int(round(gercek_test_orani * len(karisik)))
    val_sayisi = int(round(val_orani * len(karisik)))
    gercek_test = set(karisik[:test_sayisi])
    gercek_val = set(karisik[test_sayisi:test_sayisi + val_sayisi])
    sahte_val = rastgele_sec(tablo.loc[sahte, "dosya_id"], val_orani, tohum + 1)

    bolumler[tablo["dosya_id"].isin(gercek_test)] = "test"
    bolumler[tablo["dosya_id"].isin(gercek_val | sahte_val)] = "val"
    return bolumler
