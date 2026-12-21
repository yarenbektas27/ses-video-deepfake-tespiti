"""Video sisteminin skorlarını hesaplar: başlıkları CLIP özniteliklerine uygular, iki dalın video
skorlarını tabloya koyar ve son skoru üretir (PLAN.md 5.5, 6).

Bütün skorlar logit (PLAN.md 5.5e). Val'de birleştirme yöntemleri karşılaştırılırken
(video_birlestir.py) ve test kümelerinde son ölçümde (video_test_degerlendir.py) aynı
fonksiyonlar kullanılır; böylece iki yerde aynı sistem ölçülür.
"""

import joblib
import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ETIKET_SAHTE, ISLENMIS_VERI_KLASORU, MODEL_KLASORU
from deepfake_tespit.degerlendirme.birlestirme import (
    OGRENILEN,
    dallari_birlestir,
    ogrenilen_oznitelikler,
    video_skoru,
)
from deepfake_tespit.mimariler.video_baslik import ham_skor_hesapla, karelere_ac
from deepfake_tespit.oznitelikler.video_oznitelik import oznitelik_parcasi_oku

CLIP_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "clip"


# Kaydedilmiş bir CLIP başlığını adıyla yükler (modeller/video_clip_<ad>.joblib).
def baslik_yukle(ad):
    return joblib.load(MODEL_KLASORU / ("video_clip_" + ad + ".joblib"))


# Bir başlığı bir parçanın bütün videolarına uygular. Dosya kimliğiyle eşleşen video skorlarını
# (logit) ve parçanın bilgi tablosunu döndürür.
def basligi_uygula(model, kaynak, veri_seti, bolum, yontem, en_yuksek_sayisi,
                   clip_klasoru=CLIP_KLASORU):
    oznitelikler, bilgi = oznitelik_parcasi_oku(clip_klasoru / kaynak, veri_seti, bolum)
    kareler, _ = karelere_ac(oznitelikler, bilgi["etiket"])
    kare_skorlari = ham_skor_hesapla(model, kareler).reshape(oznitelikler.shape[:2])
    return pd.Series(video_skoru(kare_skorlari, yontem, en_yuksek_sayisi),
                     index=bilgi["dosya_id"].to_numpy()), bilgi


# Verilen veri setlerinin bir bölümünü iki daldan geçirir; her video için kare skoru ve (yüzü
# varsa) yüz skoru içeren tabloyu döndürür. Kare dalının bilgi tablosu esas alınır; yüz şeridi
# olmayan videoların yüz skoru NaN.
def dal_skorlari(yuz_modeli, kare_modeli, veri_setleri, bolum, yontem, en_yuksek_sayisi,
                 clip_klasoru=CLIP_KLASORU):
    parcalar = []
    for veri_seti in veri_setleri:
        kare, bilgi = basligi_uygula(kare_modeli, "kare", veri_seti, bolum, yontem,
                                     en_yuksek_sayisi, clip_klasoru)
        yuz, _ = basligi_uygula(yuz_modeli, "yuz", veri_seti, bolum, yontem, en_yuksek_sayisi,
                                clip_klasoru)
        parca = bilgi[["dosya_id", "etiket", "alt_kume"]].copy()
        parca["veri_seti"] = veri_seti
        parca["kare"] = kare.to_numpy()
        parca["yuz"] = yuz.reindex(parca["dosya_id"]).to_numpy()
        parcalar.append(parca)
    return pd.concat(parcalar, ignore_index=True)


# Öğrenilen birleştiricinin bir tablodaki videolara verdiği skorları (logit) döndürür.
def birlestirici_skorlari(model, tablo):
    kararlar = model.decision_function(ogrenilen_oznitelikler(tablo["yuz"], tablo["kare"]))
    # decision_function ikinci sınıf (classes_[1]) için pozitif; sahte birinci sınıfsa ters
    # çevrilir.
    if list(model.classes_).index(ETIKET_SAHTE) == 0:
        kararlar = -kararlar
    return np.asarray(kararlar, dtype=np.float64)


# Son sistemin skorunu döndürür: öğrenilen birleştirmede verilen birleştirici model, ötekilerde
# sabit kural (birlestirme.dallari_birlestir).
def son_skorlar(tablo, dal_yontemi, birlestirici=None):
    if dal_yontemi == OGRENILEN:
        if birlestirici is None:
            raise ValueError("Öğrenilen birleştirme için birleştirici model verilmeli.")
        return birlestirici_skorlari(birlestirici, tablo)
    return dallari_birlestir(tablo["yuz"], tablo["kare"], dal_yontemi)
