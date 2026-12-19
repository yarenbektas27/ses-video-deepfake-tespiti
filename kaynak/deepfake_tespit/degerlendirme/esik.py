"""Karar eşiğini seçer: skoru eşiğin üstündeki video "sahte" sayılır (PLAN.md 5.5c).

EER sıralamanın ne kadar iyi olduğunu ölçer, ama demoda bir videoya "sahte" ya da "gerçek"
demek için bir eşik gerekir. Val kümesindeki gruplar (ör. veri setleri) farklı büyüklükte;
bütün videolar tek havuzda sayılırsa eşiği büyük grup belirler. Burada her grubun dengeli hatası
((yanlış alarm + kaçırılan) / 2) ayrı hesaplanır ve grupların ortalaması en aza indirilir: her
grup ve iki hata türü eşit ağırlıkta.
"""

import numpy as np

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE

# En küçük skorun altındaki ve en büyüğün üstündeki aday eşikler bu kadar uzakta.
KENAR_PAYI = 1e-6


# Verilen eşikte gerçeklerin "sahte" denilen payını (yanlış alarm) ve sahtelerin "gerçek"
# denilen payını (kaçırılan) döndürür. Bir sınıf hiç yoksa onun oranı NaN olur.
def hata_oranlari(etiketler, skorlar, esik):
    etiketler = np.asarray(etiketler)
    skorlar = np.asarray(skorlar, dtype=np.float64)
    gercekler = skorlar[etiketler == ETIKET_GERCEK]
    sahteler = skorlar[etiketler == ETIKET_SAHTE]
    yanlis_alarm = float(np.mean(gercekler > esik)) if len(gercekler) else float("nan")
    kacirilan = float(np.mean(sahteler <= esik)) if len(sahteler) else float("nan")
    return yanlis_alarm, kacirilan


# Her grubun dengeli hatasını ((yanlış alarm + kaçırılan) / 2) hesaplayıp grupların eşit
# ağırlıklı ortalamasını döndürür. Her grupta iki sınıf da olmalı.
def ortalama_dengeli_hata(etiketler, skorlar, gruplar, esik):
    etiketler = np.asarray(etiketler)
    skorlar = np.asarray(skorlar, dtype=np.float64)
    gruplar = np.asarray(gruplar)
    hatalar = []
    for grup in np.unique(gruplar):
        secili = gruplar == grup
        if len(np.unique(etiketler[secili])) != 2:
            raise ValueError("Grupta iki sınıf da olmalı: " + str(grup))
        yanlis_alarm, kacirilan = hata_oranlari(etiketler[secili], skorlar[secili], esik)
        hatalar.append((yanlis_alarm + kacirilan) / 2)
    return float(np.mean(hatalar))


# Aday eşikleri döndürür: sıralı farklı skorların ardışık ortaları, ayrıca en küçük skorun hemen
# altı (hepsine "sahte") ve en büyüğün hemen üstü (hepsine "gerçek").
def aday_esikler(skorlar):
    farkli = np.unique(np.asarray(skorlar, dtype=np.float64))
    ortalar = (farkli[:-1] + farkli[1:]) / 2
    return np.concatenate([[farkli[0] - KENAR_PAYI], ortalar, [farkli[-1] + KENAR_PAYI]])


# Grupların ortalama dengeli hatasını en aza indiren eşiği seçer. Birden fazla aday eşitse
# sıralı listede ortadaki alınır; sonuç her çalıştırmada aynı.
def dengeli_esik_sec(etiketler, skorlar, gruplar):
    adaylar = aday_esikler(skorlar)
    hatalar = np.array([ortalama_dengeli_hata(etiketler, skorlar, gruplar, esik)
                        for esik in adaylar])
    en_iyiler = adaylar[np.isclose(hatalar, hatalar.min())]
    return float(en_iyiler[len(en_iyiler) // 2])
