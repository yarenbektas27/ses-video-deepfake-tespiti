"""Modellerin skorlarından EER, AUC ve eşiğe bağlı başarı metriklerini hesaplar."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE

# Skorlar P(sahte) olduğu için, eşik verilmezse 0.5'in üstü "sahte" sayılır.
VARSAYILAN_ESIK = 0.5


# Etiketlerde hem gerçek hem sahte örnek olup olmadığını kontrol eder.
# Tek sınıf varsa EER ve AUC tanımsız olduğu için hata verir.
def iki_sinif_kontrol(etiketler):
    if len(np.unique(etiketler)) < 2:
        raise ValueError("EER ve AUC için etiketlerde hem gerçek hem sahte örnek olmalı.")


# EER değerini ve bu değere ulaşılan eşiği döndürür. EER, yanlış alarm oranının (gerçeğe sahte
# deme) kaçırma oranına (sahteye gerçek deme) eşit olduğu noktadaki hata oranıdır.
def eer_hesapla(etiketler, skorlar):
    etiketler = np.asarray(etiketler)
    skorlar = np.asarray(skorlar)
    iki_sinif_kontrol(etiketler)

    yanlis_alarm, dogru_tespit, esikler = roc_curve(etiketler, skorlar, pos_label=ETIKET_SAHTE)
    kacirma = 1 - dogru_tespit

    # İki oranın birbirine en yakın olduğu nokta seçilir; tam eşit olmayabilecekleri için
    # o noktadaki iki oranın ortalaması EER olarak alınır.
    indeks = np.nanargmin(np.abs(kacirma - yanlis_alarm))
    eer = (yanlis_alarm[indeks] + kacirma[indeks]) / 2
    return float(eer), float(esikler[indeks])


# AUC, EER ve verilen eşiğe göre doğruluk, dengeli doğruluk ve F1 değerlerini sözlük olarak
# döndürür. Eşik, sonuçlar iyimser çıkmasın diye dev kümesinde seçilip test kümesine verilmeli.
def metrikleri_hesapla(etiketler, skorlar, esik=VARSAYILAN_ESIK):
    etiketler = np.asarray(etiketler)
    skorlar = np.asarray(skorlar)
    iki_sinif_kontrol(etiketler)

    eer, eer_esigi = eer_hesapla(etiketler, skorlar)
    tahminler = (skorlar >= esik).astype(int)

    return {
        "auc": float(roc_auc_score(etiketler, skorlar)),
        "eer": eer,
        "eer_esigi": eer_esigi,
        "esik": float(esik),
        "dogruluk": float(accuracy_score(etiketler, tahminler)),
        "dengeli_dogruluk": float(balanced_accuracy_score(etiketler, tahminler)),
        "f1": float(f1_score(etiketler, tahminler, pos_label=ETIKET_SAHTE, zero_division=0)),
    }


# Her grup için EER ve AUC hesaplar (ör. üretici, alt küme, çözünürlük). Grupta iki sınıf da
# varsa grubun kendi örnekleri kullanılır. Grupta tek sınıf varsa (ör. yalnızca sahte olan bir
# üretici) o grup, öteki sınıfın bütün örnekleriyle karşılaştırılır. Satırlar sözlük listesi
# olarak döner: grup, gerçek ve sahte sayısı, EER, AUC.
def grup_metrikleri(etiketler, skorlar, gruplar):
    etiketler = np.asarray(etiketler)
    skorlar = np.asarray(skorlar)
    gruplar = np.asarray(gruplar)
    iki_sinif_kontrol(etiketler)
    satirlar = []
    for grup in sorted(set(gruplar.tolist()), key=str):
        grupta = gruplar == grup
        siniflar = np.unique(etiketler[grupta])
        if len(siniflar) == 1:
            grupta = grupta | (etiketler != siniflar[0])
        satirlar.append({
            "grup": grup,
            "gercek": int(np.sum(grupta & (etiketler == ETIKET_GERCEK))),
            "sahte": int(np.sum(grupta & (etiketler == ETIKET_SAHTE))),
            "eer": eer_hesapla(etiketler[grupta], skorlar[grupta])[0],
            "auc": float(roc_auc_score(etiketler[grupta], skorlar[grupta])),
        })
    return satirlar
