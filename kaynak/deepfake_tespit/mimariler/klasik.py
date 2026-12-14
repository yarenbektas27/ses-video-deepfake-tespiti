"""Klasik makine öğrenmesi modellerini ölçekleyiciyle birlikte kurar ve P(sahte) skorları üretir."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE, TOHUM

MODEL_ADLARI = ("lojistik_regresyon", "svm", "random_forest", "xgboost")


# Adı verilen modeli ayar dosyasındaki parametrelerle oluşturur. Sınıf dengesizliğine karşı
# az olan sınıfa (gerçek) daha fazla ağırlık verilir; XGBoost bunu scale_pos_weight ile yapar.
def ham_model_olustur(ad, parametreler, etiketler):
    if ad == "lojistik_regresyon":
        return LogisticRegression(class_weight="balanced", random_state=TOHUM, **parametreler)
    if ad == "svm":
        return SVC(class_weight="balanced", random_state=TOHUM, **parametreler)
    if ad == "random_forest":
        return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=TOHUM,
                                      **parametreler)
    if ad == "xgboost":
        # scale_pos_weight = gerçek sayısı / sahte sayısı. Sahte sınıf çok olduğu için 1'den küçük.
        gercek_sayisi = np.sum(etiketler == ETIKET_GERCEK)
        sahte_sayisi = np.sum(etiketler == ETIKET_SAHTE)
        return XGBClassifier(scale_pos_weight=gercek_sayisi / sahte_sayisi, n_jobs=-1,
                             random_state=TOHUM, eval_metric="logloss", **parametreler)
    raise ValueError("Bilinmeyen model adı: " + str(ad) + ". Seçenekler: " + str(MODEL_ADLARI))


# Önce öznitelikleri ölçekleyen, sonra modeli çalıştıran bir pipeline döndürür. Ölçekleyici
# yalnızca eğitim verisine göre ayarlandığı için dev/test verisinden bilgi sızmaz.
def model_olustur(ad, parametreler, etiketler):
    return Pipeline([
        ("olcekleyici", StandardScaler()),
        ("model", ham_model_olustur(ad, parametreler, np.asarray(etiketler))),
    ])


# Eğitilmiş modelden her örnek için P(sahte) skoru alır. SVM olasılık vermediği için karar
# fonksiyonu sigmoid ile 0-1 arasına çevrilir; sınırdaki örnekler 0.5'e denk gelir.
def skor_hesapla(model, oznitelikler):
    if hasattr(model, "predict_proba"):
        sahte_sutunu = list(model.classes_).index(ETIKET_SAHTE)
        return model.predict_proba(oznitelikler)[:, sahte_sutunu]

    karar = model.decision_function(oznitelikler)
    # decision_function, sınıflar sıralıyken ikinci sınıf (sahte) için pozitif değer verir.
    if list(model.classes_).index(ETIKET_SAHTE) == 0:
        karar = -karar
    return 1 / (1 + np.exp(-karar))
