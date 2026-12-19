"""CLIP öznitelikleri üzerindeki küçük sınıflandırıcılar (başlıklar, PLAN.md 5.4).

CLIP'in kodlayıcısı dondurulmuş; yalnızca bu başlıklar eğitilir. İki seçenek var:
- lojistik regresyon: doğrusal bir sınır (literatürde "linear probe"; Ojha vd., 2023);
- MLP: tek gizli katmanlı küçük bir sinir ağı, doğrusal olmayan bir sınır.
İkisi de önce öznitelikleri ölçekler. Sınıf dengesizliğine karşı lojistik regresyonda sınıf
ağırlıkları, MLP'de (scikit-learn'de sınıf ağırlığı seçeneği olmadığı için) örnek ağırlıkları
kullanılır; ikisi de az olan sınıfa aynı oranda fazla ağırlık verir.

Birleştirme ve eşik için başlığın olasılığı yerine logit'i kullanılır (`ham_skor_hesapla`):
MLP çok emin olduğunda olasılık float32'de tam 1,0'a yuvarlanıyor ve videolar sıralanamıyor.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from deepfake_tespit.ayar import ETIKET_SAHTE, TOHUM

BASLIK_ADLARI = ("lojistik_regresyon", "mlp")
# MLP'nin gizli katmanlarında kullanılabilen aktivasyonlar (scikit-learn'deki adlarıyla).
AKTIVASYONLAR = {
    "identity": lambda degerler: degerler,
    "relu": lambda degerler: np.maximum(degerler, 0),
    "tanh": np.tanh,
    "logistic": lambda degerler: 1 / (1 + np.exp(-degerler)),
}


# Adı verilen başlığı ayar dosyasındaki parametrelerle, ölçekleyiciyle birlikte kurar.
def baslik_olustur(ad, parametreler):
    if ad == "lojistik_regresyon":
        model = LogisticRegression(class_weight="balanced", random_state=TOHUM, **parametreler)
    elif ad == "mlp":
        parametreler = dict(parametreler)
        # YAML listeyi liste olarak okur; scikit-learn katman boyutlarını demet bekliyor.
        parametreler["hidden_layer_sizes"] = tuple(parametreler["hidden_layer_sizes"])
        model = MLPClassifier(random_state=TOHUM, **parametreler)
    else:
        raise ValueError("Bilinmeyen başlık adı: " + str(ad) + ". Seçenekler: "
                         + str(BASLIK_ADLARI))
    return Pipeline([("olcekleyici", StandardScaler()), ("model", model)])


# Başlığı eğitir. MLP'ye sınıfları dengeleyen örnek ağırlıkları verilir; lojistik regresyon
# dengeyi kendi sınıf ağırlıklarıyla sağlıyor.
def baslik_egit(baslik, oznitelikler, etiketler):
    etiketler = np.asarray(etiketler)
    if isinstance(baslik.named_steps["model"], MLPClassifier):
        agirliklar = compute_sample_weight("balanced", etiketler)
        return baslik.fit(oznitelikler, etiketler, model__sample_weight=agirliklar)
    return baslik.fit(oznitelikler, etiketler)


# (video, kare, boyut) öznitelikleri kare başına satırlara açar; her kareye videonun etiketini
# verir. float16 olarak saklanan öznitelikler float32'ye çevrilir.
def karelere_ac(oznitelikler, etiketler):
    video_sayisi, kare_sayisi, boyut = oznitelikler.shape
    return (oznitelikler.reshape(video_sayisi * kare_sayisi, boyut).astype(np.float32),
            np.repeat(np.asarray(etiketler), kare_sayisi))


# Başlığın P(sahte) yerine onun logit'ini (log(p / (1 - p))) float64'te hesaplar. Olasılık 1'e
# çok yaklaşınca float32'de tam 1,0'a yuvarlanıyor ve videolar birbirinden ayrılamıyor; logit bu
# sıralamayı koruyor (PLAN.md 5.5e). Sonucun sigmoid'i skor_hesapla'nın verdiği olasılıktır.
def ham_skor_hesapla(baslik, oznitelikler):
    degerler = baslik.named_steps["olcekleyici"].transform(
        np.asarray(oznitelikler, dtype=np.float64))
    model = baslik.named_steps["model"]
    if isinstance(model, LogisticRegression):
        logit = model.decision_function(degerler)
    elif isinstance(model, MLPClassifier):
        # scikit-learn'ün ileri yayılımı, son katmandaki sigmoid'den önce durdurularak.
        son_katman = len(model.coefs_) - 1
        for katman, (agirlik, sabit) in enumerate(zip(model.coefs_, model.intercepts_)):
            degerler = degerler @ agirlik.astype(np.float64) + sabit.astype(np.float64)
            if katman < son_katman:
                degerler = AKTIVASYONLAR[model.activation](degerler)
        logit = degerler[:, 0]
    else:
        raise ValueError("Logit yalnızca lojistik regresyon ve MLP başlıkları için hesaplanır.")
    # İki sınıflı modellerde pozitif değer ikinci sınıfı (classes_[1]) gösterir.
    if list(model.classes_).index(ETIKET_SAHTE) == 0:
        logit = -logit
    return np.asarray(logit, dtype=np.float64)
