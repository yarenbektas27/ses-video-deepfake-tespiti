"""CLIP öznitelikleri üzerindeki küçük sınıflandırıcılar (başlıklar, PLAN.md 5.4).

CLIP'in kodlayıcısı dondurulmuş; yalnızca bu başlıklar eğitilir. İki seçenek var:
- lojistik regresyon: doğrusal bir sınır (literatürde "linear probe"; Ojha vd., 2023);
- MLP: tek gizli katmanlı küçük bir sinir ağı, doğrusal olmayan bir sınır.
İkisi de önce öznitelikleri ölçekler. Sınıf dengesizliğine karşı lojistik regresyonda sınıf
ağırlıkları, MLP'de (scikit-learn'de sınıf ağırlığı seçeneği olmadığı için) örnek ağırlıkları
kullanılır; ikisi de az olan sınıfa aynı oranda fazla ağırlık verir.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from deepfake_tespit.ayar import TOHUM

BASLIK_ADLARI = ("lojistik_regresyon", "mlp")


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
