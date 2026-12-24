"""Yüz kırpıntılarında kare başına sahte skoru veren EfficientNet-B0 (Faz 5.7).

Deepfake tespitinde yaygın yaklaşım: ImageNet'te önceden eğitilmiş bir evrişimli ağın bütün
katmanları yüz kırpıntılarıyla baştan sona eğitilir (Rössler vd., 2019; Tan ve Le, 2019). CLIP'in
dondurulmuş temsiliyle karşılaştırmak için kullanılır: kendi veri setinde iyi, başka veride düşüyor
mu (PLAN.md 5.7). Model ve ağırlıklar timm kütüphanesinden.
"""

import timm
import torch
from timm.data import resolve_data_config
from torch import nn


# Bir timm omurgası ve tek çıkışlı sınıflandırıcı; çıkış logit (sahte yönünde pozitif).
class KareSiniflandirici(nn.Module):

    # ad: timm model adı; onceden_egitilmis: ImageNet ağırlıkları indirilsin mi (testlerde
    # hayır).
    def __init__(self, ad="efficientnet_b0", onceden_egitilmis=True):
        super().__init__()
        self.omurga = timm.create_model(ad, pretrained=onceden_egitilmis, num_classes=1)

    # (N, 3, yükseklik, genişlik) normalize edilmiş kareler -> (N,) logit.
    def forward(self, kareler):
        return self.omurga(kareler).squeeze(1)


# Modelin beklediği normalizasyonun ortalamasını ve sapmasını (3,) tensör olarak döndürür
# (EfficientNet'te ImageNet değerleri).
def normalizasyon(model):
    ayarlar = resolve_data_config({}, model=model.omurga)
    return (torch.tensor(ayarlar["mean"], dtype=torch.float32),
            torch.tensor(ayarlar["std"], dtype=torch.float32))
