"""Birden fazla test dosyasının kullandığı ortak test hazırlıkları (pytest bunu kendisi bulur).

Gerçek XLS-R testlerde indirilmiyor; aynı yapıda (24 katman, katman normalizasyonu önde) ama çok
küçük ve rastgele ağırlıklı bir model geçici klasöre kaydedilip oradan yükleniyor.
"""

import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

# XLS-R ile aynı katman sayısı; gizli boyut ise testler hızlı olsun diye çok küçük.
KATMAN_SAYISI = 24
GIZLI_BOYUT = 16


# Küçük XLS-R'ı bir kez kurup kaydeder ve klasörünün yolunu döndürür; bütün test oturumu aynı
# klasörü kullanır.
@pytest.fixture(scope="session")
def minik_xlsr_klasoru(tmp_path_factory):
    klasor = str(tmp_path_factory.mktemp("minik_xlsr"))
    torch.manual_seed(0)
    model_ayarlari = Wav2Vec2Config(hidden_size=GIZLI_BOYUT,
                                    num_hidden_layers=KATMAN_SAYISI,
                                    num_attention_heads=2, intermediate_size=32,
                                    conv_dim=(16,) * 7, feat_extract_norm="layer",
                                    do_stable_layer_norm=True, num_conv_pos_embeddings=16)
    Wav2Vec2Model(model_ayarlari).save_pretrained(klasor)
    Wav2Vec2FeatureExtractor(do_normalize=True, return_attention_mask=True).save_pretrained(klasor)
    return klasor
