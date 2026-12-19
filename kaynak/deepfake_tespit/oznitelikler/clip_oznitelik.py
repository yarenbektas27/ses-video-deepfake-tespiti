"""CLIP'in görüntü kodlayıcısıyla video karelerinden öznitelik vektörleri çıkarır (Faz 5.2).

CLIP, yüz milyonlarca görüntü-metin çiftiyle önceden eğitilmiş bir modeldir; görüntü kodlayıcısının
çıktısı, görüntünün içeriğini ve dokusunu özetleyen bir vektördür. Kodlayıcı dondurulur (eğitilmez);
üstündeki küçük sınıflandırıcılar bu vektörlerle eğitilir (Ojha vd., 2023). Ses tarafındaki XLS-R
kararıyla aynı fikir.

Yalnızca görüntü kodlayıcısı kullanılır; modelin metin kısmı yüklendikten sonra atılır.
"""

import numpy as np
import open_clip
import torch

# Kare piksellerinin 0–1 aralığına çevrilmesi için bölen
PIKSEL_ARALIGI = 255.0


# CLIP'in görüntü kodlayıcısını yükler. agirliklar None ise rastgele ağırlıklı kurulur (testler
# için). GPU'da yarım hassasiyet (fp16) kullanılır; open_clip katman normalizasyonlarını uygun
# şekilde ayarlıyor. Kodlayıcıyı ve normalizasyon için ortalama ile sapmayı (1, 3, 1, 1) tensör
# olarak, kodlayıcının cihazında ve veri tipinde döndürür.
def clip_yukle(model_adi, agirliklar, cihaz):
    hassasiyet = "fp16" if torch.device(cihaz).type == "cuda" else "fp32"
    model = open_clip.create_model(model_adi, pretrained=agirliklar, precision=hassasiyet,
                                   device=cihaz)
    kodlayici = model.visual.eval()
    veri_tipi = next(kodlayici.parameters()).dtype
    ortalama = torch.tensor(kodlayici.image_mean, device=cihaz, dtype=veri_tipi).view(1, 3, 1, 1)
    sapma = torch.tensor(kodlayici.image_std, device=cihaz, dtype=veri_tipi).view(1, 3, 1, 1)
    return kodlayici, ortalama, sapma


# uint8 kareleri (N, yükseklik, genişlik, 3) RGB, numpy dizisi ya da tensör olarak alır;
# kodlayıcının beklediği normalize edilmiş (N, 3, yükseklik, genişlik) tensöre çevirir. Kareler
# zaten 224×224 olduğu için yeniden boyutlandırma yok; işlem ortalamanın cihazında ve veri
# tipinde yapılır. Kareler cihaza uint8 olarak taşınır (dört kat daha az veri).
def kareleri_hazirla(kareler, ortalama, sapma):
    if not torch.is_tensor(kareler):
        kareler = torch.from_numpy(np.ascontiguousarray(kareler))
    tensor = kareler.to(ortalama.device, non_blocking=True)
    tensor = tensor.permute(0, 3, 1, 2).to(ortalama.dtype) / PIKSEL_ARALIGI
    return (tensor - ortalama) / sapma


# Kareleri batch'ler hâlinde kodlayıcıdan geçirir; (N, öznitelik boyutu) float16 dizi döndürür.
@torch.no_grad()
def clip_oznitelikleri(kodlayici, kareler, ortalama, sapma, batch):
    ciktilar = []
    for bas in range(0, len(kareler), batch):
        girdi = kareleri_hazirla(kareler[bas:bas + batch], ortalama, sapma)
        ciktilar.append(kodlayici(girdi).float().cpu().numpy())
    return np.concatenate(ciktilar).astype(np.float16)
