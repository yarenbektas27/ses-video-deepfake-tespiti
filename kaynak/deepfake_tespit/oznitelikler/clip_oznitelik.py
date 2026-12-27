"""CLIP'in görüntü kodlayıcısıyla video karelerinden öznitelik vektörleri çıkarır (Faz 5.2).

CLIP, yüz milyonlarca görüntü-metin çiftiyle önceden eğitilmiş bir modeldir; görüntü kodlayıcısının
çıktısı, görüntünün içeriğini ve dokusunu özetleyen bir vektördür. Kodlayıcı dondurulur (eğitilmez);
üstündeki küçük sınıflandırıcılar bu vektörlerle eğitilir (Ojha vd., 2023). Ses tarafındaki XLS-R
kararıyla aynı fikir.

Yalnızca görüntü kodlayıcısı kullanılır; modelin metin kısmı yüklendikten sonra atılır.

Ara katmanlar (PLAN.md 5.8c): kodlayıcının son çıktısı daha çok içeriği ve anlamı kodluyor; ara
blokların çıktıları düşük düzeyli bilgiyi de taşıyor (Koutlis ve Papadopoulos, 2024). Her bloğun
CLS çıktısı normalize edilip blok gruplarının ortalaması alınır (ses tarafındaki katman grupları
gibi, KARARLAR.md 20).
"""

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

# Kare piksellerinin 0–1 aralığına çevrilmesi için bölen
PIKSEL_ARALIGI = 255.0
# Son çıktının ve ara katman gruplarının öznitelik klasörlerinin adları
# (veri/islenmis/video/<ad>/<kare|yuz>/)
SON_CIKTI_KLASORU = "clip"
ARA_KLASOR_ON_EKI = "clip_ara_"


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


# Blok gruplarının tanımını denetler: her grup [ilk blok, son blok] (1'den başlayan, iki uç dahil)
# ve bloklar kodlayıcının blok sayısını aşmamalı.
def gruplari_denetle(gruplar, blok_sayisi):
    for ad, (ilk, son) in gruplar.items():
        if not 1 <= ilk <= son <= blok_sayisi:
            raise ValueError("Geçersiz blok grubu " + str(ad) + ": " + str([ilk, son])
                             + ". Bloklar 1 ile " + str(blok_sayisi) + " arasında olmalı.")


# Kodlayıcının ileri yayılımını adım adım yapar (gömme, bloklar, havuzlama, izdüşüm). Her bloktan
# sonraki CLS çıktısını (blok sayısı, N, genişlik) ve kodlayıcının son çıktısını (N, boyut)
# döndürür; son çıktı kodlayici(girdi) ile aynıdır (testli).
def blok_ciktilari(kodlayici, girdi):
    tokenler = kodlayici._embeds(girdi)
    cls_ciktilari = []
    for blok in kodlayici.transformer.resblocks:
        tokenler = blok(tokenler)
        cls_ciktilari.append(tokenler[:, 0])
    havuzlanan, _ = kodlayici._pool(tokenler)
    if kodlayici.proj is not None:
        havuzlanan = havuzlanan @ kodlayici.proj
    return torch.stack(cls_ciktilari), havuzlanan


# Blokların CLS çıktılarını gruplara göre ortalar; {grup adı: (N, genişlik)} float32 döndürür.
# Her bloğun çıktısı önce kendi içinde normalize edilir (öğrenilen ölçek ve kayma olmadan katman
# normalizasyonu): bloklar arasında ölçek farkı var, son bloklar ortalamaya baskın çıkmasın diye.
def grup_ortalamalari(cls_ciktilari, gruplar):
    normalize = F.layer_norm(cls_ciktilari.float(), cls_ciktilari.shape[-1:])
    return {ad: normalize[ilk - 1:son].mean(dim=0) for ad, (ilk, son) in gruplar.items()}


# Kareleri batch'ler hâlinde kodlayıcıdan geçirir ve blok gruplarının ortalamalarını hesaplar;
# {grup adı: (N, genişlik)} float16 diziler döndürür.
@torch.no_grad()
def clip_ara_oznitelikleri(kodlayici, kareler, ortalama, sapma, batch, gruplar):
    gruplari_denetle(gruplar, len(kodlayici.transformer.resblocks))
    ciktilar = {ad: [] for ad in gruplar}
    for bas in range(0, len(kareler), batch):
        girdi = kareleri_hazirla(kareler[bas:bas + batch], ortalama, sapma)
        cls_ciktilari, _ = blok_ciktilari(kodlayici, girdi)
        for ad, deger in grup_ortalamalari(cls_ciktilari, gruplar).items():
            ciktilar[ad].append(deger.cpu().numpy())
    return {ad: np.concatenate(parcalar).astype(np.float16) for ad, parcalar in ciktilar.items()}
