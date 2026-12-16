"""Önceden eğitilmiş XLS-R modelinden ses temsilleri çıkarır (Faz 3B).

XLS-R dondurulmuş olarak kullanılır. Her pencere modelden geçirilir; 25 katman çıkışının
(evrişim çıkışı + 24 transformer katmanı) her biri zaman boyunca ortalanır ve katman gruplarının
ortalaması alınır. Bir pencerenin temsili (grup sayısı, 1024) boyutundadır.
"""

import numpy as np
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model


# XLS-R'ı ve girdiyi hazırlayan özellik çıkarıcıyı yükler. GPU'da yarım hassasiyet (float16)
# kullanılır; model yalnızca çıkarım yapacağı için değerlendirme kipine alınır.
def xlsr_yukle(model_adi, cihaz):
    veri_tipi = torch.float16 if cihaz.type == "cuda" else torch.float32
    ozellik_cikarici = AutoFeatureExtractor.from_pretrained(model_adi)
    model = Wav2Vec2Model.from_pretrained(model_adi).to(cihaz, dtype=veri_tipi).eval()
    return ozellik_cikarici, model


# Dalgaları modelin beklediği girdiye çevirip bütün katmanların çıkışlarını döndürür.
# Özellik çıkarıcı her dalgayı ayrı ayrı sıfır ortalama ve birim varyansa getirir (XLS-R böyle
# eğitilmiş). Pencerelerin hepsi aynı uzunlukta olduğu için dolgu gerekmiyor.
@torch.no_grad()
def katman_ciktilarini_al(model, ozellik_cikarici, dalgalar, ornekleme_hizi):
    girdi = ozellik_cikarici(list(dalgalar), sampling_rate=ornekleme_hizi, return_tensors="pt")
    girdi_degerleri = girdi.input_values.to(model.device, dtype=model.dtype)
    return model(girdi_degerleri, output_hidden_states=True).hidden_states


# Katman çıkışlarını zaman boyunca ortalar, sonra her grubun katmanlarının ortalamasını alır.
# katman_ciktilari: her biri (pencere, zaman, öznitelik) olan tensörler; gruplar: {ad: [ilk, son]},
# iki uç dahil. Dönen tensör (pencere, grup sayısı, öznitelik); gruplar sözlükteki sırayla.
# Ortalamalar float32'de alınır; float16'da yüzlerce sayının toplamı hassasiyet kaybettirir.
def katman_gruplarini_ortala(katman_ciktilari, gruplar):
    zaman_ortalamalari = torch.stack([cikti.float().mean(dim=1) for cikti in katman_ciktilari],
                                     dim=1)
    return torch.stack([zaman_ortalamalari[:, ilk:son + 1].mean(dim=1)
                        for ilk, son in gruplar.values()], dim=1)


# Pencereleri batch batch modelden geçirip temsillerini (pencere, grup sayısı, öznitelik)
# boyutunda float16 numpy dizisi olarak döndürür. pencereler: (pencere, kesit uzunluğu).
def temsil_cikar(model, ozellik_cikarici, pencereler, ornekleme_hizi, gruplar, batch):
    parcalar = []
    for baslangic in range(0, len(pencereler), batch):
        katman_ciktilari = katman_ciktilarini_al(model, ozellik_cikarici,
                                                 pencereler[baslangic:baslangic + batch],
                                                 ornekleme_hizi)
        temsiller = katman_gruplarini_ortala(katman_ciktilari, gruplar)
        parcalar.append(temsiller.cpu().numpy().astype(np.float16))
    return np.concatenate(parcalar)


# Pencere temsillerini kayıtlara göre ortalar. pencere_sayilari: her kaydın kaç penceresi olduğu,
# pencerelerin sırasıyla. Dönen dizi (kayıt, grup sayısı, öznitelik), float16.
def kayit_ortalamasi(pencere_temsilleri, pencere_sayilari):
    baslangiclar = np.concatenate([[0], np.cumsum(pencere_sayilari)[:-1]])
    toplamlar = np.add.reduceat(pencere_temsilleri.astype(np.float32), baslangiclar, axis=0)
    return (toplamlar / np.asarray(pencere_sayilari)[:, np.newaxis, np.newaxis]).astype(np.float16)
