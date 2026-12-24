"""Önceden eğitilmiş XLS-R modelinden ses temsilleri çıkarır (Faz 3B).

XLS-R dondurulmuş olarak kullanılır. Her pencere modelden geçirilir; 25 katman çıkışının
(evrişim çıkışı + 24 transformer katmanı) her biri zaman boyunca ortalanır ve katman gruplarının
ortalaması alınır. Bir pencerenin temsili (grup sayısı, 1024) boyutundadır.
"""

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from deepfake_tespit.mimariler.klasik import skor_hesapla


# Temsiller çıkarılırken kullanılan katman gruplarının adlarını, temsil dizisindeki sırasıyla
# döndürür. Sıra, ssl_oznitelik_cikar.py'nin klasördeki ayarlar.yaml'a yazdığı sıradır
# (sort_keys=False ile yazılıyor); dosya elle düzenlenip anahtarlar sıralanırsa gruplar karışır.
def grup_adlari(temsil_klasoru):
    with open(temsil_klasoru / "ayarlar.yaml", encoding="utf-8") as dosya:
        return list(yaml.safe_load(dosya)["temsil"]["katman_gruplari"])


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


# Bir temsil parçasındaki kayıtların klasik modelle skorlarını, verilen dosya kimliklerinin
# sırasıyla döndürür. Kayıtlar parçanın kimlik listesiyle eşleştirilir (satır sırasına
# güvenilmez); temsilin yalnızca grup adlı katman grubu okunur.
def parca_skorlari(model, temsil_klasoru, parca, grup, dosya_kimlikleri):
    grup_sirasi = grup_adlari(temsil_klasoru).index(grup)
    temsiller = np.load(temsil_klasoru / (parca + "_X.npy"), mmap_mode="r")
    kimlikler = np.load(temsil_klasoru / (parca + "_dosya_id.npy"))
    satirlar = pd.Series(np.arange(len(kimlikler)), index=kimlikler)
    aranan = pd.Series(list(dosya_kimlikleri)).astype(str)
    eksik = set(aranan) - set(satirlar.index)
    if eksik:
        raise KeyError(parca + " temsillerinde " + str(len(eksik)) + " kayıt yok, örneğin: "
                       + str(sorted(eksik)[:3]))
    secilen = satirlar.loc[aranan].to_numpy()
    return skor_hesapla(model, np.asarray(temsiller[secilen, grup_sirasi], dtype=np.float32))
