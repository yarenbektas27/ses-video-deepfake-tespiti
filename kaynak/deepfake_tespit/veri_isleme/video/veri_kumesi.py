"""Kare ve yüz şeritlerini PyTorch'un DataLoader'ı ile paralel okumak için veri kümesi.

Şeritler diskten okunurken GPU boşta beklemesin diye okuma ayrı işlemlerde yapılır. Windows'ta
DataLoader işçileri yeni bir Python işlemi olarak açıldığı için sınıf bir modülde durmalı.
"""

import torch
from torch.utils.data import Dataset

from deepfake_tespit.veri_isleme.video.bozulmalar import kareleri_boz
from deepfake_tespit.veri_isleme.video.kareler import kose_maskele, seridi_oku
from deepfake_tespit.veri_isleme.video.sbi import kareleri_harmanla


# Verilen şerit dosyalarını sırayla okur; her eleman (kare sayısı, boyut, boyut, 3) uint8 RGB
# tensör. sbi verilirse (şerit başına bir parametre sözlüğü) yüz kareleri önce kendi kopyalarıyla
# harmanlanır (PLAN.md 5.3); bozulmalar verilirse kareler sonra bozulur (PLAN.md 5.2). maske
# 0'dan büyükse karelerin sağ alt köşesi o kadar piksel maskelenir (KARARLAR.md 22); maske
# bozulmadan sonra uygulanır, böylece köşe her zaman tam siyah kalır.
class SeritVeriKumesi(Dataset):

    # Şerit yollarını, kare boyutunu, maske kenarını ve (varsa) SBI ve bozulma parametrelerini
    # saklar.
    def __init__(self, yollar, boyut, maske=0, bozulmalar=None, sbi=None):
        self.yollar = list(yollar)
        self.boyut = boyut
        self.maske = maske
        self.bozulmalar = None if bozulmalar is None else list(bozulmalar)
        self.sbi = None if sbi is None else list(sbi)
        for parametreler in [self.bozulmalar, self.sbi]:
            if parametreler is not None and len(parametreler) != len(self.yollar):
                raise ValueError("Her şerit için bir parametre sözlüğü olmalı.")

    # Veri kümesindeki şerit sayısı.
    def __len__(self):
        return len(self.yollar)

    # indeks'inci şeridi okur, gerekirse harmanlar, bozar ve maskeler, tensör olarak döndürür.
    def __getitem__(self, indeks):
        kareler = seridi_oku(self.yollar[indeks], self.boyut)
        if self.sbi is not None:
            kareler = kareleri_harmanla(kareler, self.sbi[indeks])
        if self.bozulmalar is not None:
            kareler = kareleri_boz(kareler, self.bozulmalar[indeks])
        return torch.from_numpy(kose_maskele(kareler, self.maske))


# Şeritlerin karelerini tek tek veren veri kümesi (kare başına sınıflandırıcıları eğitmek için,
# PLAN.md 5.7). i. eleman, i // kare_sayisi. şeridin i % kare_sayisi. karesi: normalize edilmiş
# (3, boyut, boyut) float32 tensör ve etiket (float32). cevir True ise kare %50 olasılıkla yatay
# çevrilir (eğitimde); rastgelelik torch'un üretecinden, DataLoader işçilerinde de tekrarlanabilir.
class KareVeriKumesi(Dataset):

    # yollar ve etiketler aynı sırada; ortalama ve sapma (3,) tensör (0–1 ölçeğinde).
    def __init__(self, yollar, etiketler, boyut, ortalama, sapma, kare_sayisi, cevir=False):
        self.yollar = list(yollar)
        self.etiketler = [float(etiket) for etiket in etiketler]
        if len(self.yollar) != len(self.etiketler):
            raise ValueError("Her şerit için bir etiket olmalı.")
        self.boyut = boyut
        self.ortalama = ortalama.view(3, 1, 1)
        self.sapma = sapma.view(3, 1, 1)
        self.kare_sayisi = kare_sayisi
        self.cevir = cevir

    # Veri kümesindeki kare sayısı (şerit sayısı x şerit başına kare).
    def __len__(self):
        return len(self.yollar) * self.kare_sayisi

    # Karelerin etiketleri, veri kümesindeki sırayla (kayıp fonksiyonunun sınıf oranı için).
    def kare_etiketleri(self):
        return [etiket for etiket in self.etiketler for _ in range(self.kare_sayisi)]

    # indeks'inci kareyi okur, gerekirse çevirir, normalize eder.
    def __getitem__(self, indeks):
        serit, sira = divmod(indeks, self.kare_sayisi)
        kare = torch.from_numpy(seridi_oku(self.yollar[serit], self.boyut)[sira].copy())
        if self.cevir and torch.rand(1).item() < 0.5:
            kare = kare.flip(1)
        tensor = kare.permute(2, 0, 1).float() / 255.0
        return (tensor - self.ortalama) / self.sapma, torch.tensor(self.etiketler[serit])
