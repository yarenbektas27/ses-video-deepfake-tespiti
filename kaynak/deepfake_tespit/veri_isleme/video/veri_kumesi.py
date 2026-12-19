"""Kare ve yüz şeritlerini PyTorch'un DataLoader'ı ile paralel okumak için veri kümesi.

Şeritler diskten okunurken GPU boşta beklemesin diye okuma ayrı işlemlerde yapılır. Windows'ta
DataLoader işçileri yeni bir Python işlemi olarak açıldığı için sınıf bir modülde durmalı.
"""

import torch
from torch.utils.data import Dataset

from deepfake_tespit.veri_isleme.video.bozulmalar import kareleri_boz
from deepfake_tespit.veri_isleme.video.kareler import kose_maskele, seridi_oku


# Verilen şerit dosyalarını sırayla okur; her eleman (kare sayısı, boyut, boyut, 3) uint8 RGB
# tensör. bozulmalar verilirse (şerit başına bir parametre sözlüğü) kareler önce bozulur
# (PLAN.md 5.2). maske 0'dan büyükse karelerin sağ alt köşesi o kadar piksel maskelenir
# (KARARLAR.md 22); maske bozulmadan sonra uygulanır, böylece köşe her zaman tam siyah kalır.
class SeritVeriKumesi(Dataset):

    # Şerit yollarını, kare boyutunu, maske kenarını ve (varsa) bozulma parametrelerini saklar.
    def __init__(self, yollar, boyut, maske=0, bozulmalar=None):
        self.yollar = list(yollar)
        self.boyut = boyut
        self.maske = maske
        self.bozulmalar = None if bozulmalar is None else list(bozulmalar)
        if self.bozulmalar is not None and len(self.bozulmalar) != len(self.yollar):
            raise ValueError("Her şerit için bir bozulma parametresi olmalı.")

    # Veri kümesindeki şerit sayısı.
    def __len__(self):
        return len(self.yollar)

    # indeks'inci şeridi okur, gerekirse bozar ve maskeler, tensör olarak döndürür.
    def __getitem__(self, indeks):
        kareler = seridi_oku(self.yollar[indeks], self.boyut)
        if self.bozulmalar is not None:
            kareler = kareleri_boz(kareler, self.bozulmalar[indeks])
        return torch.from_numpy(kose_maskele(kareler, self.maske))
