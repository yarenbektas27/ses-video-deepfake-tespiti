"""Kare ve yüz şeritlerini PyTorch'un DataLoader'ı ile paralel okumak için veri kümesi.

Şeritler diskten okunurken GPU boşta beklemesin diye okuma ayrı işlemlerde yapılır. Windows'ta
DataLoader işçileri yeni bir Python işlemi olarak açıldığı için sınıf bir modülde durmalı.
"""

import torch
from torch.utils.data import Dataset

from deepfake_tespit.veri_isleme.video.kareler import kose_maskele, seridi_oku


# Verilen şerit dosyalarını sırayla okur; her eleman (kare sayısı, boyut, boyut, 3) uint8 RGB
# tensör. maske 0'dan büyükse karelerin sağ alt köşesi o kadar piksel maskelenir (KARARLAR.md 22).
class SeritVeriKumesi(Dataset):

    # Şerit yollarını, kare boyutunu ve maske kenarını saklar.
    def __init__(self, yollar, boyut, maske=0):
        self.yollar = list(yollar)
        self.boyut = boyut
        self.maske = maske

    # Veri kümesindeki şerit sayısı.
    def __len__(self):
        return len(self.yollar)

    # indeks'inci şeridi okur, gerekirse maskeler ve tensör olarak döndürür.
    def __getitem__(self, indeks):
        kareler = seridi_oku(self.yollar[indeks], self.boyut)
        return torch.from_numpy(kose_maskele(kareler, self.maske))
