"""Deneylerin tekrarlanabilir olması için rastgele sayı üreteçlerinin tohumunu sabitler."""

import random

import numpy as np
import torch

from deepfake_tespit.ayar import TOHUM


# Python, NumPy ve PyTorch'un (GPU dahil) rastgele sayı üreteçlerini aynı tohumla başlatır.
# Böylece aynı ayarlarla yapılan iki eğitim aynı başlangıç ağırlıklarıyla başlar.
def tohum_sabitle(tohum=TOHUM):
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
