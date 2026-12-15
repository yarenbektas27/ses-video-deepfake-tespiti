"""Ses tablosundaki kayıtları ön işleyip PyTorch'a (dalga, etiket) çiftleri olarak verir."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, get_worker_info

from deepfake_tespit.ayar import ARA_VERI_KLASORU, TOHUM, VERI_KOKU
from deepfake_tespit.veri_isleme.ses.bozulmalar import rastgele_boz
from deepfake_tespit.veri_isleme.ses.on_isleme import on_isle, on_isle_pencereli

TABLO_KLASORU = ARA_VERI_KLASORU / "ses"


# Bir veri setinin tablosunu okur; bölüm verilirse yalnızca o bölümün satırlarını döndürür.
def tablo_oku(veri_seti, bolum=None, tablo_klasoru=TABLO_KLASORU):
    tablo_yolu = tablo_klasoru / (veri_seti + "_tablo.csv")
    if not tablo_yolu.exists():
        raise FileNotFoundError("Tablo bulunamadı: " + str(tablo_yolu)
                                + ". Önce araclar/ses_hazirla.py çalıştırılmalı.")
    tablo = pd.read_csv(tablo_yolu)
    if bolum is not None:
        tablo = tablo[tablo["bolum"] == bolum].reset_index(drop=True)
    return tablo


# Tablodaki her kaydı istendiği anda diskten okuyup ön işler. Spektrogramlar diske yazılmıyor,
# çünkü yalnızca train için bile birkaç GB yer tutardı; spektrogramı model kendisi hesaplıyor.
class SesVeriKumesi(Dataset):

    # tablo: tablo_oku'nun döndürdüğü tablo; on_isleme_ayarlari: ses_veri.yaml'daki "on_isleme".
    # egitim_mi True ise uzun kayıtlardan her seferinde rastgele bir dilim kesilir; bozulma
    # ayarları verilip açıksa kayıtlara gürültü, yankı ve bant sınırlaması eklenir.
    def __init__(self, tablo, on_isleme_ayarlari, egitim_mi=False, veri_koku=VERI_KOKU,
                 bozulma_ayarlari=None):
        self.yollar = [veri_koku / yol for yol in tablo["yol"]]
        self.etiketler = tablo["etiket"].to_numpy()
        self.on_isleme_ayarlari = on_isleme_ayarlari
        self.egitim_mi = egitim_mi
        self.bozulma_acik_mi = (egitim_mi and bozulma_ayarlari is not None
                                and bozulma_ayarlari["acik"])
        self.bozulma_ayarlari = bozulma_ayarlari
        self.uretec = None

    # Veri kümesindeki kayıt sayısını döndürür.
    def __len__(self):
        return len(self.yollar)

    # Rastgele kesim için üreteci ilk kullanımda oluşturur. Veriyi paralel okuyan her işçinin
    # kendi tohumu olduğu için işçiler aynı dilimleri kesmez.
    def uretec_al(self):
        if self.uretec is None:
            bilgi = get_worker_info()
            tohum = TOHUM if bilgi is None else bilgi.seed
            self.uretec = np.random.default_rng(tohum)
        return self.uretec

    # Bir kaydı ön işleyip (dalga, etiket) olarak döndürür. Etiket, kayıp fonksiyonu
    # ondalıklı sayı beklediği için float.
    def __getitem__(self, indeks):
        uretec = self.uretec_al() if self.egitim_mi else None
        dalga = on_isle(self.yollar[indeks], self.on_isleme_ayarlari,
                        egitim_mi=self.egitim_mi, uretec=uretec)
        if self.bozulma_acik_mi:
            dalga = rastgele_boz(dalga, self.on_isleme_ayarlari["ornekleme_hizi"],
                                 self.bozulma_ayarlari, uretec)
        etiket = torch.tensor(self.etiketler[indeks], dtype=torch.float32)
        return torch.from_numpy(dalga), etiket


# Her kaydı kaydın tamamını kapsayan 4 saniyelik pencerelere bölüp (pencereler, etiket) olarak
# verir. Pencere sayısı kayıttan kayda değiştiği için batch boyutu 1 kullanılmalı.
class PencereliSesVeriKumesi(Dataset):

    # pencere_adimi_sn: art arda iki pencerenin başlangıçları arasındaki süre (saniye).
    def __init__(self, tablo, on_isleme_ayarlari, pencere_adimi_sn, veri_koku=VERI_KOKU):
        self.yollar = [veri_koku / yol for yol in tablo["yol"]]
        self.etiketler = tablo["etiket"].to_numpy()
        self.on_isleme_ayarlari = on_isleme_ayarlari
        self.pencere_adimi_sn = pencere_adimi_sn

    # Veri kümesindeki kayıt sayısını döndürür.
    def __len__(self):
        return len(self.yollar)

    # Bir kaydın bütün pencerelerini (pencere sayısı, kesit uzunluğu) ve etiketini döndürür.
    def __getitem__(self, indeks):
        pencereler = on_isle_pencereli(self.yollar[indeks], self.on_isleme_ayarlari,
                                       self.pencere_adimi_sn)
        etiket = torch.tensor(self.etiketler[indeks], dtype=torch.float32)
        return torch.from_numpy(pencereler), etiket
