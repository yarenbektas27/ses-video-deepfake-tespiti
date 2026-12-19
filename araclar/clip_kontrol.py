"""CLIP'in görüntü kodlayıcısının indirilip GPU'da çalıştığını birkaç kare şeridiyle dener.

Modeli indirir (ilk çalıştırmada ~600 MB), birkaç Celeb-DF videosunun kare şeridini okur ve
sağ alt köşeyi maskeler (KARARLAR.md 22). Sonra:
- GPU'daki yarım hassasiyetli (fp16) çıktıyı işlemcideki tam hassasiyetli (fp32) çıktıyla
  karşılaştırır (kosinüs benzerliği);
- farklı batch büyüklüklerinde kare başına süreyi ve en yüksek GPU belleğini ölçer.
Asıl çıkarım araclar/clip_oznitelik_cikar.py'de olacak; bu script ortamın hazır olduğunu ve
hangi batch büyüklüğünün kullanılacağını gösterir.

Kullanım (proje kökünden):
    python araclar/clip_kontrol.py
"""

import time

import numpy as np
import pandas as pd
import torch

from deepfake_tespit.ayar import ARA_VERI_KLASORU, ISLENMIS_VERI_KLASORU, ayar_yukle
from deepfake_tespit.oznitelikler.clip_oznitelik import clip_oznitelikleri, clip_yukle
from deepfake_tespit.veri_isleme.video.kareler import kose_maskele, seridi_oku

KARE_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "kareler"
# Denemede kullanılan video sayısı (her biri 16 kare)
ORNEK_VIDEO = 8
# fp16 ve fp32 karşılaştırmasında kullanılan kare sayısı (işlemcide yavaş olduğu için az)
KARSILASTIRMA_KARESI = 16
DENENEN_BATCHLER = [16, 32, 64, 128]
# Her batch büyüklüğünde bütün kareler bu kadar kez işlenir; ilk geçiş ısınma sayılmaz.
TEKRAR = 3
BAYT_MB = 1024 ** 2


# Kare bilgileri tablosundaki ilk birkaç tamam Celeb-DF videosunun karelerini maskeli olarak
# okur; (video sayısı × kare sayısı, boyut, boyut, 3) dizi döndürür.
def ornek_kareler(boyut, maske):
    bilgiler = pd.read_csv(ARA_VERI_KLASORU / "video" / "kare_bilgileri.csv")
    secilenler = bilgiler[(bilgiler["veri_seti"] == "celebdf_v2")
                          & (bilgiler["durum"] == "tamam")].head(ORNEK_VIDEO)
    seritler = [kose_maskele(seridi_oku(KARE_KLASORU / "celebdf_v2" / (dosya_id + ".jpg"),
                                        boyut), maske)
                for dosya_id in secilenler["dosya_id"]]
    return np.concatenate(seritler)


# Bir batch büyüklüğünde kare başına süreyi (ms) ve en yüksek GPU belleğini (MB) ölçer.
def batch_olc(kodlayici, kareler, ortalama, sapma, batch):
    torch.cuda.reset_peak_memory_stats()
    clip_oznitelikleri(kodlayici, kareler[:batch], ortalama, sapma, batch)
    torch.cuda.synchronize()
    baslangic = time.perf_counter()
    for _ in range(TEKRAR):
        clip_oznitelikleri(kodlayici, kareler, ortalama, sapma, batch)
    torch.cuda.synchronize()
    sure = time.perf_counter() - baslangic
    return 1000 * sure / (TEKRAR * len(kareler)), torch.cuda.max_memory_allocated() / BAYT_MB


# Modeli yükler, fp16 ile fp32'yi karşılaştırır ve batch büyüklüklerini dener.
def main():
    model_ayarlari = ayar_yukle("video_clip.yaml")["model"]
    kare_ayarlari = ayar_yukle("video_veri.yaml")["kareler"]
    if not torch.cuda.is_available():
        raise SystemExit("CUDA bulunamadı; bu kontrol GPU için.")
    print("GPU:", torch.cuda.get_device_name(0), "| bellek (MB):",
          round(torch.cuda.get_device_properties(0).total_memory / BAYT_MB))

    baslangic = time.perf_counter()
    kodlayici, ortalama, sapma = clip_yukle(model_ayarlari["ad"], model_ayarlari["agirliklar"],
                                            "cuda")
    print("Model:", model_ayarlari["ad"], model_ayarlari["agirliklar"], "| yükleme (sn):",
          round(time.perf_counter() - baslangic, 1))
    print("Görüntü kodlayıcısı parametre sayısı (milyon):",
          round(sum(parametre.numel() for parametre in kodlayici.parameters()) / 1e6, 1),
          "| öznitelik boyutu:", kodlayici.output_dim, "| veri tipi:", ortalama.dtype)
    print("GPU belleği, yüklemeden sonra (MB):", round(torch.cuda.memory_allocated() / BAYT_MB))

    kareler = ornek_kareler(kare_ayarlari["boyut"], kare_ayarlari["filigran_maskesi"])
    print("Örnek kare sayısı:", len(kareler))

    # fp16 sonucunun fp32 sonucuna yakın olduğu doğrulanır.
    gpu_sonucu = clip_oznitelikleri(kodlayici, kareler[:KARSILASTIRMA_KARESI], ortalama, sapma,
                                    KARSILASTIRMA_KARESI).astype(np.float64)
    cpu_kodlayici, cpu_ortalama, cpu_sapma = clip_yukle(model_ayarlari["ad"],
                                                        model_ayarlari["agirliklar"], "cpu")
    cpu_sonucu = clip_oznitelikleri(cpu_kodlayici, kareler[:KARSILASTIRMA_KARESI], cpu_ortalama,
                                    cpu_sapma, KARSILASTIRMA_KARESI).astype(np.float64)
    benzerlik = np.sum(gpu_sonucu * cpu_sonucu, axis=1) / (
        np.linalg.norm(gpu_sonucu, axis=1) * np.linalg.norm(cpu_sonucu, axis=1))
    print("fp16 (GPU) ile fp32 (işlemci) kosinüs benzerliği: en düşük",
          round(float(benzerlik.min()), 5), "| ortalama", round(float(benzerlik.mean()), 5))
    del cpu_kodlayici

    print()
    print("Batch | kare başına (ms) | en yüksek GPU belleği (MB)")
    for batch in DENENEN_BATCHLER:
        kare_suresi, bellek = batch_olc(kodlayici, kareler, ortalama, sapma, batch)
        print(" ", batch, "|", round(kare_suresi, 2), "|", round(bellek))


if __name__ == "__main__":
    main()
