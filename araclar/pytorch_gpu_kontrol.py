"""PyTorch'un GPU'yu görüp görmediğini ve GPU üzerinde hesap yapabildiğini kontrol eder.

Kullanım:
    python araclar/pytorch_gpu_kontrol.py
"""

import torch

MATRIS_BOYUTU = 1000


# GPU'nun adını, toplam belleğini ve cuDNN'in durumunu yazdırır.
def gpu_bilgilerini_yaz(cihaz):
    ozellikler = torch.cuda.get_device_properties(cihaz)
    vram_gb = ozellikler.total_memory / 1024**3

    print("GPU:", ozellikler.name)
    print("Toplam VRAM (GB):", round(vram_gb, 2))
    print("cuDNN:", torch.backends.cudnn.is_available())
    print("cuDNN sürümü:", torch.backends.cudnn.version())


# GPU'da iki rastgele matrisi çarparak gerçekten hesap yapılabildiğini dener.
# is_available() True dese bile sürücü veya kurulum sorunları ancak ilk gerçek işlemde ortaya çıkar.
def hesap_testi_yap(cihaz):
    a = torch.randn(MATRIS_BOYUTU, MATRIS_BOYUTU, device=cihaz)
    b = torch.randn(MATRIS_BOYUTU, MATRIS_BOYUTU, device=cihaz)
    c = a @ b

    # GPU işlemleri asenkron; hata varsa burada ortaya çıksın diye bitmesini bekliyoruz.
    torch.cuda.synchronize()

    kullanilan_mb = torch.cuda.memory_allocated(cihaz) / 1024**2
    print("Matris çarpımı: OK")
    print("c[0,0] değeri:", round(c[0, 0].item(), 4))
    print("Kullanılan VRAM (MB):", round(kullanilan_mb, 1))


# PyTorch ve CUDA sürümlerini yazdırır, GPU varsa bilgilerini ve hesap testini çalıştırır.
# GPU görünmüyorsa programı 1 çıkış koduyla bitirir.
def main():
    print("PyTorch sürümü:", torch.__version__)
    print("CUDA (derleme):", torch.version.cuda)
    print("CUDA kullanılabilir:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        print("GPU görünmüyor. Sürümün sonunda '+cpu' var mı ve terminalde (.venv) aktif mi kontrol et.")
        raise SystemExit(1)

    cihaz = torch.device("cuda")
    gpu_bilgilerini_yaz(cihaz)
    hesap_testi_yap(cihaz)


if __name__ == "__main__":
    main()
