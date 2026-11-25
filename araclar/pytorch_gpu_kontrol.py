import torch

# Önce kurulumun genel durumunu kontrol ediyoruz.
print("PyTorch sürümü:", torch.__version__)
print("CUDA (derleme):", torch.version.cuda)
print("CUDA kullanılabilir:", torch.cuda.is_available())

# GPU görünmüyorsa testin geri kalanını çalıştırmanın anlamı yok.
if not torch.cuda.is_available():
    print("GPU görünmüyor. Sürümün sonunda '+cpu' var mı ve terminalde (.venv) aktif mi kontrol et.")
    raise SystemExit

device = torch.device("cuda")
props = torch.cuda.get_device_properties(device)

# total_memory değeri byte cinsinden geliyor. GB'a çevirmek için 1024³'e bölüyoruz.
vram_gb = props.total_memory / 1024**3
print("GPU:", props.name)
print("Toplam VRAM (GB):", round(vram_gb, 2))

# CNN modelleri cuDNN'i kullanacağı için bunun da etkin olması gerekiyor.
print("cuDNN:", torch.backends.cudnn.is_available())
print("cuDNN sürümü:", torch.backends.cudnn.version())

# is_available() True döndürse bile bu, GPU'nun gerçekten hesap yapabildiğini göstermez.
# Bu yüzden GPU üzerinde iki matris oluşturup çarpıyoruz. Hata çıkmazsa kurulum çalışıyor demektir.
a = torch.randn(1000, 1000, device=device)
b = torch.randn(1000, 1000, device=device)
c = a @ b

# GPU işlemleri asenkron çalışır; yani CPU, çarpımın bitmesini beklemeden bir sonraki satıra geçer.
# synchronize() ile işlem bitene kadar bekliyoruz. Böylece bir hata varsa tam bu noktada ortaya çıkar.
torch.cuda.synchronize()

print("Matris çarpımı: OK")

# .item() değeri GPU'dan alıp sıradan bir Python sayısına dönüştürür.
print("c[0,0] değeri:", round(c[0, 0].item(), 4))

kullanilan_mb = torch.cuda.memory_allocated(device) / 1024**2
print("Kullanılan VRAM (MB):", round(kullanilan_mb, 1))