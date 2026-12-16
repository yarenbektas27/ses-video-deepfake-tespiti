"""XLS-R modelinin indirilip GPU'da çalıştığını tek bir kayıtla dener.

Modeli Hugging Face'ten indirir, ASVspoof train'den bir kaydı Faz 2'deki gibi ön işler (16 kHz,
sessizlik kırpma, normalize, 4 sn) ve modelden geçirir. Katman sayısını, temsil boyutunu, süreyi
ve GPU belleğini yazdırır. Temsillerin asıl çıkarımı araclar/ssl_oznitelik_cikar.py'de; bu
script yalnızca ortamın hazır olduğunu gösterir.

Kullanım (proje kökünden):
    python araclar/xlsr_kontrol.py
    python araclar/xlsr_kontrol.py --model <Hugging Face adı veya yerel klasör>
"""

import argparse
import time

import torch

from deepfake_tespit.ayar import VERI_KOKU, ayar_yukle
from deepfake_tespit.oznitelikler.ssl_oznitelik import katman_ciktilarini_al, xlsr_yukle
from deepfake_tespit.veri_isleme.ses.on_isleme import on_isle
from deepfake_tespit.veri_isleme.ses.veri_kumesi import tablo_oku

# Denemede kullanılan kayıt; tablo sırası sabit olduğu için her çalıştırmada aynı kayıt gelir.
ORNEK_KAYIT_SIRASI = 0
# İlk geçiş CUDA'nın hazırlanmasını da içerdiği için yavaştır; asıl süre ikinci geçişte ölçülür.
GECIS_SAYISI = 2
BAYT_MB = 1024 ** 2


# Komut satırından model adını okur.
def argumanlari_oku():
    ayristirici = argparse.ArgumentParser(description="XLS-R modelini tek bir kayıtla dener.")
    ayristirici.add_argument("--model", default=None,
                             help="Hugging Face model adı veya modelin bulunduğu yerel klasör; "
                                  "verilmezse ses_xlsr.yaml'daki model.")
    return ayristirici.parse_args()


# ASVspoof train tablosundan bir kayıt seçip ön işlenmiş dalgasını ve kimliğini döndürür.
def ornek_kayit_hazirla(on_isleme_ayarlari):
    tablo = tablo_oku("asvspoof2019", "train")
    satir = tablo.iloc[ORNEK_KAYIT_SIRASI]
    dalga = on_isle(VERI_KOKU / satir["yol"], on_isleme_ayarlari)
    return dalga, satir["dosya_id"]


# Modeli yükler, örnek kaydı birkaç kez modelden geçirip sonuçları yazdırır.
def main():
    argumanlar = argumanlari_oku()
    model_adi = argumanlar.model or ayar_yukle("ses_xlsr.yaml")["model"]["ad"]
    on_isleme_ayarlari = ayar_yukle("ses_veri.yaml")["on_isleme"]
    ornekleme_hizi = on_isleme_ayarlari["ornekleme_hizi"]
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 50)
    print("Model")
    print("=" * 50)
    baslangic = time.perf_counter()
    ozellik_cikarici, model = xlsr_yukle(model_adi, cihaz)
    parametre_toplami = sum(parametre.numel() for parametre in model.parameters())
    print("Model:", model_adi)
    print("Cihaz:", cihaz, "| veri tipi:", model.dtype)
    print("Parametre sayısı (milyon):", round(parametre_toplami / 1e6, 1))
    print("Yükleme süresi (saniye):", round(time.perf_counter() - baslangic, 1))

    dalga, dosya_id = ornek_kayit_hazirla(on_isleme_ayarlari)
    print()
    print("=" * 50)
    print("Örnek kayıt")
    print("=" * 50)
    print("Kayıt:", dosya_id, "| süre (saniye):", round(len(dalga) / ornekleme_hizi, 2))

    for gecis in range(1, GECIS_SAYISI + 1):
        baslangic = time.perf_counter()
        katman_ciktilari = katman_ciktilarini_al(model, ozellik_cikarici, [dalga],
                                                 ornekleme_hizi)
        # GPU işlemleri asenkron; süre doğru ölçülsün diye bitmesini bekliyoruz.
        if cihaz.type == "cuda":
            torch.cuda.synchronize()
        print(str(gecis) + ". geçiş süresi (saniye):", round(time.perf_counter() - baslangic, 3))

    ilk_cikti = katman_ciktilari[0]
    print("Katman çıkışı sayısı:", len(katman_ciktilari))
    print("Bir katmanın boyutu (batch, zaman, öznitelik):", tuple(ilk_cikti.shape))
    print("Çıkışlarda NaN var mı:", any(torch.isnan(cikti).any().item()
                                        for cikti in katman_ciktilari))
    if cihaz.type == "cuda":
        print("En yüksek GPU belleği (MB):", round(torch.cuda.max_memory_allocated() / BAYT_MB))


if __name__ == "__main__":
    main()
