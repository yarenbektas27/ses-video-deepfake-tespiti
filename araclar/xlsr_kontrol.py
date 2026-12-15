"""XLS-R modelinin indirilip GPU'da çalıştığını tek bir kayıtla dener.

Modeli Hugging Face'ten indirir, ASVspoof train'den bir kaydı Faz 2'deki gibi ön işler (16 kHz,
sessizlik kırpma, normalize, 4 sn) ve modelden geçirir. Katman sayısını, temsil boyutunu, süreyi
ve GPU belleğini yazdırır. Temsil çıkarmanın asıl kodu 3B.4'te yazılacak; bu script yalnızca
ortamın hazır olduğunu gösterir.

Kullanım (proje kökünden):
    python araclar/xlsr_kontrol.py
    python araclar/xlsr_kontrol.py --model <Hugging Face adı veya yerel klasör>
"""

import argparse
import time

import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from deepfake_tespit.ayar import VERI_KOKU, ayar_yukle
from deepfake_tespit.veri_isleme.ses.on_isleme import on_isle
from deepfake_tespit.veri_isleme.ses.veri_kumesi import tablo_oku

MODEL_ADI = "facebook/wav2vec2-xls-r-300m"
# Denemede kullanılan kayıt; tablo sırası sabit olduğu için her çalıştırmada aynı kayıt gelir.
ORNEK_KAYIT_SIRASI = 0
# İlk geçiş CUDA'nın hazırlanmasını da içerdiği için yavaştır; asıl süre ikinci geçişte ölçülür.
GECIS_SAYISI = 2
BAYT_MB = 1024 ** 2


# Komut satırından model adını okur.
def argumanlari_oku():
    ayristirici = argparse.ArgumentParser(description="XLS-R modelini tek bir kayıtla dener.")
    ayristirici.add_argument("--model", default=MODEL_ADI,
                             help="Hugging Face model adı veya modelin bulunduğu yerel klasör")
    return ayristirici.parse_args()


# ASVspoof train tablosundan bir kayıt seçip ön işlenmiş dalgasını ve kimliğini döndürür.
def ornek_kayit_hazirla(on_isleme_ayarlari):
    tablo = tablo_oku("asvspoof2019", "train")
    satir = tablo.iloc[ORNEK_KAYIT_SIRASI]
    dalga = on_isle(VERI_KOKU / satir["yol"], on_isleme_ayarlari)
    return dalga, satir["dosya_id"]


# Modeli yükleyip cihaza taşır. GPU'da yarım hassasiyet (float16) kullanılır; 3B.4'te temsiller
# de böyle çıkarılacak. Model yalnızca çıkarım yapacağı için değerlendirme kipine alınır.
def modeli_yukle(model_adi, cihaz):
    veri_tipi = torch.float16 if cihaz.type == "cuda" else torch.float32
    model = Wav2Vec2Model.from_pretrained(model_adi)
    return model.to(cihaz, dtype=veri_tipi).eval()


# Dalgayı modelin beklediği girdiye çevirip bütün katmanların çıkışlarını döndürür.
# Özellik çıkarıcı dalgayı sıfır ortalama ve birim varyansa getirir (XLS-R böyle eğitilmiş).
def katman_ciktilarini_al(model, ozellik_cikarici, dalga, ornekleme_hizi):
    girdi = ozellik_cikarici(dalga, sampling_rate=ornekleme_hizi, return_tensors="pt")
    girdi_degerleri = girdi.input_values.to(model.device, dtype=model.dtype)
    with torch.no_grad():
        cikti = model(girdi_degerleri, output_hidden_states=True)
    return cikti.hidden_states


# Modeli yükler, örnek kaydı birkaç kez modelden geçirip sonuçları yazdırır.
def main():
    argumanlar = argumanlari_oku()
    on_isleme_ayarlari = ayar_yukle("ses_veri.yaml")["on_isleme"]
    ornekleme_hizi = on_isleme_ayarlari["ornekleme_hizi"]
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 50)
    print("Model")
    print("=" * 50)
    baslangic = time.perf_counter()
    ozellik_cikarici = AutoFeatureExtractor.from_pretrained(argumanlar.model)
    model = modeli_yukle(argumanlar.model, cihaz)
    parametre_toplami = sum(parametre.numel() for parametre in model.parameters())
    print("Model:", argumanlar.model)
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
        katman_ciktilari = katman_ciktilarini_al(model, ozellik_cikarici, dalga, ornekleme_hizi)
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
