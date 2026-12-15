"""Ses dalgasından log-spektrogram hesaplayıp küçük bir 2D CNN ile sahtelik skoru üreten model."""

import torch
from torch import nn

# Log alırken sıfır güçte eksi sonsuz çıkmasın diye eklenen küçük sayı.
KUCUK_SAYI = 1e-6


# Dalgayı log güç spektrogramına çevirir. Frekans ekseni doğrusal; LFCC'nin MFCC'den çok daha iyi
# çıkması yüksek frekansların önemli olduğunu gösterdi, mel ölçeği o bölgeyi sıkıştırırdı.
class LogSpektrogram(nn.Module):

    # Parametreler örnek sayısı cinsinden; 16 kHz'de 400 ve 160 örnek 25 ms ve 10 ms eder.
    def __init__(self, fft_boyutu, pencere_uzunlugu, adim_uzunlugu):
        super().__init__()
        self.fft_boyutu = fft_boyutu
        self.pencere_uzunlugu = pencere_uzunlugu
        self.adim_uzunlugu = adim_uzunlugu
        # Pencere modelle birlikte GPU'ya taşınsın ama ağırlık dosyasına yazılmasın.
        self.register_buffer("pencere", torch.hann_window(pencere_uzunlugu), persistent=False)

    # (batch, örnek) boyutundaki dalgadan (batch, 1, frekans, zaman) boyutunda görüntü üretir.
    # AMP açıkken bile float32 hesaplanır; float16'da küçük güç değerleri sıfıra yuvarlanıyor.
    def forward(self, dalga):
        with torch.autocast(device_type=dalga.device.type, enabled=False):
            spektrum = torch.stft(dalga.float(), n_fft=self.fft_boyutu,
                                  hop_length=self.adim_uzunlugu,
                                  win_length=self.pencere_uzunlugu,
                                  window=self.pencere, return_complex=True)
            guc = spektrum.abs() ** 2
            return torch.log(guc + KUCUK_SAYI).unsqueeze(1)


# Evrişim + batch normalizasyonu + ReLU + 2x2 havuzlama. Her blok görüntünün iki kenarını
# yarıya indirir, kanal sayısını artırır.
def evrisim_blogu(giris_kanali, cikis_kanali):
    return nn.Sequential(
        nn.Conv2d(giris_kanali, cikis_kanali, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cikis_kanali),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


# Log-spektrogram → girişi ölçekleyen batch normalizasyonu → evrişim blokları → global ortalama
# havuzlama → dropout → tek çıkış. Çıkış bir logit; sigmoid'den geçince P(sahte) olur.
class SesCNN(nn.Module):

    # kanal_sayilari: her evrişim bloğunun çıkış kanalı; blok sayısını listenin uzunluğu belirler.
    def __init__(self, kanal_sayilari, dropout, fft_boyutu, pencere_uzunlugu, adim_uzunlugu):
        super().__init__()
        self.spektrogram = LogSpektrogram(fft_boyutu, pencere_uzunlugu, adim_uzunlugu)
        # Log güç değerleri kayda göre çok farklı aralıklarda olabildiği için girişte ölçekleniyor.
        self.giris_normalizasyonu = nn.BatchNorm2d(1)

        bloklar = []
        giris_kanali = 1
        for cikis_kanali in kanal_sayilari:
            bloklar.append(evrisim_blogu(giris_kanali, cikis_kanali))
            giris_kanali = cikis_kanali
        self.bloklar = nn.Sequential(*bloklar)

        self.havuzlama = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.cikis = nn.Linear(giris_kanali, 1)

    # (batch, örnek) boyutundaki dalgalar için (batch,) boyutunda logit döndürür.
    def forward(self, dalga):
        haritalar = self.giris_normalizasyonu(self.spektrogram(dalga))
        haritalar = self.bloklar(haritalar)
        vektorler = self.havuzlama(haritalar).flatten(1)
        return self.cikis(self.dropout(vektorler)).squeeze(1)


# ses_cnn.yaml'daki "model" kısmından modeli kurar.
def model_olustur(model_ayarlari):
    return SesCNN(
        kanal_sayilari=model_ayarlari["kanal_sayilari"],
        dropout=model_ayarlari["dropout"],
        fft_boyutu=model_ayarlari["fft_boyutu"],
        pencere_uzunlugu=model_ayarlari["pencere_uzunlugu"],
        adim_uzunlugu=model_ayarlari["adim_uzunlugu"],
    )


# Modelin eğitilebilir parametre sayısını döndürür.
def parametre_sayisi(model):
    return sum(parametre.numel() for parametre in model.parameters() if parametre.requires_grad)
