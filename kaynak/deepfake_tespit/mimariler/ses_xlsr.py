"""XLS-R'ın deepfake tespiti için ince ayarlanan sürümü (Faz 3B.7).

Ham ses → normalizasyon → XLS-R (alt evrişim katmanları dondurulmuş) → 25 katman çıkışının
öğrenilen ağırlıklarla toplamı → zaman boyunca ortalama → küçük sınıflandırıcı → logit.
Logit büyükse kayıt sahte. Hangi katmana ne kadar güvenileceğini model kendisi öğrenir.
"""

import torch
from torch import nn
from transformers import Wav2Vec2Config, Wav2Vec2Model

# Wav2Vec2FeatureExtractor'ın normalizasyonda kullandığı küçük sayı; sessiz kayıtta sıfıra
# bölmeyi önler.
NORMALIZASYON_EPSILON = 1e-7


# Her dalgayı kendi içinde sıfır ortalama ve birim varyansa getirir; XLS-R böyle eğitilmiş.
# Wav2Vec2FeatureExtractor'ın yaptığının aynısı, ama GPU'da ve batch hâlinde. Karışık hassasiyet
# açıkken bile float32 hesaplanır; varyans float16'da hassasiyet kaybediyor.
def dalga_normalize(dalgalar):
    with torch.autocast(device_type=dalgalar.device.type, enabled=False):
        dalgalar = dalgalar.float()
        ortalama = dalgalar.mean(dim=1, keepdim=True)
        varyans = dalgalar.var(dim=1, keepdim=True, unbiased=False)
        return (dalgalar - ortalama) / torch.sqrt(varyans + NORMALIZASYON_EPSILON)


# XLS-R + katman ağırlıklı havuzlama + sınıflandırıcı. Girdi (batch, örnek) boyutunda ham ses,
# çıktı her kayıt için tek bir logit.
class SesXLSR(nn.Module):

    # xlsr: yüklenmiş Wav2Vec2Model; gizli_boyut: sınıflandırıcının ara katmanı.
    def __init__(self, xlsr, gizli_boyut, dropout):
        super().__init__()
        # transformers 5'te katman atlamada (layerdrop) atlanan katmanın çıkışı hidden_states'e
        # eklenmiyor; liste kısalıyor ve hangi ağırlığın hangi katmana ait olduğu kayıyor.
        if xlsr.config.layerdrop > 0:
            raise ValueError("Katman atlama, katman ağırlıklı havuzlamayla birlikte kullanılamaz; "
                             "katman_atlama_olasiligi 0 olmalı.")
        self.xlsr = xlsr
        # Sesten ilk öznitelikleri çıkaran evrişim katmanları ön eğitimdeki gibi kalır; az veriyle
        # bu katmanları eğitmek önceden öğrenilmiş bilgiyi bozabilir.
        self.xlsr.freeze_feature_encoder()
        # transformers 5'te hidden_states'in son elemanı, kodlayıcının son katman
        # normalizasyonundan önceki çıktı; bu normalizasyon hesaba girmiyor ve gradyan almıyor.
        # Optimizasyonda boşta duran parametre kalmasın diye donduruluyor. 3B.4'teki temsiller de
        # aynı katman çıkışlarından çıkarıldı (transformers 5.24.1, yerelde ve Colab'de).
        for parametre in self.xlsr.encoder.layer_norm.parameters():
            parametre.requires_grad = False
        katman_sayisi = xlsr.config.num_hidden_layers + 1
        # Başta sıfır: softmax'tan sonra bütün katmanlar eşit ağırlıkta (1 / katman sayısı).
        self.katman_agirliklari = nn.Parameter(torch.zeros(katman_sayisi))
        self.siniflandirici = nn.Sequential(
            nn.Linear(xlsr.config.hidden_size, gizli_boyut),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gizli_boyut, 1),
        )

    # Katman ağırlıklarını softmax'tan geçirip toplamı 1 olan olasılıklar olarak döndürür.
    def katman_olasiliklari(self):
        return torch.softmax(self.katman_agirliklari, dim=0)

    # (batch, örnek) boyutundaki dalgalardan (batch,) boyutunda logit üretir.
    def forward(self, dalgalar):
        katman_ciktilari = self.xlsr(dalga_normalize(dalgalar),
                                     output_hidden_states=True).hidden_states
        # (katman, batch, zaman, öznitelik) → ağırlıklı toplam → (batch, zaman, öznitelik)
        yigin = torch.stack(katman_ciktilari, dim=0)
        agirliklar = self.katman_olasiliklari().to(yigin.dtype)
        birlesik = (agirliklar[:, None, None, None] * yigin).sum(dim=0)
        return self.siniflandirici(birlesik.mean(dim=1)).squeeze(1)

    # İki öğrenme oranı için parametre grupları: önceden eğitilmiş XLS-R'a küçük, sıfırdan
    # başlayan katman ağırlıkları ve sınıflandırıcıya büyük oran. Dondurulmuş parametreler dışarıda.
    def parametre_gruplari(self, xlsr_ogrenme_orani, bas_ogrenme_orani):
        xlsr_parametreleri = [parametre for parametre in self.xlsr.parameters()
                              if parametre.requires_grad]
        bas_parametreleri = [self.katman_agirliklari, *self.siniflandirici.parameters()]
        return [{"params": xlsr_parametreleri, "lr": xlsr_ogrenme_orani},
                {"params": bas_parametreleri, "lr": bas_ogrenme_orani}]


# Ayar sözlüğüne göre önceden eğitilmiş XLS-R'ı yükleyip modeli kurar. Eğitim sırasındaki
# düzenlileştirmeler (katman atlama, zaman maskeleme) XLS-R'ın varsayılanına bırakılmaz,
# ayar dosyasından açıkça verilir. onceden_egitilmis False ise yalnızca yapı kurulur, ağırlıklar
# indirilmez; ince ayarlı model kayıttan yüklenirken önceden eğitilmiş ağırlıklar zaten ezilir.
def model_olustur(model_adi, ince_ayar_ayarlari, onceden_egitilmis=True):
    ayarlar = {"layerdrop": ince_ayar_ayarlari["katman_atlama_olasiligi"],
               "mask_time_prob": ince_ayar_ayarlari["zaman_maskesi_olasiligi"]}
    if onceden_egitilmis:
        xlsr = Wav2Vec2Model.from_pretrained(model_adi, **ayarlar)
    else:
        xlsr = Wav2Vec2Model(Wav2Vec2Config.from_pretrained(model_adi, **ayarlar))
    return SesXLSR(xlsr, ince_ayar_ayarlari["gizli_boyut"], ince_ayar_ayarlari["dropout"])
