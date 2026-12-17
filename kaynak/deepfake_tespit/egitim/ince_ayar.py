"""XLS-R'ın ince ayar döngüsü (Faz 3B.7).

CNN eğitiminden (egitici.egit) farkları: iki öğrenme oranı (XLS-R'a küçük, yeni katmanlara büyük),
ısınma ve azalma zamanlayıcısı, bfloat16, erken durdurma yok (epoch sayısı sabit) ve en iyi
epoch'un dev'e göre değil In-the-Wild geliştirme yarısına göre seçilmesi; dev bütün modellerde
doymuş olduğu için artık seçenekleri ayırt etmiyor.
"""

import time

import torch
from torch.optim.lr_scheduler import LambdaLR

from deepfake_tespit.degerlendirme.metrikler import metrikleri_hesapla
from deepfake_tespit.egitim.egitici import (
    epoch_egit,
    epoch_satiri_yaz,
    kayip_fonksiyonu_olustur,
    pencereli_skorlari_hesapla,
    skorlari_hesapla,
)
from deepfake_tespit.yardimci.bildirim import sessiz

EPOCH_SUTUNLARI = ["epoch", "egitim_kaybi", "dev_eer", "dev_auc", "gelistirme_eer",
                   "gelistirme_auc", "sure_sn", "gpu_bellek_mb", "en_iyi_mi"]
BAYT_MB = 1024 ** 2


# Öğrenme oranını ilk isinma_adimi adımda sıfırdan tam değere doğrusal çıkaran, sonra eğitimin
# sonuna kadar doğrusal olarak sıfıra indiren zamanlayıcı. Önceden eğitilmiş modelin ilk
# adımlarda büyük güncellemelerle bozulmasını önler. Her batch'ten sonra bir adım ilerletilir.
def isinma_azalma_zamanlayicisi(optimizer, toplam_adim, isinma_adimi):

    # Verilen adımda öğrenme oranının tam değerinin kaçla çarpılacağını döndürür (0 ile 1 arası).
    def carpan(adim):
        if adim < isinma_adimi:
            return adim / max(1, isinma_adimi)
        return max(0.0, (toplam_adim - adim) / max(1, toplam_adim - isinma_adimi))
    return LambdaLR(optimizer, carpan)


# Modelin ağırlıklarını yarım hassasiyette (float16) döndürür. Kayıt dosyası yarıya iner
# (~0,6 GB); değerlendirmede bu hassasiyet yeterli.
def yari_hassas_durum(model):
    return {ad: (deger.half() if deger.is_floating_point() else deger)
            for ad, deger in model.state_dict().items()}


# GPU belleğinin bu epoch'taki en yüksek kullanımını MB olarak döndürür; işlemcide 0.
def gpu_bellek_tepesi(cihaz):
    if cihaz.type != "cuda":
        return 0
    return round(torch.cuda.max_memory_allocated(cihaz) / BAYT_MB)


# Modeli ayarlardaki epoch sayısı kadar eğitir. Her epoch sonunda dev'de ve In-the-Wild
# geliştirme yarısında (pencereli) ölçer; geliştirme EER'ı en düşük epoch'un ağırlıklarını
# kayit_yolu'na yazar. yukleyiciler: {"egitim", "dev", "gelistirme"}. En iyi epoch'un bilgilerini
# döndürür. İlerleme, verilen bildir fonksiyonuyla yazılır.
def ince_ayar_egit(model, yukleyiciler, egitim_etiketleri, gelistirme_etiketleri, ayarlar, cihaz,
                   kayit_yolu, gunluk_yolu, ek_bilgi=None, bildir=sessiz):
    amp = ayarlar["amp"] and cihaz.type == "cuda"
    veri_tipi = getattr(torch, ayarlar["amp_veri_tipi"])
    model.to(cihaz)
    kayip_fonksiyonu = kayip_fonksiyonu_olustur(egitim_etiketleri, cihaz)
    optimizer = torch.optim.AdamW(
        model.parametre_gruplari(ayarlar["xlsr_ogrenme_orani"], ayarlar["bas_ogrenme_orani"]),
        weight_decay=ayarlar["agirlik_azalmasi"])
    toplam_adim = ayarlar["epoch_sayisi"] * len(yukleyiciler["egitim"])
    zamanlayici = isinma_azalma_zamanlayicisi(optimizer, toplam_adim,
                                              int(ayarlar["isinma_orani"] * toplam_adim))
    # Kayıp ölçekleyici yalnızca float16'da gerekiyor; bfloat16'nın sayı aralığı float32 kadar.
    olcekleyici = torch.amp.GradScaler(cihaz.type, enabled=amp and veri_tipi == torch.float16)

    # Önceki bir çalıştırmanın epoch günlüğü varsa yenisiyle karışmasın diye silinir.
    if gunluk_yolu.exists():
        gunluk_yolu.unlink()
    kayit_yolu.parent.mkdir(parents=True, exist_ok=True)
    gunluk_yolu.parent.mkdir(parents=True, exist_ok=True)

    en_iyi = None
    for epoch in range(1, ayarlar["epoch_sayisi"] + 1):
        baslangic = time.time()
        if cihaz.type == "cuda":
            torch.cuda.reset_peak_memory_stats(cihaz)
        egitim_kaybi = epoch_egit(model, yukleyiciler["egitim"], kayip_fonksiyonu, optimizer,
                                  olcekleyici, cihaz, amp, bildir, amp_veri_tipi=veri_tipi,
                                  zamanlayici=zamanlayici, gradyan_kirpma=ayarlar["gradyan_kirpma"])
        dev_etiketleri, dev_skorlari = skorlari_hesapla(model, yukleyiciler["dev"], cihaz, amp,
                                                        amp_veri_tipi=veri_tipi)
        gelistirme_skorlari = pencereli_skorlari_hesapla(
            model, yukleyiciler["gelistirme"], cihaz, amp, ayarlar["degerlendirme_batch"],
            amp_veri_tipi=veri_tipi)
        dev_metrikleri = metrikleri_hesapla(dev_etiketleri, dev_skorlari)
        gelistirme_metrikleri = metrikleri_hesapla(gelistirme_etiketleri, gelistirme_skorlari)
        sure = time.time() - baslangic

        en_iyi_mi = (en_iyi is None
                     or gelistirme_metrikleri["eer"] < en_iyi["gelistirme_metrikleri"]["eer"])
        if en_iyi_mi:
            katman_olasiliklari = [round(deger, 4) for deger in
                                   model.katman_olasiliklari().detach().cpu().tolist()]
            kayit = {"model": yari_hassas_durum(model), "epoch": epoch,
                     "dev_eer": dev_metrikleri["eer"],
                     "gelistirme_eer": gelistirme_metrikleri["eer"],
                     "katman_olasiliklari": katman_olasiliklari}
            if ek_bilgi:
                kayit.update(ek_bilgi)
            torch.save(kayit, kayit_yolu)
            en_iyi = {"epoch": epoch, "dev_metrikleri": dev_metrikleri,
                      "gelistirme_metrikleri": gelistirme_metrikleri,
                      "katman_olasiliklari": katman_olasiliklari}

        epoch_satiri_yaz(gunluk_yolu, {
            "epoch": epoch, "egitim_kaybi": round(egitim_kaybi, 5),
            "dev_eer": round(dev_metrikleri["eer"], 5), "dev_auc": round(dev_metrikleri["auc"], 5),
            "gelistirme_eer": round(gelistirme_metrikleri["eer"], 5),
            "gelistirme_auc": round(gelistirme_metrikleri["auc"], 5),
            "sure_sn": round(sure, 1), "gpu_bellek_mb": gpu_bellek_tepesi(cihaz),
            "en_iyi_mi": en_iyi_mi,
        }, sutunlar=EPOCH_SUTUNLARI)
        bildir("Epoch", epoch, "/", ayarlar["epoch_sayisi"],
               "| kayıp:", round(egitim_kaybi, 4),
               "| dev EER:", str(round(100 * dev_metrikleri["eer"], 2)) + "%",
               "| In-the-Wild geliştirme EER:",
               str(round(100 * gelistirme_metrikleri["eer"], 2)) + "%",
               "| süre (dk):", round(sure / 60, 1),
               "| GPU bellek (MB):", gpu_bellek_tepesi(cihaz),
               "| en iyi" if en_iyi_mi else "")

    return en_iyi
