"""PyTorch modellerini eğiten ve her epoch sonunda dev kümesinde EER ile ölçen eğitim döngüsü."""

import csv
import time

import numpy as np
import torch
from torch import nn

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.degerlendirme.metrikler import metrikleri_hesapla
from deepfake_tespit.egitim.erken_durdurma import ErkenDurdurma
from deepfake_tespit.veri_isleme.ses.on_isleme import pencere_ortalamasi
from deepfake_tespit.yardimci.bildirim import sessiz

# Bir epoch içinde kaç batch'te bir ilerleme yazılacağı.
ILERLEME_ARALIGI = 200
EPOCH_SUTUNLARI = ["epoch", "egitim_kaybi", "dev_eer", "dev_auc", "sure_sn", "en_iyi_mi"]


# Ekran kartı varsa onu, yoksa işlemciyi döndürür.
def cihaz_sec():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Kayıp fonksiyonunu kurar. Sahte sınıf çok olduğu için sahte örneklerin kayba katkısı
# gerçek sayısı / sahte sayısı oranında küçültülür; böylece iki sınıf eşit ağırlık taşır.
def kayip_fonksiyonu_olustur(etiketler, cihaz):
    etiketler = np.asarray(etiketler)
    oran = np.sum(etiketler == ETIKET_GERCEK) / np.sum(etiketler == ETIKET_SAHTE)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(oran, dtype=torch.float32, device=cihaz))


# Modeli bir epoch boyunca eğitir ve ortalama kaybı döndürür. AMP açıkken ileri geçiş
# amp_veri_tipi ile (varsayılan float16) yapılır; float16'da GradScaler küçük gradyanların sıfıra
# yuvarlanmasını önler, bfloat16'da gerekmez. zamanlayici verilirse öğrenme oranı her adımda
# güncellenir; gradyan_kirpma verilirse gradyanların normu bu değerle sınırlanır.
def epoch_egit(model, yukleyici, kayip_fonksiyonu, optimizer, olcekleyici, cihaz, amp,
               bildir=sessiz, amp_veri_tipi=torch.float16, zamanlayici=None, gradyan_kirpma=None):
    model.train()
    toplam_kayip = 0.0
    ornek_sayisi = 0
    batch_sayisi = len(yukleyici)

    for batch_no, (dalgalar, etiketler) in enumerate(yukleyici, start=1):
        dalgalar = dalgalar.to(cihaz, non_blocking=True)
        etiketler = etiketler.to(cihaz, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=cihaz.type, dtype=amp_veri_tipi, enabled=amp):
            kayip = kayip_fonksiyonu(model(dalgalar), etiketler)
        olcekleyici.scale(kayip).backward()
        if gradyan_kirpma is not None:
            # Kırpmadan önce ölçek geri alınmalı; yoksa norm ölçeklenmiş gradyanlarla hesaplanır.
            olcekleyici.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), gradyan_kirpma)
        olcekleyici.step(optimizer)
        olcekleyici.update()
        if zamanlayici is not None:
            zamanlayici.step()

        toplam_kayip += kayip.item() * len(etiketler)
        ornek_sayisi += len(etiketler)
        if batch_no % ILERLEME_ARALIGI == 0:
            bildir("  batch", batch_no, "/", batch_sayisi,
                   "| ortalama kayıp:", round(toplam_kayip / ornek_sayisi, 4))

    return toplam_kayip / ornek_sayisi


# Modelin bir veri kümesindeki bütün örnekler için P(sahte) skorlarını ve etiketleri döndürür.
@torch.no_grad()
def skorlari_hesapla(model, yukleyici, cihaz, amp, amp_veri_tipi=torch.float16):
    model.eval()
    tum_skorlar = []
    tum_etiketler = []
    for dalgalar, etiketler in yukleyici:
        with torch.autocast(device_type=cihaz.type, dtype=amp_veri_tipi, enabled=amp):
            logitler = model(dalgalar.to(cihaz, non_blocking=True))
        tum_skorlar.append(torch.sigmoid(logitler.float()).cpu().numpy())
        tum_etiketler.append(etiketler.numpy())
    return np.concatenate(tum_etiketler).astype(int), np.concatenate(tum_skorlar)


# Modelin bir veri kümesindeki bütün örnekler için logit'lerini (float64) ve etiketleri döndürür.
# Olasılık yerine logit: olasılıklar float32'de 1'e yapışıp sıralamayı bozabiliyor (PLAN.md 5.5e).
@torch.no_grad()
def logitleri_hesapla(model, yukleyici, cihaz, amp, amp_veri_tipi=torch.float16):
    model.eval()
    tum_logitler = []
    tum_etiketler = []
    for girdiler, etiketler in yukleyici:
        with torch.autocast(device_type=cihaz.type, dtype=amp_veri_tipi, enabled=amp):
            logitler = model(girdiler.to(cihaz, non_blocking=True))
        tum_logitler.append(logitler.float().cpu().numpy().astype(np.float64))
        tum_etiketler.append(etiketler.numpy())
    return np.concatenate(tum_etiketler).astype(int), np.concatenate(tum_logitler)


# Pencereli değerlendirme: her kaydın bütün pencereleri için P(sahte) hesaplanır, kaydın skoru
# pencere skorlarının ortalaması olur (Faz 3'teki gibi). Yükleyici TemsilVeriKumesi ile
# pencereleri_birlestir'den gelir: (pencereler, pencere sayıları). Pencereler modele batch
# büyüklüğünde parçalar hâlinde verilir; uzun kayıtların pencereleri belleği aşmasın diye.
@torch.no_grad()
def pencereli_skorlari_hesapla(model, yukleyici, cihaz, amp, batch,
                               amp_veri_tipi=torch.float16):
    model.eval()
    kayit_skorlari = []
    for pencereler, pencere_sayilari in yukleyici:
        pencere_skorlari = []
        for baslangic in range(0, len(pencereler), batch):
            parca = pencereler[baslangic:baslangic + batch].to(cihaz, non_blocking=True)
            with torch.autocast(device_type=cihaz.type, dtype=amp_veri_tipi, enabled=amp):
                logitler = model(parca)
            pencere_skorlari.append(torch.sigmoid(logitler.float()).cpu().numpy())
        kayit_skorlari.append(pencere_ortalamasi(np.concatenate(pencere_skorlari),
                                                 pencere_sayilari))
    return np.concatenate(kayit_skorlari)


# Bir epoch'un sonuçlarını CSV dosyasına satır olarak ekler; dosya yoksa başlığını yazar.
# sutunlar verilmezse CNN eğitiminin sütunları kullanılır.
def epoch_satiri_yaz(gunluk_yolu, satir, sutunlar=EPOCH_SUTUNLARI):
    yeni_mi = not gunluk_yolu.exists()
    with open(gunluk_yolu, "a", newline="", encoding="utf-8") as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=sutunlar)
        if yeni_mi:
            yazici.writeheader()
        yazici.writerow(satir)


# Modeli epoch'lar boyunca eğitir. Her epoch sonunda dev EER'ye bakar, en iyi modeli
# kayit_yolu'na yazar ve sabır kadar epoch iyileşme olmazsa durur. En iyi epoch'un dev
# metriklerini, skorlarını ve etiketlerini döndürür. İlerleme, verilen bildir fonksiyonuyla yazılır.
def egit(model, egitim_yukleyici, dev_yukleyici, egitim_etiketleri, ayarlar, cihaz,
         kayit_yolu, gunluk_yolu, ek_bilgi=None, bildir=sessiz):
    amp = ayarlar["amp"] and cihaz.type == "cuda"
    model.to(cihaz)
    kayip_fonksiyonu = kayip_fonksiyonu_olustur(egitim_etiketleri, cihaz)
    optimizer = torch.optim.AdamW(model.parameters(), lr=ayarlar["ogrenme_orani"],
                                  weight_decay=ayarlar["agirlik_azalmasi"])
    olcekleyici = torch.amp.GradScaler(cihaz.type, enabled=amp)
    erken_durdurma = ErkenDurdurma(ayarlar["sabir"])

    # Önceki bir çalıştırmanın epoch günlüğü varsa yenisiyle karışmasın diye silinir.
    if gunluk_yolu.exists():
        gunluk_yolu.unlink()
    kayit_yolu.parent.mkdir(parents=True, exist_ok=True)
    gunluk_yolu.parent.mkdir(parents=True, exist_ok=True)

    en_iyi = None
    for epoch in range(1, ayarlar["epoch_sayisi"] + 1):
        baslangic = time.time()
        egitim_kaybi = epoch_egit(model, egitim_yukleyici, kayip_fonksiyonu, optimizer,
                                  olcekleyici, cihaz, amp, bildir)
        dev_etiketleri, dev_skorlari = skorlari_hesapla(model, dev_yukleyici, cihaz, amp)
        metrikler = metrikleri_hesapla(dev_etiketleri, dev_skorlari)
        sure = time.time() - baslangic

        en_iyi_mi = erken_durdurma.guncelle(metrikler["eer"])
        if en_iyi_mi:
            kayit = {"model": model.state_dict(), "epoch": epoch, "dev_eer": metrikler["eer"]}
            if ek_bilgi:
                kayit.update(ek_bilgi)
            torch.save(kayit, kayit_yolu)
            en_iyi = {"epoch": epoch, "metrikler": metrikler,
                      "etiketler": dev_etiketleri, "skorlar": dev_skorlari}

        epoch_satiri_yaz(gunluk_yolu, {
            "epoch": epoch, "egitim_kaybi": round(egitim_kaybi, 5),
            "dev_eer": round(metrikler["eer"], 5), "dev_auc": round(metrikler["auc"], 5),
            "sure_sn": round(sure, 1), "en_iyi_mi": en_iyi_mi,
        })
        bildir("Epoch", epoch, "/", ayarlar["epoch_sayisi"],
               "| kayıp:", round(egitim_kaybi, 4),
               "| dev EER:", str(round(100 * metrikler["eer"], 2)) + "%",
               "| AUC:", round(metrikler["auc"], 4),
               "| süre (sn):", round(sure, 1),
               "| en iyi" if en_iyi_mi else "")

        if erken_durdurma.durmali_mi():
            bildir("Dev EER", ayarlar["sabir"], "epoch boyunca iyileşmedi, eğitim durduruldu.")
            break

    return en_iyi
