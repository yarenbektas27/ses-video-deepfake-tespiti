"""EfficientNet-B0'ı Celeb-DF'in yüz kırpıntılarıyla eğitir ve CLIP yüz başlıklarıyla karşılaştırır
(PLAN.md 5.7).

Soru: deepfake tespitindeki standart yöntem (ImageNet ağırlıklı bir evrişimli ağın bütün
katmanlarını eğitmek) kendi veri setinde iyi ama başka veride düşüyor mu, dondurulmuş CLIP
temsiliyle karşılaştırınca?

- Eğitim: Celeb-DF train'in yüz şeritleri; her epoch'ta video başına ortalama 4 kare (rastgele,
  tekrarsız), yatay çevirme. Erken durdurma Celeb-DF val'de kare EER'ıyla (egitim/egitici.py).
- Karşılaştırma: Celeb-DF val (kendi veri seti) ve GenVideo val (yüzü olan videolar; eğitimde hiç
  görülmedi). Video skoru 16 karenin logit'lerinin medyanı (son sistemdeki gibi). CLIP tarafında
  aynı veriyle eğitilen başlıklar (yuz_celebdf_v2_*) ve referans olarak son sistemin yüz dalı
  (iki veri setiyle eğitildiği için GenVideo onun için görülmemiş değil). Bütün modeller aynı
  videolarda ölçülür. Test kümelerine dokunulmaz.

Çıktılar: modeller/video_efficientnet_b0_celebdf_v2.pt, raporlar/metrikler/
video_efficientnet_epochlari.csv ve video_efficientnet_karsilastirma.csv.

Kullanım (proje kökünden):
    python araclar/efficientnet_egit.py --sinir 40      (deneme: sınıf başına 40 video, 1 epoch)
    python araclar/efficientnet_egit.py
"""

import argparse

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, RandomSampler

from deepfake_tespit.ayar import ETIKET_SAHTE, MODEL_KLASORU, TOHUM, ayar_yukle
from deepfake_tespit.degerlendirme.birlestirme import video_skoru
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla
from deepfake_tespit.degerlendirme.video_sistemi import baslik_yukle, basligi_uygula
from deepfake_tespit.egitim.egitici import cihaz_sec, egit, logitleri_hesapla
from deepfake_tespit.mimariler.video_cnn import KareSiniflandirici, normalizasyon
from deepfake_tespit.veri_isleme.video.serit_tablosu import serit_yollari, seritli_videolar
from deepfake_tespit.veri_isleme.video.veri_kumesi import KareVeriKumesi
from deepfake_tespit.yardimci.tohum import tohum_sabitle

EGITIM_VERI_SETI = "celebdf_v2"
OLCUM_PARCALARI = [("celebdf_v2", "val"), ("genvideo", "val")]
KARE_YONTEMI = "medyan"
KARE_SAYISI = 16


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="EfficientNet-B0'ı eğitir ve CLIP ile "
                                                      "karşılaştırır.")
    ayristirici.add_argument("--sinir", type=int, default=None,
                             help="Deneme: her bölümden sınıf başına en fazla N video, 1 epoch; "
                                  "çıktılara _deneme eklenir.")
    return ayristirici.parse_args()


# Bir veri setinin bir bölümündeki yüz şeritli videoları döndürür; sinir verilirse sınıf başına
# en fazla sinir video (rastgele, sabit tohumla).
def parca_videolari(videolar, veri_seti, bolum, sinir=None):
    parca = videolar[(videolar["veri_seti"] == veri_seti)
                     & (videolar["bolum"] == bolum)].reset_index(drop=True)
    if sinir:
        parca = pd.concat([grup.sample(min(len(grup), sinir), random_state=TOHUM)
                           for _, grup in parca.groupby("etiket")], ignore_index=True)
    return parca


# Bir parçanın kare veri kümesini kurar.
def kare_kumesi(parca, ortalama, sapma, boyut, cevir=False):
    return KareVeriKumesi(serit_yollari(parca, "yuz"), parca["etiket"], boyut, ortalama, sapma,
                          KARE_SAYISI, cevir=cevir)


# EfficientNet'in bir parçadaki video skorlarını (16 kare logit'inin medyanı) döndürür.
def efficientnet_skorlari(model, parca, ortalama, sapma, boyut, ayarlar, cihaz):
    yukleyici = DataLoader(kare_kumesi(parca, ortalama, sapma, boyut), batch_size=ayarlar["batch"],
                           shuffle=False, num_workers=ayarlar["is_sayisi"])
    amp = ayarlar["amp"] and cihaz.type == "cuda"
    _, logitler = logitleri_hesapla(model, yukleyici, cihaz, amp)
    return pd.Series(video_skoru(logitler.reshape(len(parca), KARE_SAYISI), KARE_YONTEMI),
                     index=parca["dosya_id"].to_numpy())


# Skorların EER'ını (%) ve AUC'sini döndürür.
def eer_ve_auc(etiketler, skorlar):
    return 100 * eer_hesapla(etiketler, skorlar)[0], roc_auc_score(etiketler, skorlar)


# Modelleri her ölçüm parçasında aynı videolarda karşılaştırır; satır listesi döndürür.
# skorlar: model adı -> {veri seti: dosya_id indeksli video skorları}.
def karsilastir(skorlar, parcalar):
    satirlar = []
    for veri_seti, parca in parcalar.items():
        ortak = set(parca["dosya_id"])
        for model_skorlari in skorlar.values():
            ortak &= set(model_skorlari[veri_seti].index)
        ortak_parca = parca[parca["dosya_id"].isin(ortak)]
        etiketler = ortak_parca["etiket"].to_numpy()
        for model_adi, model_skorlari in skorlar.items():
            degerler = model_skorlari[veri_seti].reindex(ortak_parca["dosya_id"]).to_numpy()
            eer, auc = eer_ve_auc(etiketler, degerler)
            satirlar.append({"model": model_adi, "veri_seti": veri_seti,
                             "video": len(ortak_parca),
                             "sahte": int((etiketler == ETIKET_SAHTE).sum()),
                             "eer": round(eer, 2), "auc": round(auc, 4)})
    return satirlar


# Modeli eğitir, CLIP başlıklarıyla karşılaştırır ve sonuçları kaydeder.
def main():
    secenekler = secenekleri_oku()
    tum_ayarlar = ayar_yukle("video_cnn.yaml")
    ayarlar = dict(tum_ayarlar["egitim"])
    boyut = ayar_yukle("video_veri.yaml")["yuzler"]["boyut"]
    ek = "_deneme" if secenekler.sinir else ""
    if secenekler.sinir:
        ayarlar["epoch_sayisi"] = 1
    tohum_sabitle()
    cihaz = cihaz_sec()

    model = KareSiniflandirici(tum_ayarlar["model"]["ad"], onceden_egitilmis=True)
    ortalama, sapma = normalizasyon(model)
    videolar = seritli_videolar("yuz")
    egitim_parcasi = parca_videolari(videolar, EGITIM_VERI_SETI, "train", secenekler.sinir)
    parcalar = {veri_seti: parca_videolari(videolar, veri_seti, bolum, secenekler.sinir)
                for veri_seti, bolum in OLCUM_PARCALARI}
    print("Model:", tum_ayarlar["model"]["ad"], "| cihaz:", cihaz, "| eğitim:",
          len(egitim_parcasi), "video", egitim_parcasi.groupby("etiket").size().to_dict())

    egitim_kumesi = kare_kumesi(egitim_parcasi, ortalama, sapma, boyut, cevir=ayarlar["cevir"])
    ornekleyici = RandomSampler(egitim_kumesi, replacement=False,
                                num_samples=len(egitim_parcasi) * ayarlar["kare_sayisi"],
                                generator=torch.Generator().manual_seed(TOHUM))
    egitim_yukleyici = DataLoader(egitim_kumesi, batch_size=ayarlar["batch"],
                                  sampler=ornekleyici, num_workers=ayarlar["is_sayisi"],
                                  pin_memory=cihaz.type == "cuda", drop_last=True)
    dev_yukleyici = DataLoader(kare_kumesi(parcalar[EGITIM_VERI_SETI], ortalama, sapma, boyut),
                               batch_size=ayarlar["batch"], num_workers=ayarlar["is_sayisi"])
    kayit_yolu = MODEL_KLASORU / ("video_efficientnet_b0_celebdf_v2" + ek + ".pt")
    en_iyi = egit(model, egitim_yukleyici, dev_yukleyici, egitim_kumesi.kare_etiketleri(),
                  ayarlar, cihaz, kayit_yolu,
                  METRIK_KLASORU / ("video_efficientnet_epochlari" + ek + ".csv"),
                  ek_bilgi={"model_adi": tum_ayarlar["model"]["ad"], "ayarlar": ayarlar},
                  bildir=print)
    print("En iyi epoch:", en_iyi["epoch"], "| Celeb-DF val kare EER:",
          round(100 * en_iyi["metrikler"]["eer"], 2), "%")

    model.load_state_dict(torch.load(kayit_yolu, map_location=cihaz)["model"])
    skorlar = {"efficientnet_b0": {veri_seti: efficientnet_skorlari(model, parca, ortalama,
                                                                    sapma, boyut, ayarlar, cihaz)
                                   for veri_seti, parca in parcalar.items()}}
    karsilastirma = tum_ayarlar["karsilastirma"]
    for ad in karsilastirma["clip_basliklari"] + [karsilastirma["son_sistemin_yuz_dali"]]:
        baslik = baslik_yukle(ad)
        skorlar["clip_" + ad] = {veri_seti: basligi_uygula(baslik, "yuz", veri_seti, "val",
                                                           KARE_YONTEMI, 4)[0]
                                 for veri_seti in parcalar}
    tablo = pd.DataFrame(karsilastir(skorlar, parcalar))
    karsilastirma_yolu = METRIK_KLASORU / ("video_efficientnet_karsilastirma" + ek + ".csv")
    tablo.to_csv(karsilastirma_yolu, index=False)
    print()
    print("Yüz dalları, video EER (%) ve AUC; aynı videolarda:")
    print(tablo.pivot(index="model", columns="veri_seti", values=["eer", "auc"]).to_string())
    print()
    print("Videolar:", tablo.groupby("veri_seti")[["video", "sahte"]].first().to_dict("index"))
    print("Not: son sistemin yüz dalı GenVideo'yla da eğitildi; GenVideo onun için görülmemiş "
          "değil.")
    print("Kayıt:", kayit_yolu, "|", karsilastirma_yolu)


if __name__ == "__main__":
    main()
