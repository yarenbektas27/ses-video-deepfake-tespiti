"""Kare ve yüz şeritlerinden CLIP öznitelikleri çıkarır (Faz 5.2).

Her videonun 16 karesi CLIP'in dondurulmuş görüntü kodlayıcısından geçirilir; kare başına 512
boyutlu bir vektör çıkar. Kareler ayrı ayrı saklanır, çünkü video skoru kare skorlarından sonra
birleştirilecek (PLAN.md 5.5). Tam karelerde sağ alt köşe maskelenir (KARARLAR.md 22), yüz
kırpıntılarında maske yok.

Her (kaynak, veri seti, bölüm) ayrı dosyaya yazılır:
veri/islenmis/video/clip/<kare|yuz>/<veri seti>_<bölüm>_X.npy (video, kare, 512) float16 ve aynı
sıradaki video bilgileri <veri seti>_<bölüm>_bilgi.csv. Dosyası olan parça atlanır; kopan bir
çalıştırma kaldığı yerden devam eder. Test bölümleri yalnızca --test-kumeleri ile, son ölçümde
(Faz 6) çıkarılır. Gerçek dünya kümesi yalnızca --veri-seti gercek_dunya --test-kumeleri ile ve
küme kapatıldıktan sonra çıkarılır (gercek_dunya_kontrol.py --kapat).

--bozulmali ile train'in bozulmalı kopyaları (train_bozulmali1, ...) ve val'in bir bozulmalı
kopyası (val_bozulmali1) çıkarılır (PLAN.md 5.2). Şeritler CLIP'ten önce bozulur
(veri_isleme/video/bozulmalar.py), ayarlar video_clip.yaml'da (bozulma). Her videonun bozulma
parametreleri bilgi tablosuna yazılır.

--sbi ile Celeb-DF train'indeki gerçek videoların yüz şeritlerinden Self-Blended Images
kopyaları (train_sbi1, ...) çıkarılır (PLAN.md 5.3, veri_isleme/video/sbi.py); etiketleri sahte,
alt kümeleri "sbi". Ayarlar video_clip.yaml'da (sbi); listedeki kopyalar ayrıca bozulur.

Kullanım (proje kökünden):
    python araclar/clip_oznitelik_cikar.py                    (kare ve yüz, train ve val)
    python araclar/clip_oznitelik_cikar.py --kaynak yuz       (yalnızca yüz şeritleri)
    python araclar/clip_oznitelik_cikar.py --sinir 64         (süre ölçmek için kısa deneme)
    python araclar/clip_oznitelik_cikar.py --test-kumeleri    (yalnızca son ölçümde)
    python araclar/clip_oznitelik_cikar.py --veri-seti gercek_dunya --test-kumeleri
    python araclar/clip_oznitelik_cikar.py --bozulmali        (bozulmalı kopyalar)
    python araclar/clip_oznitelik_cikar.py --sbi              (SBI kopyaları)
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from deepfake_tespit.ayar import (
    ARA_VERI_KLASORU,
    BOLUM_KLASORU,
    ETIKET_GERCEK,
    ETIKET_SAHTE,
    ISLENMIS_VERI_KLASORU,
    ayar_yukle,
)
from deepfake_tespit.oznitelikler.clip_oznitelik import clip_oznitelikleri, clip_yukle
from deepfake_tespit.veri_isleme.video.bozulmalar import (
    BOZULMA_ADLARI,
    bozulma_parametreleri,
    bozulma_ureteci,
)
from deepfake_tespit.veri_isleme.video.gercek_dunya import VERI_SETI, kapanisi_sart_kos
from deepfake_tespit.veri_isleme.video.kareler import durum_tablosu_adi
from deepfake_tespit.veri_isleme.video.sbi import sbi_parametreleri, sbi_ureteci
from deepfake_tespit.veri_isleme.video.veri_kumesi import SeritVeriKumesi

TABLO_KLASORU = ARA_VERI_KLASORU / "video"
SERIT_KLASORLERI = {"kare": ISLENMIS_VERI_KLASORU / "video" / "kareler",
                    "yuz": ISLENMIS_VERI_KLASORU / "video" / "yuzler"}
# Her kaynağın durum tablosunun adı: kare_bilgileri.csv ve yuz_bilgileri.csv; ayrı işlenen veri
# setinde kare_bilgileri_<veri seti>.csv (kareler.durum_tablosu_adi).
DURUM_TABLOLARI = {"kare": "kare_bilgileri", "yuz": "yuz_bilgileri"}
VERI_SETLERI = ["celebdf_v2", "genvideo"]
EGITIM_BOLUMLERI = ["train", "val"]
TEST_BOLUMLERI = ["test"]
ANAHTAR = ["dosya_id", "veri_seti"]
BILGI_SUTUNLARI = ["dosya_id", "etiket", "alt_kume", "uretici", "cozunurluk"]
# İlerlemenin kaç batch'te bir yazılacağı
ILERLEME_ARALIGI = 200


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Kare ve yüz şeritlerinden CLIP "
                                                      "öznitelikleri çıkarır.")
    ayristirici.add_argument("--kaynak", choices=["kare", "yuz"], default=None,
                             help="Yalnızca bu şeritler; verilmezse ikisi de.")
    ayristirici.add_argument("--sinir", type=int, default=None,
                             help="Her parçadan yalnızca ilk N videoyu işler (süre ölçmek için). "
                                  "Çıktı clip_deneme klasörüne yazılır.")
    ayristirici.add_argument("--test-kumeleri", action="store_true",
                             help="Train ve val yerine test bölümlerini çıkarır (son ölçüm).")
    ayristirici.add_argument("--sbi", action="store_true",
                             help="Celeb-DF train gerçeklerinin yüzlerinden SBI kopyaları çıkarır.")
    ayristirici.add_argument("--bozulmali", action="store_true",
                             help="Train'in bozulmalı kopyalarını ve val'in bozulmalı kopyasını "
                                  "çıkarır.")
    ayristirici.add_argument("--veri-seti", choices=VERI_SETLERI + [VERI_SETI],
                             help="Yalnızca bu veri seti. gercek_dunya yalnızca --test-kumeleri "
                                  "ile ve küme kapatıldıktan sonra.")
    return ayristirici.parse_args()


# Video tablolarını, bölme listesini ve kaynağın durum tablosunu birleştirir; yalnızca şeridi
# olan videoları döndürür. Gerçek dünya kümesinin bölme listesi yok, bütün videoları test.
def videolari_oku(kaynak, veri_seti=None):
    if veri_seti == VERI_SETI:
        videolar = pd.read_csv(TABLO_KLASORU / (VERI_SETI + "_tablo.csv"))
        durum_adi = durum_tablosu_adi(DURUM_TABLOLARI[kaynak], VERI_SETI)
        durumlar = pd.read_csv(TABLO_KLASORU / durum_adi)[ANAHTAR + ["durum"]]
        videolar = videolar.merge(durumlar, on=ANAHTAR)
        videolar["cozunurluk"] = (videolar["genislik"].astype(str) + "x"
                                  + videolar["yukseklik"].astype(str))
        return videolar[videolar["durum"] == "tamam"]
    tablolar = pd.concat([pd.read_csv(TABLO_KLASORU / "celebdf_v2_tablo.csv"),
                          pd.read_csv(TABLO_KLASORU / "genvideo_tablo.csv")], ignore_index=True)
    # Tablodaki "bolum" resmi bölüm (train havuzu ya da test); asıl bölüm bölme listesinde.
    tablolar = tablolar.drop(columns="bolum")
    bolumler = pd.read_csv(BOLUM_KLASORU / "video_bolumleri.csv")[ANAHTAR + ["bolum"]]
    durum_adi = durum_tablosu_adi(DURUM_TABLOLARI[kaynak])
    durumlar = pd.read_csv(TABLO_KLASORU / durum_adi)[ANAHTAR + ["durum"]]
    videolar = tablolar.merge(bolumler, on=ANAHTAR).merge(durumlar, on=ANAHTAR)
    videolar["cozunurluk"] = (videolar["genislik"].astype(str) + "x"
                              + videolar["yukseklik"].astype(str))
    return videolar[videolar["durum"] == "tamam"]


# Klasördeki öznitelikler başka ayarlarla çıkarılmışsa durur; ilk çalıştırmada ayarları yazar.
# Bozulma ayarları ayrı bir dosyada denetlenir.
def ayarlari_denetle(klasor, kullanilan_ayarlar, dosya_adi="ayarlar.yaml"):
    ayar_yolu = klasor / dosya_adi
    if ayar_yolu.exists():
        with open(ayar_yolu, encoding="utf-8") as dosya:
            if yaml.safe_load(dosya) != kullanilan_ayarlar:
                raise ValueError("Klasördeki öznitelikler başka ayarlarla çıkarılmış: "
                                 + str(ayar_yolu) + ". Klasör silinmeli ya da ayar geri "
                                 "alınmalı.")
    else:
        with open(ayar_yolu, "w", encoding="utf-8") as dosya:
            yaml.safe_dump(kullanilan_ayarlar, dosya, allow_unicode=True, sort_keys=False)


# Çıkarılacak (bölüm adı, kaynak bölüm, kopya numarası) üçlülerini döndürür. Kopya 0 bozulmasız.
def cikarilacak_bolumler(secenekler, kopya_sayisi):
    if secenekler.test_kumeleri:
        return [(bolum, bolum, 0) for bolum in TEST_BOLUMLERI]
    if not secenekler.bozulmali:
        return [(bolum, bolum, 0) for bolum in EGITIM_BOLUMLERI]
    return ([("train_bozulmali" + str(kopya), "train", kopya)
             for kopya in range(1, kopya_sayisi + 1)] + [("val_bozulmali1", "val", 1)])


# Bir parçanın şeritlerini okuyup CLIP'ten geçirir; (video, kare, öznitelik) float16 dizi döner.
# sbi ve bozulmalar verilirse şeritler önce harmanlanır, sonra bozulur.
def parca_isle(yollar, kodlayici, ortalama, sapma, ayarlar, maske, bozulmalar=None, sbi=None):
    veri_kumesi = SeritVeriKumesi(yollar, ayarlar["boyut"], maske, bozulmalar, sbi)
    yukleyici = DataLoader(veri_kumesi, batch_size=ayarlar["video_batch"],
                           num_workers=ayarlar["is_sayisi"],
                           pin_memory=torch.cuda.is_available())
    sonuc = np.empty((len(yollar), ayarlar["kare_sayisi"], kodlayici.output_dim),
                     dtype=np.float16)
    baslangic = time.time()
    yazilan = 0
    for batch_sirasi, seritler in enumerate(yukleyici):
        video_sayisi = len(seritler)
        kareler = seritler.reshape(-1, *seritler.shape[2:])
        oznitelikler = clip_oznitelikleri(kodlayici, kareler, ortalama, sapma, len(kareler))
        sonuc[yazilan:yazilan + video_sayisi] = oznitelikler.reshape(video_sayisi,
                                                                     seritler.shape[1], -1)
        yazilan += video_sayisi
        if (batch_sirasi + 1) % ILERLEME_ARALIGI == 0:
            gecen = time.time() - baslangic
            print("   ", yazilan, "/", len(yollar), "video | geçen süre (sn):", round(gecen),
                  "| kalan (dk, tahmini):",
                  round(gecen / yazilan * (len(yollar) - yazilan) / 60, 1))
    return sonuc


# Celeb-DF train'indeki gerçek videoların yüz şeritlerinden SBI kopyalarının özniteliklerini
# çıkarır (train_sbi1, ...). Etiketler sahte, alt küme ve üretici "sbi"; harmanlama ve (varsa)
# bozulma parametreleri bilgi tablosuna yazılır.
def sbi_kopyalarini_cikar(secenekler, clip_ayarlari, ayarlar, modeller):
    sbi_ayarlari = clip_ayarlari["sbi"]
    cikti_klasoru = (ISLENMIS_VERI_KLASORU / "video" / ("clip" + ("_deneme" if secenekler.sinir
                                                                  else "")) / "yuz")
    cikti_klasoru.mkdir(parents=True, exist_ok=True)
    ayarlari_denetle(cikti_klasoru, {"model": clip_ayarlari["model"], "maske": 0,
                                     "boyut": ayarlar["boyut"]})
    ayarlari_denetle(cikti_klasoru, {"sbi": sbi_ayarlari, "bozulma": clip_ayarlari["bozulma"]},
                     "sbi_ayarlari.yaml")
    videolar = videolari_oku("yuz")
    parca = videolar[(videolar["veri_seti"] == "celebdf_v2") & (videolar["bolum"] == "train")
                     & (videolar["etiket"] == ETIKET_GERCEK)].reset_index(drop=True)
    if secenekler.sinir:
        parca = parca.head(secenekler.sinir)
    yollar = [SERIT_KLASORLERI["yuz"] / "celebdf_v2" / (dosya_id + ".jpg")
              for dosya_id in parca["dosya_id"]]
    for kopya in range(1, sbi_ayarlari["kopya_sayisi"] + 1):
        on_ek = "celebdf_v2_train_sbi" + str(kopya)
        if (cikti_klasoru / (on_ek + "_X.npy")).exists():
            print("yuz", on_ek, "zaten var, atlanıyor")
            continue
        print("yuz", on_ek, "|", len(parca), "video")
        sbi = [sbi_parametreleri(sbi_ureteci(dosya_id, kopya), sbi_ayarlari)
               for dosya_id in parca["dosya_id"]]
        bilgi = parca[BILGI_SUTUNLARI].assign(etiket=ETIKET_SAHTE, alt_kume="sbi", uretici="sbi")
        for ad in ["frekans", "oran"]:
            bilgi["sbi_" + ad] = [parametreler[ad] for parametreler in sbi]
        bozulmalar = None
        if kopya in sbi_ayarlari["bozulmali_kopyalar"]:
            bozulmalar = [bozulma_parametreleri(bozulma_ureteci(dosya_id, kopya),
                                                clip_ayarlari["bozulma"])
                          for dosya_id in parca["dosya_id"]]
            for ad in BOZULMA_ADLARI:
                bilgi[ad] = [bozulma[ad] for bozulma in bozulmalar]
        baslangic = time.time()
        oznitelikler = parca_isle(yollar, *modeller, ayarlar, 0, bozulmalar, sbi)
        sure = time.time() - baslangic
        np.save(cikti_klasoru / (on_ek + "_X.npy"), oznitelikler)
        bilgi.to_csv(cikti_klasoru / (on_ek + "_bilgi.csv"), index=False)
        print("   ", oznitelikler.shape, "| süre (sn):", round(sure, 1), "| kare başına (ms):",
              round(1000 * sure / max(1, oznitelikler.shape[0] * oznitelikler.shape[1]), 2))


# Ayarları okur; seçilen her kaynak, veri seti ve bölüm için öznitelikleri çıkarıp kaydeder.
def main():
    secenekler = secenekleri_oku()
    clip_ayarlari = ayar_yukle("video_clip.yaml")
    kare_ayarlari = ayar_yukle("video_veri.yaml")["kareler"]
    ayarlar = {"boyut": kare_ayarlari["boyut"], "kare_sayisi": kare_ayarlari["kare_sayisi"],
               **clip_ayarlari["cikarma"]}
    kaynaklar = [secenekler.kaynak] if secenekler.kaynak else list(SERIT_KLASORLERI)
    if sum([secenekler.test_kumeleri, secenekler.bozulmali, secenekler.sbi]) > 1:
        raise ValueError("--test-kumeleri, --bozulmali ve --sbi birlikte kullanılamaz.")
    if secenekler.veri_seti == VERI_SETI:
        if not secenekler.test_kumeleri:
            raise ValueError("Gerçek dünya kümesi yalnızca test bölümü: --test-kumeleri gerekli.")
        kapanisi_sart_kos()
    veri_setleri = [secenekler.veri_seti] if secenekler.veri_seti else VERI_SETLERI
    bozulma_ayarlari = clip_ayarlari["bozulma"]
    bolumler = cikarilacak_bolumler(secenekler, bozulma_ayarlari["kopya_sayisi"])
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    if cihaz == "cpu":
        print("UYARI: CUDA bulunamadı, işlemcide çok yavaş çalışır.")

    kodlayici, ortalama, sapma = clip_yukle(clip_ayarlari["model"]["ad"],
                                            clip_ayarlari["model"]["agirliklar"], cihaz)
    klasor_adi = "clip" + ("_deneme" if secenekler.sinir else "")
    if secenekler.sbi:
        print("Model:", clip_ayarlari["model"]["ad"], clip_ayarlari["model"]["agirliklar"],
              "| cihaz:", cihaz, "| SBI kopyaları")
        sbi_kopyalarini_cikar(secenekler, clip_ayarlari, ayarlar, (kodlayici, ortalama, sapma))
        print("Öznitelikler kaydedildi:", ISLENMIS_VERI_KLASORU / "video" / klasor_adi)
        return
    print("Model:", clip_ayarlari["model"]["ad"], clip_ayarlari["model"]["agirliklar"],
          "| cihaz:", cihaz, "| bölümler:", [bolum for bolum, _, _ in bolumler])

    for kaynak in kaynaklar:
        # Maske yalnızca tam karelere; yüz kırpıntısında filigran yok (KARARLAR.md 22).
        maske = kare_ayarlari["filigran_maskesi"] if kaynak == "kare" else 0
        cikti_klasoru = ISLENMIS_VERI_KLASORU / "video" / klasor_adi / kaynak
        cikti_klasoru.mkdir(parents=True, exist_ok=True)
        ayarlari_denetle(cikti_klasoru, {"model": clip_ayarlari["model"], "maske": maske,
                                         "boyut": ayarlar["boyut"]})
        if secenekler.bozulmali:
            ayarlari_denetle(cikti_klasoru, bozulma_ayarlari, "bozulma_ayarlari.yaml")
        videolar = videolari_oku(kaynak, secenekler.veri_seti)
        for veri_seti in veri_setleri:
            for bolum, kaynak_bolum, kopya in bolumler:
                on_ek = veri_seti + "_" + bolum
                if (cikti_klasoru / (on_ek + "_X.npy")).exists():
                    print(kaynak, on_ek, "zaten var, atlanıyor")
                    continue
                parca = videolar[(videolar["veri_seti"] == veri_seti)
                                 & (videolar["bolum"] == kaynak_bolum)].reset_index(drop=True)
                if secenekler.sinir:
                    parca = parca.head(secenekler.sinir)
                if parca.empty:
                    print(kaynak, on_ek, "| video yok, atlanıyor")
                    continue
                print(kaynak, on_ek, "|", len(parca), "video")
                yollar = [SERIT_KLASORLERI[kaynak] / veri_seti / (dosya_id + ".jpg")
                          for dosya_id in parca["dosya_id"]]
                bilgi = parca[BILGI_SUTUNLARI].copy()
                bozulmalar = None
                if kopya > 0:
                    bozulmalar = [bozulma_parametreleri(bozulma_ureteci(dosya_id, kopya),
                                                        bozulma_ayarlari)
                                  for dosya_id in parca["dosya_id"]]
                    for ad in BOZULMA_ADLARI:
                        bilgi[ad] = [bozulma[ad] for bozulma in bozulmalar]
                baslangic = time.time()
                oznitelikler = parca_isle(yollar, kodlayici, ortalama, sapma, ayarlar, maske,
                                          bozulmalar)
                sure = time.time() - baslangic
                np.save(cikti_klasoru / (on_ek + "_X.npy"), oznitelikler)
                bilgi.to_csv(cikti_klasoru / (on_ek + "_bilgi.csv"), index=False)
                print("   ", oznitelikler.shape, "| süre (sn):", round(sure, 1),
                      "| kare başına (ms):",
                      round(1000 * sure / (len(parca) * ayarlar["kare_sayisi"]), 2))

    print("Öznitelikler kaydedildi:", ISLENMIS_VERI_KLASORU / "video" / klasor_adi)


if __name__ == "__main__":
    main()
