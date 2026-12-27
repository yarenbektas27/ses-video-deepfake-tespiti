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
küme kapatıldıktan sonra çıkarılır (gercek_dunya_kontrol.py --kapat). MSR-VTT (--veri-seti
msrvtt) eğitimde kullanılmayan bir gerçek video kaynağı; bütün videoları val bölümünde
(PLAN.md 5.8g). Kinetics (--veri-seti kinetics) eğitime eklenebilecek ikinci bir gerçek video
kaynağı; train ve val bölümleri kendi tablosunda, --bozulmali ile bozulmalı kopyaları da çıkarılır.

--bozulmali ile train'in bozulmalı kopyaları (train_bozulmali1, ...) ve val'in bir bozulmalı
kopyası (val_bozulmali1) çıkarılır (PLAN.md 5.2). Şeritler CLIP'ten önce bozulur
(veri_isleme/video/bozulmalar.py), ayarlar video_clip.yaml'da (bozulma). Her videonun bozulma
parametreleri bilgi tablosuna yazılır.

--ara-katmanlar ile kodlayıcının son çıktısı yerine blok gruplarının ortalamaları çıkarılır
(PLAN.md 5.8c; gruplar video_clip.yaml'da, ara_katmanlar). Her grup kendi klasörüne yazılır:
veri/islenmis/video/clip_ara_<grup>/<kare|yuz>/, dosya adları ve bölümler aynı; öznitelik boyutu
kodlayıcının genişliği (ViT-B/16'da 768). Bütün gruplar tek geçişte hesaplanır; parça ancak bütün
grupların dosyası varsa atlanır. --bozulmali ve --veri-seti ile birlikte kullanılabilir, --sbi ile
kullanılamaz.

--sbi ile Celeb-DF train'indeki gerçek videoların yüz şeritlerinden Self-Blended Images
kopyaları (train_sbi1, ...) çıkarılır (PLAN.md 5.3, veri_isleme/video/sbi.py); etiketleri sahte,
alt kümeleri "sbi". Ayarlar video_clip.yaml'da (sbi); listedeki kopyalar ayrıca bozulur.

Kullanım (proje kökünden):
    python araclar/clip_oznitelik_cikar.py                    (kare ve yüz, train ve val)
    python araclar/clip_oznitelik_cikar.py --kaynak yuz       (yalnızca yüz şeritleri)
    python araclar/clip_oznitelik_cikar.py --sinir 64         (süre ölçmek için kısa deneme)
    python araclar/clip_oznitelik_cikar.py --test-kumeleri    (yalnızca son ölçümde)
    python araclar/clip_oznitelik_cikar.py --veri-seti gercek_dunya --test-kumeleri
    python araclar/clip_oznitelik_cikar.py --veri-seti msrvtt
    python araclar/clip_oznitelik_cikar.py --veri-seti kinetics --bozulmali
    python araclar/clip_oznitelik_cikar.py --bozulmali        (bozulmalı kopyalar)
    python araclar/clip_oznitelik_cikar.py --sbi              (SBI kopyaları)
    python araclar/clip_oznitelik_cikar.py --ara-katmanlar    (blok grupları, train ve val)
    python araclar/clip_oznitelik_cikar.py --ara-katmanlar --bozulmali
    python araclar/clip_oznitelik_cikar.py --ara-katmanlar --veri-seti msrvtt
"""

import argparse
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from deepfake_tespit.ayar import (
    ETIKET_GERCEK,
    ETIKET_SAHTE,
    ISLENMIS_VERI_KLASORU,
    ayar_yukle,
)
from deepfake_tespit.oznitelikler.clip_oznitelik import (
    ARA_KLASOR_ON_EKI,
    SON_CIKTI_KLASORU,
    clip_ara_oznitelikleri,
    clip_oznitelikleri,
    clip_yukle,
    gruplari_denetle,
)
from deepfake_tespit.veri_isleme.video.bozulmalar import (
    BOZULMA_ADLARI,
    bozulma_parametreleri,
    bozulma_ureteci,
)
from deepfake_tespit.veri_isleme.video.gercek_dunya import VERI_SETI, kapanisi_sart_kos
from deepfake_tespit.veri_isleme.video.sbi import sbi_parametreleri, sbi_ureteci
from deepfake_tespit.veri_isleme.video.serit_tablosu import (
    AYRI_VERI_SETLERI,
    SERIT_KLASORLERI,
    serit_yollari,
    seritli_videolar,
)
from deepfake_tespit.veri_isleme.video.veri_kumesi import SeritVeriKumesi

VERI_SETLERI = ["celebdf_v2", "genvideo"]
EGITIM_BOLUMLERI = ["train", "val"]
TEST_BOLUMLERI = ["test"]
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
    ayristirici.add_argument("--ara-katmanlar", action="store_true",
                             help="Son çıktı yerine blok gruplarının ortalamalarını çıkarır "
                                  "(video_clip.yaml, ara_katmanlar); her grup clip_ara_<grup> "
                                  "klasörüne yazılır.")
    ayristirici.add_argument("--veri-seti", choices=VERI_SETLERI + AYRI_VERI_SETLERI,
                             help="Yalnızca bu veri seti. gercek_dunya yalnızca --test-kumeleri "
                                  "ile ve küme kapatıldıktan sonra; msrvtt'nin bütün videoları "
                                  "val bölümünde, kinetics'in bölümleri kendi tablosunda.")
    return ayristirici.parse_args()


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
# sbi ve bozulmalar verilirse şeritler önce harmanlanır, sonra bozulur. gruplar verilirse son
# çıktı yerine blok gruplarının ortalamaları hesaplanır ve {grup adı: dizi} döner.
def parca_isle(yollar, kodlayici, ortalama, sapma, ayarlar, maske, bozulmalar=None, sbi=None,
               gruplar=None):
    veri_kumesi = SeritVeriKumesi(yollar, ayarlar["boyut"], maske, bozulmalar, sbi)
    yukleyici = DataLoader(veri_kumesi, batch_size=ayarlar["video_batch"],
                           num_workers=ayarlar["is_sayisi"],
                           pin_memory=torch.cuda.is_available())
    if gruplar is None:
        boyutlar = {None: kodlayici.output_dim}
    else:
        boyutlar = {ad: kodlayici.transformer.width for ad in gruplar}
    sonuc = {ad: np.empty((len(yollar), ayarlar["kare_sayisi"], boyut), dtype=np.float16)
             for ad, boyut in boyutlar.items()}
    baslangic = time.time()
    yazilan = 0
    for batch_sirasi, seritler in enumerate(yukleyici):
        video_sayisi = len(seritler)
        kareler = seritler.reshape(-1, *seritler.shape[2:])
        if gruplar is None:
            oznitelikler = {None: clip_oznitelikleri(kodlayici, kareler, ortalama, sapma,
                                                     len(kareler))}
        else:
            oznitelikler = clip_ara_oznitelikleri(kodlayici, kareler, ortalama, sapma,
                                                  len(kareler), gruplar)
        for ad, degerler in oznitelikler.items():
            sonuc[ad][yazilan:yazilan + video_sayisi] = degerler.reshape(video_sayisi,
                                                                         seritler.shape[1], -1)
        yazilan += video_sayisi
        if (batch_sirasi + 1) % ILERLEME_ARALIGI == 0:
            gecen = time.time() - baslangic
            print("   ", yazilan, "/", len(yollar), "video | geçen süre (sn):", round(gecen),
                  "| kalan (dk, tahmini):",
                  round(gecen / yazilan * (len(yollar) - yazilan) / 60, 1))
    return sonuc[None] if gruplar is None else sonuc


# Celeb-DF train'indeki gerçek videoların yüz şeritlerinden SBI kopyalarının özniteliklerini
# çıkarır (train_sbi1, ...). Etiketler sahte, alt küme ve üretici "sbi"; harmanlama ve (varsa)
# bozulma parametreleri bilgi tablosuna yazılır.
def sbi_kopyalarini_cikar(secenekler, clip_ayarlari, ayarlar, modeller):
    sbi_ayarlari = clip_ayarlari["sbi"]
    cikti_klasoru = (ISLENMIS_VERI_KLASORU / "video"
                     / (SON_CIKTI_KLASORU + ("_deneme" if secenekler.sinir else "")) / "yuz")
    cikti_klasoru.mkdir(parents=True, exist_ok=True)
    ayarlari_denetle(cikti_klasoru, {"model": clip_ayarlari["model"], "maske": 0,
                                     "boyut": ayarlar["boyut"]})
    ayarlari_denetle(cikti_klasoru, {"sbi": sbi_ayarlari, "bozulma": clip_ayarlari["bozulma"]},
                     "sbi_ayarlari.yaml")
    videolar = seritli_videolar("yuz")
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


# Bir kaynağın çıktı klasörlerini döndürür: son çıktı için {None: clip/<kaynak>}, ara katmanlar
# için {grup adı: clip_ara_<grup>/<kaynak>}. Deneme çalıştırmasında klasör adlarına _deneme eklenir.
def cikti_klasorleri(kaynak, gruplar, deneme):
    ek = "_deneme" if deneme else ""
    if gruplar is None:
        return {None: ISLENMIS_VERI_KLASORU / "video" / (SON_CIKTI_KLASORU + ek) / kaynak}
    return {ad: ISLENMIS_VERI_KLASORU / "video" / (ARA_KLASOR_ON_EKI + ad + ek) / kaynak
            for ad in gruplar}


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
    if secenekler.sbi and secenekler.ara_katmanlar:
        raise ValueError("--ara-katmanlar ve --sbi birlikte kullanılamaz.")
    gruplar = clip_ayarlari["ara_katmanlar"] if secenekler.ara_katmanlar else None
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
    if gruplar is not None:
        gruplari_denetle(gruplar, len(kodlayici.transformer.resblocks))
    if secenekler.sbi:
        print("Model:", clip_ayarlari["model"]["ad"], clip_ayarlari["model"]["agirliklar"],
              "| cihaz:", cihaz, "| SBI kopyaları")
        sbi_kopyalarini_cikar(secenekler, clip_ayarlari, ayarlar, (kodlayici, ortalama, sapma))
        print("Öznitelikler kaydedildi:",
              cikti_klasorleri("yuz", None, secenekler.sinir)[None].parent)
        return
    print("Model:", clip_ayarlari["model"]["ad"], clip_ayarlari["model"]["agirliklar"],
          "| cihaz:", cihaz, "| bölümler:", [bolum for bolum, _, _ in bolumler],
          "| ara katman grupları:", gruplar if gruplar else "yok")

    for kaynak in kaynaklar:
        # Maske yalnızca tam karelere; yüz kırpıntısında filigran yok (KARARLAR.md 22).
        maske = kare_ayarlari["filigran_maskesi"] if kaynak == "kare" else 0
        klasorler = cikti_klasorleri(kaynak, gruplar, secenekler.sinir)
        for grup, cikti_klasoru in klasorler.items():
            cikti_klasoru.mkdir(parents=True, exist_ok=True)
            kullanilan = {"model": clip_ayarlari["model"], "maske": maske,
                          "boyut": ayarlar["boyut"]}
            if grup is not None:
                kullanilan["bloklar"] = list(gruplar[grup])
            ayarlari_denetle(cikti_klasoru, kullanilan)
            if secenekler.bozulmali:
                ayarlari_denetle(cikti_klasoru, bozulma_ayarlari, "bozulma_ayarlari.yaml")
        videolar = seritli_videolar(kaynak, secenekler.veri_seti)
        for veri_seti in veri_setleri:
            for bolum, kaynak_bolum, kopya in bolumler:
                on_ek = veri_seti + "_" + bolum
                if all((klasor / (on_ek + "_X.npy")).exists() for klasor in klasorler.values()):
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
                yollar = serit_yollari(parca, kaynak)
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
                                          bozulmalar, gruplar=gruplar)
                sure = time.time() - baslangic
                if gruplar is None:
                    oznitelikler = {None: oznitelikler}
                for grup, cikti_klasoru in klasorler.items():
                    np.save(cikti_klasoru / (on_ek + "_X.npy"), oznitelikler[grup])
                    bilgi.to_csv(cikti_klasoru / (on_ek + "_bilgi.csv"), index=False)
                print("   ", oznitelikler[next(iter(klasorler))].shape, "| süre (sn):",
                      round(sure, 1), "| kare başına (ms):",
                      round(1000 * sure / (len(parca) * ayarlar["kare_sayisi"]), 2))

    for klasor in cikti_klasorleri("kare", gruplar, secenekler.sinir).values():
        print("Öznitelikler kaydedildi:", klasor.parent)


if __name__ == "__main__":
    main()
