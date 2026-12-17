"""Dondurulmuş XLS-R'dan ses kayıtlarının temsillerini çıkarır (Faz 3B, Colab).

Her kayıt Faz 2'deki gibi ön işlenir (16 kHz, sessizlik kırpma, normalize, 4 sn). ASVspoof'ta
kaydın başından kesilen tek bir pencere, In-the-Wild'da kaydın tamamını kapsayan pencereler
kullanılır (Faz 3'teki pencereli değerlendirmeyle aynı); pencere temsillerinin ortalaması kaydın
temsili olur. Train'in bozulmalı kopyaları da çıkarılır, böylece klasik modeller "temiz ses =
gerçek" kısayolunu öğrenemez. Ayarlar: ayarlar/ses_xlsr.yaml.

Her parça veri/islenmis/ses/xlsr/ altında ayrı dosyalara yazılır; dosyası zaten olan parça
atlanır. Colab oturumu koparsa script yeniden çalıştırıldığında kaldığı parçadan devam eder.

Kullanım (proje kökünden):
    python araclar/ssl_oznitelik_cikar.py --sinir 500     (süre ölçmek için kısa deneme)
    python araclar/ssl_oznitelik_cikar.py                 (train, bozulmalı kopyalar, dev,
                                                           In-the-Wild geliştirme yarısı)
    python araclar/ssl_oznitelik_cikar.py --test-kumeleri (ASVspoof eval ve In-the-Wild test
                                                           yarısı; yalnızca son ölçüm için)
"""

import argparse
import os
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from deepfake_tespit.ayar import ISLENMIS_VERI_KLASORU, ayar_yukle
from deepfake_tespit.oznitelikler.ssl_oznitelik import temsil_cikar, xlsr_yukle
from deepfake_tespit.veri_isleme.bolme import itw_yarisi_sec
from deepfake_tespit.veri_isleme.ses.on_isleme import pencere_ortalamasi
from deepfake_tespit.veri_isleme.ses.veri_kumesi import (
    TemsilVeriKumesi,
    pencereleri_birlestir,
    tablo_oku,
)

CIKTI_KLASORU = ISLENMIS_VERI_KLASORU / "ses" / "xlsr"

# (parça adı, veri seti, bölüm, In-the-Wild yarısı, pencereli mi)
GELISTIRME_PARCALARI = [
    ("asvspoof2019_train", "asvspoof2019", "train", None, False),
    ("asvspoof2019_dev", "asvspoof2019", "dev", None, False),
    ("in_the_wild_gelistirme", "in_the_wild", "test", "gelistirme", True),
]
TEST_PARCALARI = [
    ("asvspoof2019_eval", "asvspoof2019", "eval", None, False),
    ("in_the_wild_test", "in_the_wild", "test", "test", True),
]
# Bozulmalı kopyaları çıkarılan tek parça; modeller bununla eğitiliyor.
KOPYALANAN_PARCA = "asvspoof2019_train"
# Uzun parçalarda kaç batch'te bir ilerleme yazılacağı.
ILERLEME_ARALIGI = 100


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="XLS-R temsillerini çıkarır.")
    ayristirici.add_argument("--sinir", type=int, default=None,
                             help="Her parçadan yalnızca ilk N kaydı işler (süre ölçmek için); "
                                  "çıktı adları _deneme ile biter.")
    ayristirici.add_argument("--test-kumeleri", action="store_true",
                             help="Yalnızca ASVspoof eval ve In-the-Wild test yarısını çıkarır.")
    ayristirici.add_argument("--model", default=None,
                             help="Hugging Face model adı veya yerel klasör; verilmezse "
                                  "ses_xlsr.yaml'daki model.")
    ayristirici.add_argument("--is-sayisi", type=int, default=None,
                             help="Sesi paralel okuyan işçi sayısı; verilmezse ses_xlsr.yaml'daki.")
    return ayristirici.parse_args()


# Yapılacak işlerin listesini döndürür: (çıktı adı, veri seti, bölüm, yarı, pencereli mi, kopya).
# Kopya 0 bozulmasız temsil; 1, 2, ... train'in bozulmalı kopyaları.
def isleri_olustur(test_kumeleri, kopya_sayisi, deneme):
    isler = []
    parcalar = TEST_PARCALARI if test_kumeleri else GELISTIRME_PARCALARI
    for parca_adi, veri_seti, bolum, yari, pencereli in parcalar:
        kopyalar = range(kopya_sayisi + 1) if parca_adi == KOPYALANAN_PARCA else [0]
        for kopya_no in kopyalar:
            cikti_adi = parca_adi + ("_bozulmali" + str(kopya_no) if kopya_no else "")
            cikti_adi = cikti_adi + ("_deneme" if deneme else "")
            isler.append((cikti_adi, veri_seti, bolum, yari, pencereli, kopya_no))
    return isler


# Bir parçanın tablosunu okur; In-the-Wild'da istenen yarıyı, denemede ilk N kaydı seçer.
def parca_tablosu(veri_seti, bolum, yari, sinir):
    tablo = tablo_oku(veri_seti, bolum)
    if yari is not None:
        tablo = itw_yarisi_sec(tablo, yari)
    return tablo.head(sinir) if sinir else tablo


# Kullanılan ayarları çıktı klasörüne yazar. Klasörde başka ayarlarla çıkarılmış temsiller varsa
# durur: farklı ayarlarla çıkarılmış parçalar aynı klasörde karışmamalı.
def ayarlari_kaydet(kullanilan_ayarlar):
    ayar_yolu = CIKTI_KLASORU / "ayarlar.yaml"
    if ayar_yolu.exists():
        with open(ayar_yolu, encoding="utf-8") as dosya:
            onceki_ayarlar = yaml.safe_load(dosya)
        if onceki_ayarlar != kullanilan_ayarlar:
            raise ValueError("Klasördeki temsiller başka ayarlarla çıkarılmış: " + str(ayar_yolu)
                             + ". Klasörü silin ya da ayarları eski hâline getirin.")
        return
    with open(ayar_yolu, "w", encoding="utf-8") as dosya:
        yaml.safe_dump(kullanilan_ayarlar, dosya, allow_unicode=True, sort_keys=False)


# Bir parçadaki bütün kayıtların temsillerini (kayıt, grup sayısı, öznitelik) olarak döndürür.
def parca_isle(model, ozellik_cikarici, veri_kumesi, ornekleme_hizi, temsil_ayarlari,
               is_sayisi):
    yukleyici = DataLoader(veri_kumesi, batch_size=temsil_ayarlari["batch"],
                           num_workers=is_sayisi, collate_fn=pencereleri_birlestir)
    temsiller = []
    baslangic = time.time()
    for sira, (pencereler, pencere_sayilari) in enumerate(yukleyici, start=1):
        pencere_temsilleri = temsil_cikar(model, ozellik_cikarici, pencereler.numpy(),
                                          ornekleme_hizi, temsil_ayarlari["katman_gruplari"],
                                          temsil_ayarlari["batch"])
        temsiller.append(pencere_ortalamasi(pencere_temsilleri, pencere_sayilari)
                         .astype(np.float16))
        if sira % ILERLEME_ARALIGI == 0:
            islenen = sum(len(parca) for parca in temsiller)
            print("  ", islenen, "/", len(veri_kumesi), "kayıt |",
                  round(time.time() - baslangic), "sn")
    return np.concatenate(temsiller)


# Temsilleri, etiketleri, konuşmacıları ve dosya kimliklerini .npy dosyalarına yazar.
# Adlar oznitelik_cikar.py ile aynı düzende.
def parca_kaydet(cikti_adi, tablo, temsiller):
    np.save(CIKTI_KLASORU / (cikti_adi + "_X.npy"), temsiller)
    np.save(CIKTI_KLASORU / (cikti_adi + "_y.npy"), tablo["etiket"].to_numpy())
    np.save(CIKTI_KLASORU / (cikti_adi + "_konusmaci.npy"), tablo["konusmaci"].to_numpy(dtype=str))
    np.save(CIKTI_KLASORU / (cikti_adi + "_dosya_id.npy"), tablo["dosya_id"].to_numpy(dtype=str))


# Ayarları okur, modeli yükler ve her parçanın temsillerini çıkarıp kaydeder.
def main():
    secenekler = secenekleri_oku()
    xlsr_ayarlari = ayar_yukle("ses_xlsr.yaml")
    on_isleme_ayarlari = ayar_yukle("ses_veri.yaml")["on_isleme"]
    temsil_ayarlari = xlsr_ayarlari["temsil"]
    model_adi = secenekler.model or xlsr_ayarlari["model"]["ad"]
    is_sayisi = (temsil_ayarlari["is_sayisi"] if secenekler.is_sayisi is None
                 else secenekler.is_sayisi)
    ornekleme_hizi = on_isleme_ayarlari["ornekleme_hizi"]

    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    ayarlari_kaydet({"model": model_adi, "on_isleme": on_isleme_ayarlari,
                     "temsil": temsil_ayarlari, "bozulma": xlsr_ayarlari["bozulma"]})

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ozellik_cikarici, model = xlsr_yukle(model_adi, cihaz)
    print("Model:", model_adi, "| cihaz:", cihaz, "| işlemci çekirdeği:", os.cpu_count(),
          "| işçi:", is_sayisi)
    print("Katman grupları:", list(temsil_ayarlari["katman_gruplari"]))
    if secenekler.test_kumeleri:
        print("Test kümelerinin temsilleri çıkarılıyor; yalnızca son ölçümde (3B.8) kullanılır.")

    isler = isleri_olustur(secenekler.test_kumeleri, temsil_ayarlari["bozulmali_kopya_sayisi"],
                           secenekler.sinir is not None)
    for cikti_adi, veri_seti, bolum, yari, pencereli, kopya_no in isler:
        if (CIKTI_KLASORU / (cikti_adi + "_X.npy")).exists() and not secenekler.sinir:
            print(cikti_adi, "-> zaten var, atlandı")
            continue

        tablo = parca_tablosu(veri_seti, bolum, yari, secenekler.sinir)
        veri_kumesi = TemsilVeriKumesi(
            tablo, on_isleme_ayarlari,
            pencere_adimi_sn=temsil_ayarlari["pencere_adimi_sn"] if pencereli else None,
            bozulma_ayarlari=xlsr_ayarlari["bozulma"], kopya_no=kopya_no)
        baslangic = time.time()
        temsiller = parca_isle(model, ozellik_cikarici, veri_kumesi, ornekleme_hizi,
                               temsil_ayarlari, is_sayisi)
        sure = time.time() - baslangic
        parca_kaydet(cikti_adi, tablo, temsiller)
        print(cikti_adi, "->", temsiller.shape, "| süre (sn):", round(sure, 1),
              "| kayıt başına (ms):", round(1000 * sure / len(tablo), 1))

    print("Temsiller kaydedildi:", CIKTI_KLASORU)


if __name__ == "__main__":
    main()
