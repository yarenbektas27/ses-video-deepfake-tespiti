"""Video tablolarındaki her videodan eşit zaman aralıklı kareler alır ve
veri/islenmis/video/kareler/ altına video başına bir JPEG şeridi olarak kaydeder (PLAN.md 4.3,
ayarlar: video_veri.yaml → kareler).

Biçim tuzağına karşı (KARARLAR.md 17) bütün videolara aynı işlem uygulanır: kareler 2–4 saniyelik
rastgele bir pencereden alınır, kısa kenar 224'e getirilip ortadan kırpılır, hepsi aynı JPEG
kalitesiyle yazılır. Kısa kenarı çok küçük ya da karesi çok az olan videolar atlanır. Şeridi olan
video atlanır; yarıda kalan çalıştırma kaldığı yerden sürer. Her videonun durumu
veri/ara/video/kare_bilgileri.csv'ye yazılır. Önce araclar/video_hazirla.py çalıştırılır.

Kullanım (proje kökünden):
    python araclar/kare_cikar.py --sinir 200
    python araclar/kare_cikar.py
    python araclar/kare_cikar.py --veri-seti msrvtt     (ayrı işlenen veri seti)
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from deepfake_tespit.ayar import (
    ARA_VERI_KLASORU,
    ISLENMIS_VERI_KLASORU,
    TOHUM,
    VERI_KOKU,
    ayar_yukle,
)
from deepfake_tespit.veri_isleme.video.kareler import (
    durum_tablosu_adi,
    pencere_satiri,
    satir_araligi,
    videoyu_isle,
)
from deepfake_tespit.veri_isleme.video.serit_tablosu import AYRI_VERI_SETLERI

TABLO_KLASORU = ARA_VERI_KLASORU / "video"
KARE_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "kareler"
VERI_SETLERI = ["celebdf_v2", "genvideo"]
ILERLEME_ARALIGI = 2000
# Paralel işlemlere görevler bu büyüklükte paketler hâlinde verilir.
PAKET_BUYUKLUGU = 16


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Videolardan kare şeritleri çıkarır.")
    ayristirici.add_argument("--sinir", type=int,
                             help="Her veri setinden rastgele en fazla N video (deneme için).")
    ayristirici.add_argument("--veri-seti", choices=VERI_SETLERI + AYRI_VERI_SETLERI,
                             help="Yalnızca bu veri seti; durum tablosu veri setinin adıyla ayrı "
                                  "yazılır (ör. kare_bilgileri_gercek_dunya.csv).")
    ayristirici.add_argument("--is-sayisi", type=int,
                             help="Paralel işlem sayısı; verilmezse video_veri.yaml'daki değer.")
    return ayristirici.parse_args()


# Kısa kenarı çok küçük ya da karesi çok az olan videoların atlanma nedenini, ötekiler için boş
# metin döndürür.
def atlama_nedeni(satir, ayarlar):
    if min(satir["genislik"], satir["yukseklik"]) < ayarlar["en_kucuk_kenar"]:
        return "kucuk_cozunurluk"
    if satir["kare_sayisi"] < ayarlar["en_az_kare"]:
        return "az_kare"
    return ""


# Tablodaki videolar için görevleri hazırlar; atlanacak ve şeridi zaten olan videoların sonuçlarını
# ayrı döndürür.
def gorevleri_hazirla(tablo, ayarlar):
    gorevler = []
    hazir_sonuclar = []
    for satir in tablo.to_dict("records"):
        cikti = KARE_KLASORU / satir["veri_seti"] / (satir["dosya_id"] + ".jpg")
        neden = atlama_nedeni(satir, ayarlar)
        if neden:
            hazir_sonuclar.append({"dosya_id": satir["dosya_id"], "durum": neden})
        elif cikti.exists():
            hazir_sonuclar.append({**pencere_satiri(satir["dosya_id"], satir["sure_sn"], ayarlar,
                                                    satir_araligi(satir)),
                                   "durum": "tamam"})
        else:
            gorevler.append({"dosya_id": satir["dosya_id"], "yol": VERI_KOKU / satir["yol"],
                             "cikti": cikti, "sure_sn": satir["sure_sn"], "ayarlar": ayarlar,
                             "aralik": satir_araligi(satir)})
    return gorevler, hazir_sonuclar


# Görevleri paralel işler, ilerlemeyi yazar ve sonuçları döndürür.
def gorevleri_isle(gorevler, is_sayisi):
    sonuclar = []
    baslangic = time.time()
    with ProcessPoolExecutor(max_workers=is_sayisi) as havuz:
        for sira, sonuc in enumerate(havuz.map(videoyu_isle, gorevler,
                                               chunksize=PAKET_BUYUKLUGU), 1):
            sonuclar.append(sonuc)
            if sira % ILERLEME_ARALIGI == 0:
                print("  ", sira, "/", len(gorevler), "| süre (dk):",
                      round((time.time() - baslangic) / 60, 1))
    sure = time.time() - baslangic
    if gorevler:
        print("   süre (dk):", round(sure / 60, 1), "| video başına (ms):",
              round(1000 * sure / len(gorevler), 1))
    return sonuclar


# Tabloları okur, istenirse alt küme alır, kareleri çıkarır ve durum tablosunu kaydeder.
def main():
    secenekler = secenekleri_oku()
    ayarlar = ayar_yukle("video_veri.yaml")["kareler"]
    is_sayisi = secenekler.is_sayisi or ayarlar["is_sayisi"]
    durumlar = []
    for veri_seti in [secenekler.veri_seti] if secenekler.veri_seti else VERI_SETLERI:
        tablo = pd.read_csv(TABLO_KLASORU / (veri_seti + "_tablo.csv"))
        if secenekler.sinir and secenekler.sinir < len(tablo):
            tablo = tablo.sample(n=secenekler.sinir, random_state=TOHUM)
        gorevler, hazir_sonuclar = gorevleri_hazirla(tablo, ayarlar)
        print(veri_seti, "| video:", len(tablo), "| işlenecek:", len(gorevler),
              "| atlanan ya da hazır:", len(hazir_sonuclar))
        sonuclar = pd.DataFrame(hazir_sonuclar + gorevleri_isle(gorevler, is_sayisi))
        sonuclar = tablo[["dosya_id", "veri_seti", "etiket"]].merge(sonuclar, on="dosya_id")
        print(pd.crosstab(sonuclar["durum"], sonuclar["etiket"]).to_string(), "\n")
        durumlar.append(sonuclar)

    # Denemede asıl durum tablosunun üzerine yazılmaz.
    durum_yolu = TABLO_KLASORU / durum_tablosu_adi("kare_bilgileri", secenekler.veri_seti,
                                                   bool(secenekler.sinir))
    pd.concat(durumlar).to_csv(durum_yolu, index=False)
    print("Kare şeritleri:", KARE_KLASORU)
    print("Durumlar:", durum_yolu)


if __name__ == "__main__":
    main()
