"""Video tablolarındaki her videodan yüz şeridi çıkarır ve veri/islenmis/video/yuzler/ altına
kaydeder (PLAN.md 4.4, ayarlar: video_veri.yaml → yuzler).

Yüzler, kare şeritleriyle aynı 16 andan ama kırpılmamış karelerden alınır (OpenCV YuNet); en büyük
yüz 1,3 kat payla kare olarak kırpılıp 224'e getirilir. 16 karenin en az 8'inde yüz bulunamayan
video yüzsüz sayılır, şeridi çıkarılmaz. Model ilk çalıştırmada indirilir (modeller/yuz/). Şeridi
olan video atlanır; yarıda kalan çalıştırma kaldığı yerden sürer. Her videonun durumu
veri/ara/video/yuz_bilgileri.csv'ye yazılır; özet, yüz bulunma oranını alt küme ve etiket başına
verir (yüzün olup olmaması da sınıfla ilişkili bir kısayol olabilir). Önce araclar/kare_cikar.py
çalıştırılır.

Kullanım (proje kökünden):
    python araclar/yuz_cikar.py --sinir 200
    python araclar/yuz_cikar.py
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from deepfake_tespit.ayar import (
    ARA_VERI_KLASORU,
    ISLENMIS_VERI_KLASORU,
    MODEL_KLASORU,
    TOHUM,
    VERI_KOKU,
    ayar_yukle,
)
from deepfake_tespit.veri_isleme.video.kareler import durum_tablosu_adi, satir_araligi
from deepfake_tespit.veri_isleme.video.yuzler import videonun_yuzlerini_isle, yuz_modelini_hazirla

TABLO_KLASORU = ARA_VERI_KLASORU / "video"
YUZ_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "yuzler"
MODEL_YOLU = MODEL_KLASORU / "yuz" / "face_detection_yunet_2023mar.onnx"
VERI_SETLERI = ["celebdf_v2", "genvideo"]
# Gerçek dünya kümesi yalnızca --veri-seti ile ayrı işlenir (tablosu gercek_dunya_kontrol.py'den).
GERCEK_DUNYA = "gercek_dunya"
ILERLEME_ARALIGI = 2000
PAKET_BUYUKLUGU = 16


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Videolardan yüz şeritleri çıkarır.")
    ayristirici.add_argument("--sinir", type=int,
                             help="Her veri setinden rastgele en fazla N video (deneme için).")
    ayristirici.add_argument("--veri-seti", choices=VERI_SETLERI + [GERCEK_DUNYA],
                             help="Yalnızca bu veri seti; kare ve yüz durum tabloları veri setinin "
                                  "adıyla ayrı (ör. yuz_bilgileri_gercek_dunya.csv).")
    ayristirici.add_argument("--is-sayisi", type=int,
                             help="Paralel işlem sayısı; verilmezse video_veri.yaml'daki değer.")
    return ayristirici.parse_args()


# Kare şeridi çıkarılmış videolar için görevleri hazırlar (kare şeridi olmayan video, ör. bozuk
# çözünürlüklü, yüz için de atlanır); yüz şeridi zaten olanların sonucunu ayrı döndürür.
def gorevleri_hazirla(tablo, kare_durumlari, kare_ayarlari, yuz_ayarlari):
    kare_tamam = set(kare_durumlari.loc[kare_durumlari["durum"] == "tamam", "dosya_id"])
    gorevler = []
    hazir_sonuclar = []
    for satir in tablo.to_dict("records"):
        cikti = YUZ_KLASORU / satir["veri_seti"] / (satir["dosya_id"] + ".jpg")
        if satir["dosya_id"] not in kare_tamam:
            hazir_sonuclar.append({"dosya_id": satir["dosya_id"], "durum": "kare_yok"})
        elif cikti.exists():
            hazir_sonuclar.append({"dosya_id": satir["dosya_id"], "durum": "tamam"})
        else:
            gorevler.append({"dosya_id": satir["dosya_id"], "yol": VERI_KOKU / satir["yol"],
                             "cikti": cikti, "sure_sn": satir["sure_sn"],
                             "kare_ayarlari": kare_ayarlari, "yuz_ayarlari": yuz_ayarlari,
                             "model_yolu": MODEL_YOLU, "aralik": satir_araligi(satir)})
    return gorevler, hazir_sonuclar


# Görevleri paralel işler, ilerlemeyi yazar ve sonuçları döndürür.
def gorevleri_isle(gorevler, is_sayisi):
    sonuclar = []
    baslangic = time.time()
    with ProcessPoolExecutor(max_workers=is_sayisi) as havuz:
        for sira, sonuc in enumerate(havuz.map(videonun_yuzlerini_isle, gorevler,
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


# Alt küme ve etiket başına video sayısını, yüz şeridi çıkan videoların payını ve yüzlü videolarda
# ortalama yüz oranını yazdırır.
def ozet_yaz(sonuclar):
    islenen = sonuclar[sonuclar["durum"] != "kare_yok"]
    ozet = islenen.groupby(["alt_kume", "etiket"]).agg(
        video=("dosya_id", "size"),
        yuzlu_pay=("durum", lambda durumlar: round((durumlar == "tamam").mean(), 3)),
        yuz_orani=("yuz_orani", lambda oranlar: round(oranlar.mean(), 3)),
    )
    print(ozet.to_string())
    print("Durumlar:", sonuclar["durum"].value_counts().to_dict(), "\n")


# Modeli hazırlar, tabloları okur, istenirse alt küme alır, yüzleri çıkarır ve durumları kaydeder.
def main():
    secenekler = secenekleri_oku()
    ayarlar = ayar_yukle("video_veri.yaml")
    yuz_ayarlari = ayarlar["yuzler"]
    is_sayisi = secenekler.is_sayisi or yuz_ayarlari["is_sayisi"]
    yuz_modelini_hazirla(MODEL_YOLU, yuz_ayarlari["model_adresi"], yuz_ayarlari["model_sha256"])
    kare_durumu_adi = durum_tablosu_adi("kare_bilgileri", secenekler.veri_seti)
    kare_durumlari = pd.read_csv(TABLO_KLASORU / kare_durumu_adi)

    durumlar = []
    for veri_seti in [secenekler.veri_seti] if secenekler.veri_seti else VERI_SETLERI:
        tablo = pd.read_csv(TABLO_KLASORU / (veri_seti + "_tablo.csv"))
        if secenekler.sinir and secenekler.sinir < len(tablo):
            tablo = tablo.sample(n=secenekler.sinir, random_state=TOHUM)
        gorevler, hazir_sonuclar = gorevleri_hazirla(tablo, kare_durumlari, ayarlar["kareler"],
                                                     yuz_ayarlari)
        print(veri_seti, "| video:", len(tablo), "| işlenecek:", len(gorevler),
              "| atlanan ya da hazır:", len(hazir_sonuclar))
        sonuclar = pd.DataFrame(hazir_sonuclar + gorevleri_isle(gorevler, is_sayisi))
        sonuclar = tablo[["dosya_id", "veri_seti", "alt_kume", "etiket"]].merge(sonuclar,
                                                                                on="dosya_id")
        if "yuz_orani" not in sonuclar:
            sonuclar["yuz_orani"] = float("nan")
        ozet_yaz(sonuclar)
        durumlar.append(sonuclar)

    # Denemede asıl durum tablosunun üzerine yazılmaz.
    durum_yolu = TABLO_KLASORU / durum_tablosu_adi("yuz_bilgileri", secenekler.veri_seti,
                                                   bool(secenekler.sinir))
    pd.concat(durumlar).to_csv(durum_yolu, index=False)
    print("Yüz şeritleri:", YUZ_KLASORU)
    print("Durumlar:", durum_yolu)


if __name__ == "__main__":
    main()
