"""Video tablolarındaki her videodan yüz şeridi çıkarır ve veri/islenmis/video/yuzler/ altına
kaydeder (PLAN.md 4.4, ayarlar: video_veri.yaml → yuzler).

Yüzler, kare şeritleriyle aynı 16 andan ama kırpılmamış karelerden alınır (OpenCV YuNet); en büyük
yüz 1,3 kat payla kare olarak kırpılıp 224'e getirilir. 16 karenin en az 8'inde yüz bulunamayan
video yüzsüz sayılır, şeridi çıkarılmaz. Model ilk çalıştırmada indirilir (modeller/yuz/). Her
videonun durumu veri/ara/video/yuz_bilgileri.csv'ye yazılır; özet, yüz bulunma oranını alt küme ve
etiket başına verir (yüzün olup olmaması da sınıfla ilişkili bir kısayol olabilir). Önce
araclar/kare_cikar.py çalıştırılır.

Önceki durum tablosunda bilgileri (yüzlü kare sayısı, güven, yüz oranı) olan videolar yeniden
işlenmez, satırları taşınır; yarıda kalan çalıştırma kaldığı yerden sürer. Yüz şeridi olduğu hâlde
bilgileri eksik olan videolar (eski bir sürüm onlara yalnızca "tamam" yazıyordu) yeniden işlenir:
yeni şerit geçici bir klasöre yazılıp diskteki şeritle bayt bayt karşılaştırılır, diskteki şeridin
üzerine yazılmaz. Tek bir şerit bile farklı çıkarsa durum tablosu yazılmadan script durur
(PLAN.md 5.8e).

Kullanım (proje kökünden):
    python araclar/yuz_cikar.py --sinir 200
    python araclar/yuz_cikar.py
    python araclar/yuz_cikar.py --veri-seti msrvtt      (ayrı işlenen veri seti)
"""

import argparse
import filecmp
import tempfile
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from deepfake_tespit.ayar import (
    ARA_VERI_KLASORU,
    ISLENMIS_VERI_KLASORU,
    TOHUM,
    VERI_KOKU,
    ayar_yukle,
)
from deepfake_tespit.veri_isleme.video.kareler import durum_tablosu_adi, satir_araligi
from deepfake_tespit.veri_isleme.video.serit_tablosu import AYRI_VERI_SETLERI
from deepfake_tespit.veri_isleme.video.yuzler import (
    YUZ_MODEL_YOLU,
    onceki_satir_gecerli_mi,
    videonun_yuzlerini_isle,
    yuz_modelini_hazirla,
)

TABLO_KLASORU = ARA_VERI_KLASORU / "video"
YUZ_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "yuzler"
VERI_SETLERI = ["celebdf_v2", "genvideo"]
ILERLEME_ARALIGI = 2000
PAKET_BUYUKLUGU = 16
# Bir videonun durum tablosundaki sonuç sütunları (önceki satırlardan taşınanlar)
SONUC_SUTUNLARI = ["dosya_id", "durum", "yuzlu_kare", "ortalama_guven", "yuz_orani"]
# Durum tablosunun sütunları, yazıldıkları sırayla
DURUM_SUTUNLARI = ["dosya_id", "veri_seti", "alt_kume", "etiket", "durum", "yuzlu_kare",
                   "ortalama_guven", "yuz_orani"]
# Karşılaştırma farklı çıkarsa yazdırılan en fazla video kimliği
GOSTERILEN_FARK = 10


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Videolardan yüz şeritleri çıkarır.")
    ayristirici.add_argument("--sinir", type=int,
                             help="Her veri setinden rastgele en fazla N video (deneme için).")
    ayristirici.add_argument("--veri-seti", choices=VERI_SETLERI + AYRI_VERI_SETLERI,
                             help="Yalnızca bu veri seti; kare ve yüz durum tabloları veri setinin "
                                  "adıyla ayrı (ör. yuz_bilgileri_gercek_dunya.csv).")
    ayristirici.add_argument("--is-sayisi", type=int,
                             help="Paralel işlem sayısı; verilmezse video_veri.yaml'daki değer.")
    return ayristirici.parse_args()


# Önceki durum tablosunu okur; yoksa None döndürür. Kimlikler metin olarak okunur.
def onceki_durumlari_oku(yol):
    if not yol.exists():
        return None
    return pd.read_csv(yol, dtype={"dosya_id": str})


# Kare şeridi çıkarılmış videolar için görevleri hazırlar (kare şeridi olmayan video, ör. bozuk
# çözünürlüklü, yüz için de atlanır). Önceki durum tablosunda geçerli satırı olan videoların
# sonucu taşınır. Yüz şeridi olduğu hâlde önceki bilgisi eksik olan videonun yeni şeridi geçici
# klasöre yazılır; görevde karşılaştırılacak diskteki şerit de tutulur.
def gorevleri_hazirla(tablo, kare_durumlari, kare_ayarlari, yuz_ayarlari, onceki, gecici_klasor):
    kare_tamam = set(kare_durumlari.loc[kare_durumlari["durum"] == "tamam", "dosya_id"])
    onceki_satirlar = {}
    if onceki is not None:
        for satir in onceki.to_dict("records"):
            onceki_satirlar[(satir["veri_seti"], satir["dosya_id"])] = satir
    gorevler = []
    hazir_sonuclar = []
    for satir in tablo.to_dict("records"):
        cikti = YUZ_KLASORU / satir["veri_seti"] / (satir["dosya_id"] + ".jpg")
        eski = onceki_satirlar.get((satir["veri_seti"], satir["dosya_id"]))
        if satir["dosya_id"] not in kare_tamam:
            hazir_sonuclar.append({"dosya_id": satir["dosya_id"], "durum": "kare_yok"})
            continue
        if onceki_satir_gecerli_mi(eski, cikti.exists()):
            hazir_sonuclar.append({sutun: eski[sutun] for sutun in SONUC_SUTUNLARI
                                   if sutun in eski})
            continue
        gorev = {"dosya_id": satir["dosya_id"], "yol": VERI_KOKU / satir["yol"],
                 "cikti": cikti, "sure_sn": satir["sure_sn"],
                 "kare_ayarlari": kare_ayarlari, "yuz_ayarlari": yuz_ayarlari,
                 "model_yolu": YUZ_MODEL_YOLU, "aralik": satir_araligi(satir)}
        if cikti.exists():
            gorev["cikti"] = gecici_klasor / satir["veri_seti"] / (satir["dosya_id"] + ".jpg")
            gorev["karsilastirilacak"] = cikti
        gorevler.append(gorev)
    return gorevler, hazir_sonuclar


# Bilgisi eksik olduğu için yeniden işlenen videoların yeni şeritlerini diskteki şeritlerle bayt
# bayt karşılaştırır; karşılaştırılan sayısını ve farklı çıkanların kimliklerini döndürür. Yeni
# sonucu "tamam" olmayan video da farklı sayılır.
def seritleri_karsilastir(gorevler, sonuclar):
    durumlar = {sonuc["dosya_id"]: sonuc["durum"] for sonuc in sonuclar}
    karsilastirilanlar = [gorev for gorev in gorevler if "karsilastirilacak" in gorev]
    farkli = [gorev["dosya_id"] for gorev in karsilastirilanlar
              if durumlar[gorev["dosya_id"]] != "tamam"
              or not filecmp.cmp(gorev["cikti"], gorev["karsilastirilacak"], shallow=False)]
    return len(karsilastirilanlar), farkli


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
    yuz_modelini_hazirla(YUZ_MODEL_YOLU, yuz_ayarlari["model_adresi"], yuz_ayarlari["model_sha256"])
    kare_durumu_adi = durum_tablosu_adi("kare_bilgileri", secenekler.veri_seti)
    kare_durumlari = pd.read_csv(TABLO_KLASORU / kare_durumu_adi)

    # Denemede asıl durum tablosunun üzerine yazılmaz.
    durum_yolu = TABLO_KLASORU / durum_tablosu_adi("yuz_bilgileri", secenekler.veri_seti,
                                                   bool(secenekler.sinir))
    onceki = onceki_durumlari_oku(durum_yolu)
    durumlar = []
    with tempfile.TemporaryDirectory() as gecici:
        for veri_seti in [secenekler.veri_seti] if secenekler.veri_seti else VERI_SETLERI:
            tablo = pd.read_csv(TABLO_KLASORU / (veri_seti + "_tablo.csv"),
                                dtype={"dosya_id": str})
            if secenekler.sinir and secenekler.sinir < len(tablo):
                tablo = tablo.sample(n=secenekler.sinir, random_state=TOHUM)
            gorevler, hazir_sonuclar = gorevleri_hazirla(tablo, kare_durumlari,
                                                         ayarlar["kareler"], yuz_ayarlari,
                                                         onceki, Path(gecici))
            print(veri_seti, "| video:", len(tablo), "| işlenecek:", len(gorevler),
                  "| önceki satırı kullanılan ya da atlanan:", len(hazir_sonuclar))
            yeni_sonuclar = gorevleri_isle(gorevler, is_sayisi)
            karsilastirilan, farkli = seritleri_karsilastir(gorevler, yeni_sonuclar)
            if karsilastirilan:
                print("   bilgisi eksik olduğu için yeniden işlenen:", karsilastirilan,
                      "| şeridi diskteki şeritle aynı çıkan:", karsilastirilan - len(farkli))
            if farkli:
                raise ValueError(str(len(farkli)) + " videonun yeni yüz şeridi diskteki şeritten "
                                 "farklı; durum tablosu yazılmadı: "
                                 + ", ".join(farkli[:GOSTERILEN_FARK]))
            sonuclar = pd.DataFrame(hazir_sonuclar + yeni_sonuclar)
            sonuclar = tablo[["dosya_id", "veri_seti", "alt_kume", "etiket"]].merge(
                sonuclar, on="dosya_id")
            sonuclar = sonuclar.reindex(columns=DURUM_SUTUNLARI)
            sonuclar["yuzlu_kare"] = sonuclar["yuzlu_kare"].astype("Int64")
            ozet_yaz(sonuclar)
            durumlar.append(sonuclar)

    pd.concat(durumlar).to_csv(durum_yolu, index=False)
    print("Yüz şeritleri:", YUZ_KLASORU)
    print("Durumlar:", durum_yolu)


if __name__ == "__main__":
    main()
