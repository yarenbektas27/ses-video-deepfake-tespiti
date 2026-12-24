"""Demo tahmincisinin test edilen sistemle aynı sonucu verdiğini val videolarında doğrular.

Val'den rastgele seçilen videolar ham dosyalarından tahminciyle baştan değerlendirilir (şerit
çıkarma, CLIP, başlıklar, birleştirici, eşik) ve sonuç, öznitelik dosyalarından hesaplanmış
kayıtlı val skorlarıyla karşılaştırılır (video_birlestir.py'nin dal skoru tablosu):
- kare ve yüz dallarının video skorları (logit),
- yüz bulunup bulunmadığı,
- son skor (birleştiricinin kayıtlı dal skorlarına verdiği skorla) ve eşikteki karar.

Farklar yalnızca GPU'daki yarım hassasiyetli hesabın yuvarlamasından gelmeli (batch boyutu farklı).
Fark büyükse demo, ölçülen sistemle aynı değildir. Test kümelerine dokunulmaz.

Kullanım (proje kökünden):
    python araclar/tahmin_kontrol.py
    python araclar/tahmin_kontrol.py --sayi 20
"""

import argparse
import time

import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ARA_VERI_KLASORU, ETIKET_SAHTE, TOHUM, VERI_KOKU
from deepfake_tespit.degerlendirme.birlestirme import skor_tablosu_adi
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.video_sistemi import son_skorlar
from deepfake_tespit.tahmin.video_tahminci import VideoTahminci
from deepfake_tespit.veri_isleme.video.kareler import satir_araligi

VERI_SETLERI = ["celebdf_v2", "genvideo"]
TABLO_KLASORU = ARA_VERI_KLASORU / "video"
# Dal skorlarında kabul edilen en büyük fark (logit). Yarım hassasiyetin yuvarlaması bunun çok
# altında kalmalı; karar eşiğine bu kadar yakın videolarda karar farkı sayılmaz.
TOLERANS = 0.05
KAYIT_YOLU = METRIK_KLASORU / "tahmin_kontrolu.csv"


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Demo tahmincisini val'de doğrular.")
    ayristirici.add_argument("--sayi", type=int, default=50,
                             help="Her veri setinden seçilecek video (sınıflar eşit).")
    return ayristirici.parse_args()


# Kayıtlı val dal skorlarını ve videoların yollarını okur; her veri setinden, sınıflardan eşit
# sayıda olmak üzere rastgele en fazla sayi video seçer.
def videolari_sec(sistem, sayi):
    tablo = pd.read_csv(METRIK_KLASORU / skor_tablosu_adi(sistem["yuz_basligi"],
                                                          sistem["kare_basligi"]),
                        dtype={"dosya_id": str})
    tablo = tablo[tablo["kare_yontemi"] == sistem["kare_yontemi"]]
    yollar = pd.concat([pd.read_csv(TABLO_KLASORU / (veri_seti + "_tablo.csv"),
                                    dtype={"dosya_id": str})[["dosya_id", "yol", "veri_seti"]]
                        for veri_seti in VERI_SETLERI])
    tablo = tablo.merge(yollar, on=["dosya_id", "veri_seti"])
    secilen = []
    for _, grup in tablo.groupby(["veri_seti", "etiket"]):
        secilen.append(grup.sample(min(len(grup), sayi // 2), random_state=TOHUM))
    return pd.concat(secilen, ignore_index=True)


# Seçilen videoları tahminciyle değerlendirir; kayıtlı ve yeni skorları yan yana koyar. Tabloda
# aralık sütunları varsa (gerçek dünya kümesi) pencere aralıktan seçilir.
def karsilastir(tahminci, videolar):
    kayitli_son = son_skorlar(videolar, tahminci.sistem["dal_yontemi"], tahminci.birlestirici)
    satirlar = []
    baslangic = time.time()
    for sira, satir in enumerate(videolar.to_dict("records")):
        sonuc = tahminci.tahmin_et(VERI_KOKU / satir["yol"], dosya_id=satir["dosya_id"],
                                   aralik=satir_araligi(satir))
        satirlar.append({
            "veri_seti": satir["veri_seti"], "dosya_id": satir["dosya_id"],
            "etiket": satir["etiket"], "kare_kayitli": satir["kare"],
            "kare_yeni": sonuc["kare_skoru"], "yuz_kayitli": satir["yuz"],
            "yuz_yeni": np.nan if sonuc["yuz_skoru"] is None else sonuc["yuz_skoru"],
            "son_kayitli": kayitli_son[sira], "son_yeni": sonuc["skor"]})
        if (sira + 1) % 20 == 0:
            print("   ", sira + 1, "/", len(videolar), "video | video başına (sn):",
                  round((time.time() - baslangic) / (sira + 1), 2))
    return pd.DataFrame(satirlar), (time.time() - baslangic) / max(len(videolar), 1)


# Karşılaştırmanın özetini döndürür: en büyük farklar, yüz bulunma uyuşmazlığı, karar
# uyuşmazlığı (eşiğe TOLERANS'tan yakın olanlar hariç) ve genel sonuç.
def ozetle(sonuclar, esik):
    yuz_uyusmaz = sonuclar["yuz_kayitli"].isna() != sonuclar["yuz_yeni"].isna()
    yuzlu = sonuclar["yuz_kayitli"].notna() & sonuclar["yuz_yeni"].notna()
    karar_kayitli = sonuclar["son_kayitli"] > esik
    karar_yeni = sonuclar["son_yeni"] > esik
    esige_yakin = (sonuclar["son_kayitli"] - esik).abs() < TOLERANS
    kare_farki = (sonuclar["kare_yeni"] - sonuclar["kare_kayitli"]).abs()
    ozet = {
        "video": len(sonuclar),
        "kare_en_buyuk_fark": float(kare_farki.max()),
        "yuz_en_buyuk_fark": float((sonuclar.loc[yuzlu, "yuz_yeni"]
                                    - sonuclar.loc[yuzlu, "yuz_kayitli"]).abs().max()
                                   if yuzlu.any() else 0.0),
        "son_en_buyuk_fark": float((sonuclar["son_yeni"] - sonuclar["son_kayitli"]).abs().max()),
        "yuz_uyusmazligi": int(yuz_uyusmaz.sum()),
        "karar_uyusmazligi": int(((karar_kayitli != karar_yeni) & ~esige_yakin).sum()),
    }
    ozet["uyumlu"] = (max(ozet["kare_en_buyuk_fark"], ozet["yuz_en_buyuk_fark"],
                          ozet["son_en_buyuk_fark"]) < TOLERANS
                      and ozet["yuz_uyusmazligi"] == 0 and ozet["karar_uyusmazligi"] == 0)
    return ozet


# Videoları seçer, karşılaştırır, özeti yazdırır ve video başına sonuçları kaydeder.
def main():
    secenekler = secenekleri_oku()
    tahminci = VideoTahminci.yukle()
    print("Sistem:", tahminci.sistem["tanim"], "| cihaz:", tahminci.ortalama.device)
    videolar = videolari_sec(tahminci.sistem, secenekler.sayi)
    print("Val'den", len(videolar), "video:",
          videolar.groupby(["veri_seti", "etiket"]).size().to_dict())
    sonuclar, sure = karsilastir(tahminci, videolar)
    ozet = ozetle(sonuclar, tahminci.sistem["esik"])
    sonuclar.to_csv(KAYIT_YOLU, index=False)

    print()
    print("Video başına süre (sn):", round(sure, 2))
    for anahtar in ["kare_en_buyuk_fark", "yuz_en_buyuk_fark", "son_en_buyuk_fark"]:
        print(anahtar, "(logit):", round(ozet[anahtar], 5))
    print("Yüz bulunma uyuşmazlığı:", ozet["yuz_uyusmazligi"], "| karar uyuşmazlığı:",
          ozet["karar_uyusmazligi"])
    sahte = sonuclar["etiket"] == ETIKET_SAHTE
    print("Bu videolarda eşikte (yalnızca bilgi için) yanlış alarm:",
          round(100 * float((sonuclar.loc[~sahte, "son_yeni"] > tahminci.sistem["esik"]).mean()),
                1), "% | yakalanan:",
          round(100 * float((sonuclar.loc[sahte, "son_yeni"] > tahminci.sistem["esik"]).mean()),
                1), "%")
    print()
    print("SONUÇ:", "UYUMLU, demo ölçülen sistemle aynı" if ozet["uyumlu"]
          else "UYUMSUZ, ayrıntılar " + str(KAYIT_YOLU))
    print("Video başına sonuçlar:", KAYIT_YOLU)


if __name__ == "__main__":
    main()
