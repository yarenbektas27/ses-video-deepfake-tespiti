"""Demo ses tahmincisinin ölçülen ses sistemiyle aynı sonucu verdiğini doğrular.

In-the-Wild'ın geliştirme yarısından rastgele seçilen kayıtlar ses dosyalarından tahminciyle
baştan değerlendirilir (ön işleme, pencereler, XLS-R, SVM) ve sonuç, kayıtlı temsillerden
hesaplanan skorla karşılaştırılır (degerlendir.py'deki xlsr_orta_svm ile aynı hesap).
Geliştirme yarısının temsilleri Colab'de (L4) çıkarıldı; yerel GPU'daki yarım hassasiyetli
hesapla küçük yuvarlama farkları beklenir. Test yarısına ve ASVspoof eval'e dokunulmaz.

Kullanım (proje kökünden):
    python araclar/ses_tahmin_kontrol.py
    python araclar/ses_tahmin_kontrol.py --sayi 20
"""

import argparse
import time

import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ETIKET_SAHTE, ISLENMIS_VERI_KLASORU, TOHUM, VERI_KOKU
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.oznitelikler.ssl_oznitelik import parca_skorlari
from deepfake_tespit.tahmin.ses_tahminci import GRUP, SesTahminci
from deepfake_tespit.veri_isleme.bolme import itw_yarisi_sec
from deepfake_tespit.veri_isleme.ses.veri_kumesi import tablo_oku

TEMSIL_KLASORU = ISLENMIS_VERI_KLASORU / "ses" / "xlsr"
PARCA = "in_the_wild_gelistirme"
# Olasılıkta kabul edilen en büyük fark; eşiğe bu kadar yakın kayıtlarda karar farkı sayılmaz.
TOLERANS = 0.01
KAYIT_YOLU = METRIK_KLASORU / "ses_tahmin_kontrolu.csv"


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Demo ses tahmincisini doğrular.")
    ayristirici.add_argument("--sayi", type=int, default=40,
                             help="Seçilecek kayıt (sınıflar eşit).")
    return ayristirici.parse_args()


# In-the-Wild geliştirme yarısından sınıflardan eşit sayıda, rastgele en fazla sayi kayıt seçer.
def kayitlari_sec(sayi):
    tablo = itw_yarisi_sec(tablo_oku("in_the_wild", "test"), "gelistirme")
    secilen = [grup.sample(min(len(grup), sayi // 2), random_state=TOHUM)
               for _, grup in tablo.groupby("etiket")]
    return pd.concat(secilen, ignore_index=True)


# Kayıtları tahminciyle değerlendirir; kayıtlı ve yeni olasılıkları yan yana koyar.
def karsilastir(tahminci, kayitlar):
    kayitli = parca_skorlari(tahminci.model, TEMSIL_KLASORU, PARCA, GRUP, kayitlar["dosya_id"])
    satirlar = []
    baslangic = time.time()
    for sira, satir in enumerate(kayitlar.to_dict("records")):
        sonuc = tahminci.tahmin_et(VERI_KOKU / satir["yol"])
        satirlar.append({"dosya_id": satir["dosya_id"], "etiket": satir["etiket"],
                         "pencere": len(sonuc["pencere_baslangiclari"]),
                         "kayitli": float(kayitli[sira]), "yeni": sonuc["olasilik"]})
        if (sira + 1) % 10 == 0:
            print("   ", sira + 1, "/", len(kayitlar), "kayıt | kayıt başına (sn):",
                  round((time.time() - baslangic) / (sira + 1), 2))
    return pd.DataFrame(satirlar), (time.time() - baslangic) / max(len(kayitlar), 1)


# Karşılaştırmanın özetini döndürür: en büyük fark, karar uyuşmazlığı (eşiğe TOLERANS'tan yakın
# olanlar hariç) ve genel sonuç.
def ozetle(sonuclar, esik):
    fark = (sonuclar["yeni"] - sonuclar["kayitli"]).abs()
    esige_yakin = (sonuclar["kayitli"] - esik).abs() < TOLERANS
    uyusmaz = ((sonuclar["yeni"] > esik) != (sonuclar["kayitli"] > esik)) & ~esige_yakin
    ozet = {"kayit": len(sonuclar), "en_buyuk_fark": float(fark.max()),
            "ortalama_fark": float(fark.mean()), "karar_uyusmazligi": int(uyusmaz.sum())}
    ozet["uyumlu"] = ozet["en_buyuk_fark"] < TOLERANS and ozet["karar_uyusmazligi"] == 0
    return ozet


# Kayıtları seçer, karşılaştırır, özeti yazdırır ve kayıt başına sonuçları kaydeder.
def main():
    secenekler = secenekleri_oku()
    tahminci = SesTahminci.yukle()
    print("Model: XLS-R", GRUP, "katmanlar + SVM | cihaz:", tahminci.xlsr.device,
          "| eşik:", tahminci.esik)
    kayitlar = kayitlari_sec(secenekler.sayi)
    print("In-the-Wild geliştirme yarısından", len(kayitlar), "kayıt:",
          kayitlar.groupby("etiket").size().to_dict())
    sonuclar, sure = karsilastir(tahminci, kayitlar)
    ozet = ozetle(sonuclar, tahminci.esik)
    sonuclar.to_csv(KAYIT_YOLU, index=False)

    print()
    print("Kayıt başına süre (sn):", round(sure, 2), "| ortalama pencere:",
          round(float(sonuclar["pencere"].mean()), 1))
    print("Olasılıkta en büyük fark:", round(ozet["en_buyuk_fark"], 5), "| ortalama:",
          round(ozet["ortalama_fark"], 5), "| karar uyuşmazlığı:", ozet["karar_uyusmazligi"])
    sahte = sonuclar["etiket"] == ETIKET_SAHTE
    print("Bu kayıtlarda 0,5 eşiğinde (yalnızca bilgi için) yanlış alarm:",
          round(100 * float((sonuclar.loc[~sahte, "yeni"] > tahminci.esik).mean()), 1),
          "% | yakalanan:", round(100 * float((sonuclar.loc[sahte, "yeni"]
                                               > tahminci.esik).mean()), 1), "%")
    print()
    print("SONUÇ:", "UYUMLU, demo ölçülen sistemle aynı" if ozet["uyumlu"]
          else "UYUMSUZ, ayrıntılar " + str(KAYIT_YOLU))
    print("Kayıt başına sonuçlar:", KAYIT_YOLU)
    print("Fark dağılımı (yüzdelikler 50, 90, 100):",
          np.round(np.percentile((sonuclar["yeni"] - sonuclar["kayitli"]).abs(), [50, 90, 100]),
                   5))


if __name__ == "__main__":
    main()
