"""Kare skorlarını video skoruna ve iki dalın skorlarını son skora çevirme yöntemlerini val'de
karşılaştırır (PLAN.md 5.5).

1. Kare → video: 5.4'te kaydedilen kare skorları (yeniden eğitim yok) dört yöntemle video
   skoruna çevrilir: ortalama, medyan, en yüksek, en yüksek k. Seçim kuralı (önceden): seçilen
   üç başlığın ortalama val EER'ı en düşük yöntem; eşitlikte ortalama.
2. Yüz dalı + kare dalı: Celeb-DF ve GenVideo'nun bütün val videoları iki daldan da geçirilir
   (yüz dalı yalnızca yüzü olan videolarda). Karşılaştırılanlar: yalnızca kare, ikisinin büyüğü,
   ikisinin ortalaması ve val'de çapraz doğrulamayla öğrenilen bir lojistik regresyon. Seçim
   kuralı (önceden): iki veri setinin val EER'larının ortalaması en düşük yöntem; eşitlikte
   sabit kurallardan daha basit olanı. Tek eşikle ölçülen birleşik EER ve 0,5 eşiğindeki
   yanlış alarm ve yakalama oranları da yazılır.

Kare dalı olarak video_clip.yaml'daki başlık kullanılır; --kare-basligi ile başka bir başlık
denenebilir (ör. iki veri setiyle eğitilen kare başlığı, 5.5b). İkinci tablonun adında kare
başlığı yer alır. Her videonun iki dal skoru da ayrıca kaydedilir
(video_dal_skorlari_<kare başlığı>.csv); eşik bu skorlarla seçilir (video_esik_sec.py, 5.5c).

Kullanım (proje kökünden):
    python araclar/video_birlestir.py
    python araclar/video_birlestir.py --kare-basligi kare_birlesik_lojistik_regresyon
"""

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from deepfake_tespit.ayar import (ETIKET_GERCEK, ETIKET_SAHTE, ISLENMIS_VERI_KLASORU,
                                  MODEL_KLASORU, TOHUM, ayar_yukle)
from deepfake_tespit.degerlendirme.birlestirme import (
    BIRLESTIRME_YONTEMLERI,
    DAL_YONTEMLERI,
    dallari_birlestir,
    video_skoru,
)
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla, metrikleri_hesapla
from deepfake_tespit.mimariler.klasik import skor_hesapla
from deepfake_tespit.mimariler.video_baslik import karelere_ac
from deepfake_tespit.oznitelikler.video_oznitelik import oznitelik_parcasi_oku

CLIP_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "clip"
VERI_SETLERI = ["celebdf_v2", "genvideo"]
OGRENILEN = "ogrenilen"
KARAR_ESIGI = 0.5
# Logit dönüşümünde skorlar 0 ve 1'e bu kadar yaklaştırılmaz (sonsuz değer çıkmasın diye).
KUCUK_SAYI = 1e-6


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Kare ve dal birleştirme yöntemlerini "
                                                      "val'de karşılaştırır.")
    ayristirici.add_argument("--kare-basligi", default=None,
                             help="Kare dalı olarak kullanılacak başlık (video_clip_<ad>.joblib); "
                                  "verilmezse video_clip.yaml'daki.")
    return ayristirici.parse_args()


# Seçilen başlıkların kayıtlı val kare skorlarını her birleştirme yöntemiyle video skoruna çevirip
# EER'larını hesaplar; tabloyu ve kurala göre seçilen yöntemi döndürür.
def kare_yontemlerini_karsilastir(basliklar, en_yuksek_sayisi):
    satirlar = []
    for baslik in basliklar:
        on_ek = METRIK_KLASORU / ("video_clip_" + baslik)
        kare_skorlari = np.load(str(on_ek) + "_val_kare_skorlari.npy")
        etiketler = np.load(str(on_ek) + "_dev_etiketler.npy")
        for yontem in BIRLESTIRME_YONTEMLERI:
            skorlar = video_skoru(kare_skorlari, yontem, en_yuksek_sayisi)
            satirlar.append({"baslik": baslik, "yontem": yontem,
                             "eer": eer_hesapla(etiketler, skorlar)[0]})
    tablo = pd.DataFrame(satirlar).pivot(index="yontem", columns="baslik", values="eer")
    tablo = tablo.loc[list(BIRLESTIRME_YONTEMLERI), basliklar]
    tablo["ortalama_eer"] = tablo[basliklar].mean(axis=1)
    en_iyi = tablo["ortalama_eer"].min()
    # Eşitlikte ortalama; o da en iyiler arasında değilse listedeki ilk en iyi.
    adaylar = list(tablo.index[np.isclose(tablo["ortalama_eer"], en_iyi)])
    secilen = "ortalama" if "ortalama" in adaylar else adaylar[0]
    return tablo, secilen


# Bir başlığı bir parçanın bütün videolarına uygular; dosya kimliğiyle eşleşen video skorlarını
# döndürür.
def basligi_uygula(model, kaynak, veri_seti, yontem, en_yuksek_sayisi):
    oznitelikler, bilgi = oznitelik_parcasi_oku(CLIP_KLASORU / kaynak, veri_seti, "val")
    kareler, _ = karelere_ac(oznitelikler, bilgi["etiket"])
    kare_skorlari = skor_hesapla(model, kareler).reshape(oznitelikler.shape[:2])
    return pd.Series(video_skoru(kare_skorlari, yontem, en_yuksek_sayisi),
                     index=bilgi["dosya_id"].to_numpy()), bilgi


# İki veri setinin val videolarını iki daldan geçirir; her video için kare skoru ve (yüzü
# varsa) yüz skoru içeren tabloyu döndürür.
def dal_skorlari(ayarlar, yontem):
    yuz_modeli = joblib.load(MODEL_KLASORU / ("video_clip_" + ayarlar["yuz_basligi"] + ".joblib"))
    kare_modeli = joblib.load(MODEL_KLASORU / ("video_clip_" + ayarlar["kare_basligi"]
                                               + ".joblib"))
    parcalar = []
    for veri_seti in VERI_SETLERI:
        kare, bilgi = basligi_uygula(kare_modeli, "kare", veri_seti, yontem,
                                     ayarlar["en_yuksek_sayisi"])
        yuz, _ = basligi_uygula(yuz_modeli, "yuz", veri_seti, yontem,
                                ayarlar["en_yuksek_sayisi"])
        parca = bilgi[["dosya_id", "etiket", "alt_kume"]].copy()
        parca["veri_seti"] = veri_seti
        parca["kare"] = kare.to_numpy()
        parca["yuz"] = yuz.reindex(parca["dosya_id"]).to_numpy()
        parcalar.append(parca)
    return pd.concat(parcalar, ignore_index=True)


# Skoru logit'e çevirir; öğrenilen birleştirmede iki skor bu ölçekte toplanır.
def logit(skorlar):
    skorlar = np.clip(skorlar, KUCUK_SAYI, 1 - KUCUK_SAYI)
    return np.log(skorlar / (1 - skorlar))


# Val'de çapraz doğrulamayla öğrenilen birleştirmenin skorlarını döndürür. Her video, kendisinin
# bulunmadığı katlarda eğitilen modelden skor alır. Öznitelikler: kare skoru, yüz skoru (yüz
# yoksa kare skoru) ve yüz var mı.
def ogrenilen_skorlar(tablo, kat_sayisi):
    yuz_var = tablo["yuz"].notna().to_numpy()
    yuz = np.where(yuz_var, tablo["yuz"].to_numpy(), tablo["kare"].to_numpy())
    oznitelikler = np.column_stack([logit(tablo["kare"].to_numpy()), logit(yuz),
                                    yuz_var.astype(float)])
    # Katlar veri seti ve etikete göre dengeli olsun diye ikisinin birleşimiyle bölünür.
    katmanlar = tablo["veri_seti"] + "_" + tablo["etiket"].astype(str)
    katlar = StratifiedKFold(n_splits=kat_sayisi, shuffle=True, random_state=TOHUM)
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    olasiliklar = cross_val_predict(model, oznitelikler, tablo["etiket"].to_numpy(),
                                    cv=katlar.split(oznitelikler, katmanlar),
                                    method="predict_proba")
    return olasiliklar[:, list(np.unique(tablo["etiket"])).index(ETIKET_SAHTE)]


# Bir birleştirme yönteminin skorlarını veri setlerine göre ve birlikte ölçer.
def dal_yontemini_olc(tablo, yontem, skorlar):
    satir = {"yontem": yontem}
    for veri_seti in VERI_SETLERI + ["birlesik"]:
        secili = (tablo["veri_seti"] == veri_seti).to_numpy() if veri_seti != "birlesik" \
            else np.ones(len(tablo), dtype=bool)
        etiketler = tablo["etiket"].to_numpy()[secili]
        metrikler = metrikleri_hesapla(etiketler, skorlar[secili])
        satir[veri_seti + "_eer"] = metrikler["eer"]
        satir[veri_seti + "_auc"] = metrikler["auc"]
        satir[veri_seti + "_yanlis_alarm"] = float(np.mean(
            skorlar[secili][etiketler == ETIKET_GERCEK] > KARAR_ESIGI))
        satir[veri_seti + "_yakalanan"] = float(np.mean(
            skorlar[secili][etiketler == ETIKET_SAHTE] > KARAR_ESIGI))
    satir["ortalama_eer"] = (satir["celebdf_v2_eer"] + satir["genvideo_eer"]) / 2
    return satir


# İki karşılaştırmayı yapar, tabloları kaydeder ve seçimleri yazdırır.
def main():
    secenekler = secenekleri_oku()
    ayarlar = ayar_yukle("video_clip.yaml")["birlestirme"]
    if secenekler.kare_basligi:
        ayarlar["kare_basligi"] = secenekler.kare_basligi

    print("=" * 60)
    print("1. Kare skorlarından video skoru (val EER %)")
    print("=" * 60)
    kare_tablosu, kare_yontemi = kare_yontemlerini_karsilastir(ayarlar["secilen_basliklar"],
                                                               ayarlar["en_yuksek_sayisi"])
    kare_tablosu.to_csv(METRIK_KLASORU / "video_kare_birlestirme.csv")
    print((100 * kare_tablosu).round(2).to_string())
    print("Seçilen yöntem:", kare_yontemi)

    print()
    print("=" * 60)
    print("2. Yüz dalı + kare dalı (val; yöntem:", kare_yontemi + "; kare dalı:",
          ayarlar["kare_basligi"] + ")")
    print("=" * 60)
    tablo = dal_skorlari(ayarlar, kare_yontemi)
    skor_tablosu_yolu = METRIK_KLASORU / ("video_dal_skorlari_" + ayarlar["kare_basligi"] + ".csv")
    tablo.assign(kare_yontemi=kare_yontemi).to_csv(skor_tablosu_yolu, index=False)
    for veri_seti in VERI_SETLERI:
        parca = tablo[tablo["veri_seti"] == veri_seti]
        print(veri_seti, "| video:", len(parca), "| yüzü olan:", int(parca["yuz"].notna().sum()))
    satirlar = [dal_yontemini_olc(tablo, yontem,
                                  dallari_birlestir(tablo["yuz"], tablo["kare"], yontem))
                for yontem in DAL_YONTEMLERI]
    satirlar.append(dal_yontemini_olc(tablo, OGRENILEN, ogrenilen_skorlar(
        tablo, ayarlar["capraz_dogrulama_katlari"])))
    sonuc = pd.DataFrame(satirlar).set_index("yontem")
    dal_tablosu_yolu = METRIK_KLASORU / ("video_dal_birlestirme_" + ayarlar["kare_basligi"]
                                         + ".csv")
    sonuc.to_csv(dal_tablosu_yolu)
    gosterilen = (100 * sonuc.drop(columns=[sutun for sutun in sonuc.columns
                                            if sutun.endswith("_auc")])).round(2)
    print(gosterilen.T.to_string())
    en_iyi = sonuc["ortalama_eer"].min()
    # Eşitlikte sabit kurallar öğrenilene, kendi aralarında listedeki sıraya göre tercih edilir.
    adaylar = [yontem for yontem in list(DAL_YONTEMLERI) + [OGRENILEN]
               if np.isclose(sonuc.loc[yontem, "ortalama_eer"], en_iyi)]
    print("Seçilen dal birleştirmesi:", adaylar[0])
    print("Tablolar:", METRIK_KLASORU / "video_kare_birlestirme.csv", "ve", dal_tablosu_yolu)
    print("Video skorları:", skor_tablosu_yolu)


if __name__ == "__main__":
    main()
