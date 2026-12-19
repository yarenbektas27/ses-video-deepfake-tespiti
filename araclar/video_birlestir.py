"""Kare skorlarını video skoruna ve iki dalın skorlarını son skora çevirme yöntemlerini val'de
karşılaştırır (PLAN.md 5.5).

1. Kare → video: 5.4'te kaydedilen kare skorları (yeniden eğitim yok) dört yöntemle video
   skoruna çevrilir: ortalama, medyan, en yüksek, en yüksek k. Seçim kuralı (önceden): seçilen
   üç başlığın ortalama val EER'ı en düşük yöntem; eşitlikte ortalama.
2. Yüz dalı + kare dalı: Celeb-DF ve GenVideo'nun bütün val videoları iki daldan da geçirilir
   (yüz dalı yalnızca yüzü olan videolarda). Karşılaştırılanlar: yalnızca kare, ikisinin büyüğü,
   ikisinin ortalaması ve val'de çapraz doğrulamayla öğrenilen bir lojistik regresyon. Tek eşikle
   ölçülen birleşik EER ve 0,5 eşiğindeki yanlış alarm ve yakalama oranları da yazılır.
   - 5.5'in seçim kuralı: iki veri setinin val EER'larının ortalaması en düşük yöntem.
   - 5.5d'nin seçim kuralı: eşik de hesaba katılarak, iki veri setinin dengeli hatalarının
     ortalaması en düşük yöntem. Eşik, her video için çapraz doğrulamayla, o videoyu görmeden
     seçilir (degerlendirme/esik.py). EER eşiğe bakmadığı için 5.5c'deki sorunu göremedi.
   İki kuralda da eşitlikte sabit kurallardan daha basit olanı seçilir.

İkinci bölümde başlıkların skoru olasılık değil logit'tir (`ham_skor_hesapla`, PLAN.md 5.5e):
MLP'nin olasılıkları float32'de tam 1,0'a yuvarlanıp videoları ayırt edilemez hâle getiriyordu.
Kare skorları logit üzerinden video skoruna, dallar logit üzerinden son skora çevrilir; 0,5
olasılığı logit'te 0'dır. Birinci bölüm 5.4'te kaydedilen olasılıkları kullanmaya devam ediyor.

Yüz ve kare dalı olarak video_clip.yaml'daki başlıklar kullanılır; --yuz-basligi ve
--kare-basligi ile başka başlıklar denenebilir (ör. iki veri setiyle eğitilen başlıklar, 5.5b ve
5.5d). İkinci tablonun ve her videonun iki dal skorunu tutan tablonun adında iki başlık da yer
alır; eşik bu skorlarla seçilir (video_esik_sec.py, 5.5c).

--bozulmali-val ile sistem val'in bozulmalı kopyasında da ölçülür (PLAN.md 5.2): her yöntemin
eşiği temiz val'de seçilir ve bozulmalı val'e değiştirilmeden uygulanır; öğrenilen birleştirmede
temiz val'in tamamıyla eğitilen model kullanılır. Gerçek dünyadaki gibi, sistem bozulmayı
görmeden kurulup bozulmuş videolarda çalıştırılıyor.

Kullanım (proje kökünden):
    python araclar/video_birlestir.py
    python araclar/video_birlestir.py --yuz-basligi yuz_birlesik_mlp
    python araclar/video_birlestir.py --bozulmali-val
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
    OGRENILEN,
    dallari_birlestir,
    ogrenilen_oznitelikler,
    skor_tablosu_adi,
    video_skoru,
)
from deepfake_tespit.degerlendirme.esik import (capraz_esikler, dengeli_esik_sec,
                                                grup_hata_oranlari)
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla, metrikleri_hesapla
from deepfake_tespit.mimariler.video_baslik import ham_skor_hesapla, karelere_ac
from deepfake_tespit.oznitelikler.video_oznitelik import oznitelik_parcasi_oku

CLIP_KLASORU = ISLENMIS_VERI_KLASORU / "video" / "clip"
VERI_SETLERI = ["celebdf_v2", "genvideo"]
# Skorlar logit; 0, olasılığın 0,5 olduğu nokta.
KARAR_ESIGI = 0.0
SKOR_OLCEGI = "logit"
BOZULMALI_VAL = "val_bozulmali1"


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Kare ve dal birleştirme yöntemlerini "
                                                      "val'de karşılaştırır.")
    ayristirici.add_argument("--yuz-basligi", default=None,
                             help="Yüz dalı olarak kullanılacak başlık (video_clip_<ad>.joblib); "
                                  "verilmezse video_clip.yaml'daki.")
    ayristirici.add_argument("--bozulmali-val", action="store_true",
                             help="Sistemi val'in bozulmalı kopyasında da ölçer (PLAN.md 5.2).")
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
# (logit) döndürür.
def basligi_uygula(model, kaynak, veri_seti, yontem, en_yuksek_sayisi, bolum="val"):
    oznitelikler, bilgi = oznitelik_parcasi_oku(CLIP_KLASORU / kaynak, veri_seti, bolum)
    kareler, _ = karelere_ac(oznitelikler, bilgi["etiket"])
    kare_skorlari = ham_skor_hesapla(model, kareler).reshape(oznitelikler.shape[:2])
    return pd.Series(video_skoru(kare_skorlari, yontem, en_yuksek_sayisi),
                     index=bilgi["dosya_id"].to_numpy()), bilgi


# İki veri setinin val videolarını (ya da val'in bozulmalı kopyasını) iki daldan geçirir; her
# video için kare skoru ve (yüzü varsa) yüz skoru içeren tabloyu döndürür.
def dal_skorlari(ayarlar, yontem, bolum="val"):
    yuz_modeli = joblib.load(MODEL_KLASORU / ("video_clip_" + ayarlar["yuz_basligi"] + ".joblib"))
    kare_modeli = joblib.load(MODEL_KLASORU / ("video_clip_" + ayarlar["kare_basligi"]
                                               + ".joblib"))
    parcalar = []
    for veri_seti in VERI_SETLERI:
        kare, bilgi = basligi_uygula(kare_modeli, "kare", veri_seti, yontem,
                                     ayarlar["en_yuksek_sayisi"], bolum)
        yuz, _ = basligi_uygula(yuz_modeli, "yuz", veri_seti, yontem,
                                ayarlar["en_yuksek_sayisi"], bolum)
        parca = bilgi[["dosya_id", "etiket", "alt_kume"]].copy()
        parca["veri_seti"] = veri_seti
        parca["kare"] = kare.to_numpy()
        parca["yuz"] = yuz.reindex(parca["dosya_id"]).to_numpy()
        parcalar.append(parca)
    return pd.concat(parcalar, ignore_index=True)


# Öğrenilen birleştirmenin modelini kurar: girdileri ogrenilen_oznitelikler'in verdiği küçük bir
# lojistik regresyon.
def birlestirici_olustur():
    return LogisticRegression(class_weight="balanced", max_iter=1000)


# Val'de çapraz doğrulamayla öğrenilen birleştirmenin skorlarını (logit) döndürür. Her video,
# kendisinin bulunmadığı katlarda eğitilen modelden skor alır.
def ogrenilen_skorlar(tablo, kat_sayisi):
    oznitelikler = ogrenilen_oznitelikler(tablo["yuz"], tablo["kare"])
    # Katlar veri seti ve etikete göre dengeli olsun diye ikisinin birleşimiyle bölünür.
    katmanlar = tablo["veri_seti"] + "_" + tablo["etiket"].astype(str)
    katlar = StratifiedKFold(n_splits=kat_sayisi, shuffle=True, random_state=TOHUM)
    model = birlestirici_olustur()
    kararlar = cross_val_predict(model, oznitelikler, tablo["etiket"].to_numpy(),
                                 cv=katlar.split(oznitelikler, katmanlar),
                                 method="decision_function")
    # decision_function ikinci sınıf (classes_[1]) için pozitif; sahte birinci sınıfsa ters
    # çevrilir.
    if list(np.unique(tablo["etiket"])).index(ETIKET_SAHTE) == 0:
        kararlar = -kararlar
    return kararlar


# Öğrenilen birleştiriciyi val'in tamamıyla eğitip kaydeder. Test kümelerinde ve demoda bu model
# kullanılır; eşik ise çapraz doğrulama skorlarıyla seçilir (video_esik_sec.py).
def birlestiriciyi_kaydet(tablo, yol):
    model = birlestirici_olustur()
    model.fit(ogrenilen_oznitelikler(tablo["yuz"], tablo["kare"]), tablo["etiket"].to_numpy())
    joblib.dump(model, yol)


# Bir birleştirme yönteminin skorlarını veri setlerine göre ve birlikte ölçer. Ayrıca eşik
# çapraz doğrulamayla seçildiğinde (5.5d) her veri setinin dengeli hatasını ve yüzü olan
# GenVideo sahtelerinden yakalanan payı ekler.
def dal_yontemini_olc(tablo, yontem, skorlar, kat_sayisi):
    satir = {"yontem": yontem}
    for veri_seti in VERI_SETLERI + ["birlesik"]:
        secili = (tablo["veri_seti"] == veri_seti).to_numpy() if veri_seti != "birlesik" \
            else np.ones(len(tablo), dtype=bool)
        etiketler = tablo["etiket"].to_numpy()[secili]
        metrikler = metrikleri_hesapla(etiketler, skorlar[secili], esik=KARAR_ESIGI)
        satir[veri_seti + "_eer"] = metrikler["eer"]
        satir[veri_seti + "_auc"] = metrikler["auc"]
        satir[veri_seti + "_yanlis_alarm"] = float(np.mean(
            skorlar[secili][etiketler == ETIKET_GERCEK] > KARAR_ESIGI))
        satir[veri_seti + "_yakalanan"] = float(np.mean(
            skorlar[secili][etiketler == ETIKET_SAHTE] > KARAR_ESIGI))
    satir["ortalama_eer"] = (satir["celebdf_v2_eer"] + satir["genvideo_eer"]) / 2

    etiketler = tablo["etiket"].to_numpy()
    gruplar = tablo["veri_seti"].to_numpy()
    esikler = capraz_esikler(etiketler, skorlar, gruplar, kat_sayisi, TOHUM)
    oranlar = grup_hata_oranlari(etiketler, skorlar, gruplar, esikler)
    for veri_seti in VERI_SETLERI:
        satir[veri_seti + "_capraz_dengeli_hata"] = sum(oranlar[veri_seti]) / 2
    satir["ortalama_capraz_dengeli_hata"] = (satir["celebdf_v2_capraz_dengeli_hata"]
                                             + satir["genvideo_capraz_dengeli_hata"]) / 2
    yuzlu_sahte = ((gruplar == "genvideo") & tablo["yuz"].notna().to_numpy()
                   & (etiketler == ETIKET_SAHTE))
    satir["genvideo_yuzlu_sahte_yakalanan"] = float(np.mean(
        skorlar[yuzlu_sahte] > esikler[yuzlu_sahte]))
    return satir


# Öğrenilen birleştiricinin bir tablodaki videolara verdiği skorları (logit) döndürür.
def birlestirici_skorlari(model, tablo):
    kararlar = model.decision_function(ogrenilen_oznitelikler(tablo["yuz"], tablo["kare"]))
    if list(model.classes_).index(ETIKET_SAHTE) == 0:
        kararlar = -kararlar
    return kararlar


# Her yöntemi val'in bozulmalı kopyasında ölçer: eşik temiz val'de (dengeli kuralla) seçilir,
# bozulmalı val'e değiştirilmeden uygulanır. temiz_skorlar: yöntem adı -> temiz val skorları
# (öğrenilende çapraz doğrulama skorları). Yöntem başına bir sözlük döndürür.
def bozulmada_olc(temiz, temiz_skorlar, bozuk, bozuk_skorlar):
    sonuc = {}
    for yontem, skorlar in temiz_skorlar.items():
        esik = dengeli_esik_sec(temiz["etiket"].to_numpy(), skorlar,
                                temiz["veri_seti"].to_numpy())
        etiketler = bozuk["etiket"].to_numpy()
        gruplar = bozuk["veri_seti"].to_numpy()
        oranlar = grup_hata_oranlari(etiketler, bozuk_skorlar[yontem], gruplar, esik)
        satir = {}
        for veri_seti in VERI_SETLERI:
            secili = gruplar == veri_seti
            satir["bozuk_" + veri_seti + "_eer"] = eer_hesapla(etiketler[secili],
                                                               bozuk_skorlar[yontem][secili])[0]
            satir["bozuk_" + veri_seti + "_dengeli_hata"] = sum(oranlar[veri_seti]) / 2
        satir["bozuk_ortalama_dengeli_hata"] = (satir["bozuk_celebdf_v2_dengeli_hata"]
                                                + satir["bozuk_genvideo_dengeli_hata"]) / 2
        yuzlu_sahte = ((gruplar == "genvideo") & bozuk["yuz"].notna().to_numpy()
                       & (etiketler == ETIKET_SAHTE))
        satir["bozuk_genvideo_yuzlu_sahte_yakalanan"] = float(np.mean(
            bozuk_skorlar[yontem][yuzlu_sahte] > esik))
        sonuc[yontem] = satir
    return sonuc


# Bir ölçüte göre en iyi dal yöntemini seçer; eşitlikte sabit kurallar öğrenilene, kendi
# aralarında listedeki sıraya göre tercih edilir.
def dal_yontemi_sec(sonuc, olcut):
    en_iyi = sonuc[olcut].min()
    adaylar = [yontem for yontem in list(DAL_YONTEMLERI) + [OGRENILEN]
               if np.isclose(sonuc.loc[yontem, olcut], en_iyi)]
    return adaylar[0]


# İki karşılaştırmayı yapar, tabloları kaydeder ve seçimleri yazdırır.
def main():
    secenekler = secenekleri_oku()
    ayarlar = ayar_yukle("video_clip.yaml")["birlestirme"]
    if secenekler.yuz_basligi:
        ayarlar["yuz_basligi"] = secenekler.yuz_basligi
    if secenekler.kare_basligi:
        ayarlar["kare_basligi"] = secenekler.kare_basligi
    ikili = ayarlar["yuz_basligi"] + "_" + ayarlar["kare_basligi"]
    kat_sayisi = ayarlar["capraz_dogrulama_katlari"]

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
    print("2. Yüz dalı + kare dalı (val; yöntem:", kare_yontemi + ")")
    print("yüz dalı:", ayarlar["yuz_basligi"], "| kare dalı:", ayarlar["kare_basligi"])
    print("=" * 60)
    tablo = dal_skorlari(ayarlar, kare_yontemi)
    for veri_seti in VERI_SETLERI:
        parca = tablo[tablo["veri_seti"] == veri_seti]
        print(veri_seti, "| video:", len(parca), "| yüzü olan:", int(parca["yuz"].notna().sum()))
    temiz_skorlar = {yontem: dallari_birlestir(tablo["yuz"], tablo["kare"], yontem)
                     for yontem in DAL_YONTEMLERI}
    ogrenilen = ogrenilen_skorlar(tablo, kat_sayisi)
    temiz_skorlar[OGRENILEN] = ogrenilen
    satirlar = [dal_yontemini_olc(tablo, yontem, skorlar, kat_sayisi)
                for yontem, skorlar in temiz_skorlar.items()]
    # Her videonun iki dal skoru ve öğrenilen birleştirmenin çapraz doğrulama skoru; eşik bunlarla
    # seçilir.
    skor_tablosu_yolu = METRIK_KLASORU / skor_tablosu_adi(ayarlar["yuz_basligi"],
                                                          ayarlar["kare_basligi"])
    skor_tablosu = tablo.assign(**{OGRENILEN: ogrenilen}, kare_yontemi=kare_yontemi,
                                skor_olcegi=SKOR_OLCEGI)
    skor_tablosu.to_csv(skor_tablosu_yolu, index=False)
    birlestirici_yolu = MODEL_KLASORU / ("video_dal_birlestirici_" + ikili + ".joblib")
    birlestiriciyi_kaydet(tablo, birlestirici_yolu)
    if secenekler.bozulmali_val:
        bozuk = dal_skorlari(ayarlar, kare_yontemi, BOZULMALI_VAL)
        bozuk_skorlar = {yontem: dallari_birlestir(bozuk["yuz"], bozuk["kare"], yontem)
                         for yontem in DAL_YONTEMLERI}
        bozuk_skorlar[OGRENILEN] = birlestirici_skorlari(joblib.load(birlestirici_yolu), bozuk)
        bozuk_tablosu = bozuk.assign(**{OGRENILEN: bozuk_skorlar[OGRENILEN]},
                                     kare_yontemi=kare_yontemi, skor_olcegi=SKOR_OLCEGI)
        bozuk_tablosu.to_csv(METRIK_KLASORU / skor_tablosu_adi(
            ayarlar["yuz_basligi"], ayarlar["kare_basligi"], BOZULMALI_VAL), index=False)
        for yontem, satir in bozulmada_olc(tablo, temiz_skorlar, bozuk, bozuk_skorlar).items():
            for anahtar, deger in satir.items():
                satirlar[list(temiz_skorlar).index(yontem)][anahtar] = deger
        for satir in satirlar:
            satir["temiz_bozuk_ortalama"] = (satir["ortalama_capraz_dengeli_hata"]
                                             + satir["bozuk_ortalama_dengeli_hata"]) / 2
    sonuc = pd.DataFrame(satirlar).set_index("yontem")
    dal_tablosu_yolu = METRIK_KLASORU / ("video_dal_birlestirme_" + ikili + ".csv")
    sonuc.to_csv(dal_tablosu_yolu)
    gosterilen = (100 * sonuc.drop(columns=[sutun for sutun in sonuc.columns
                                            if sutun.endswith("_auc")])).round(2)
    print(gosterilen.T.to_string())
    print("Ortalama EER'a göre (5.5):", dal_yontemi_sec(sonuc, "ortalama_eer"))
    secilen = dal_yontemi_sec(sonuc, "ortalama_capraz_dengeli_hata")
    print("Eşikli dengeli hataya göre (5.5d):", secilen, "|",
          round(100 * sonuc.loc[secilen, "ortalama_capraz_dengeli_hata"], 2))
    if secenekler.bozulmali_val:
        print("Temiz ve bozulmalı val'in ortalamasına göre (5.2):",
              dal_yontemi_sec(sonuc, "temiz_bozuk_ortalama"), "| öğrenilende:",
              round(100 * sonuc.loc[OGRENILEN, "temiz_bozuk_ortalama"], 2))
    print("Tablolar:", METRIK_KLASORU / "video_kare_birlestirme.csv", "ve", dal_tablosu_yolu)
    print("Video skorları:", skor_tablosu_yolu)
    print("Öğrenilen birleştirici:", birlestirici_yolu)


if __name__ == "__main__":
    main()
