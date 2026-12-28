"""Son video sisteminin görülmemiş üreticilerdeki başarısını, test kümesine dokunmadan tahmin eder
(PLAN.md 5.8a).

5.4b'de yalnızca GenVideo ile eğitilen, bozulmasız bir kare başlığı ölçülmüştü. Burada son
sistemin bütün parçaları her katta yeniden kurulur:
- eğitim üreticilerinden (SVD, OpenSora, Latte, pika) biri dışarıda bırakılır;
- yüz ve kare başlıkları son sistemdeki gibi (iki veri seti, train ve bozulmalı kopyası, aynı
  model ve parametreler) dışarıdaki üreticinin videoları çıkarılarak eğitilir;
- dalların video skorları son sistemin kare yöntemiyle hesaplanır; öğrenilen birleştirici val'den
  dışarıdaki üreticinin videoları çıkarılarak eğitilir.
Ölçümler (her katta):
- görülmemiş: dışarıdaki üreticinin bütün train ve val videoları, GenVideo val gerçeklerine karşı
  (üretici eğitimde hiç görülmediği için train videoları da kullanılabilir);
- görülmüş: kalan üreticilerin val videoları, aynı gerçeklere karşı;
- Celeb-DF val (Celeb-DF her katta eğitimde; katın sistemini bozmadığını görmek için);
- görülmemiş, Celeb-DF gerçeklerine karşı: dışarıdaki üreticinin videoları, Celeb-DF val'in
  gerçeklerine karşı. GenVideo'nun gerçekleri modelin çok iyi tanıdığı tek bir kaynaktan geliyor
  (5.8a'da kare dalı logit'lerinin ortancası −90); bu ölçüm başka bir kaynaktan gelen gerçeklere
  karşı ne olduğunu gösterir (PLAN.md 5.8, KARARLAR.md 31). İçerik de farklı (Celeb-DF'de hep
  yüz var); kesin değil, yaklaşık bir gösterge.
--dis-gercek msrvtt ile iki ölçüm daha (PLAN.md 5.8g): eğitimde hiç kullanılmayan bir kaynaktan
gelen gerçek videolar (MSR-VTT) katın sistemiyle skorlanır; görülmemiş ve görülmüş sahteler bu
gerçeklere karşı ölçülür. Bu ölçümlerin yanlış alarm sütunları MSR-VTT gerçeklerinde "sahte"
denilen pay. MSR-VTT videoları birleştiricinin eğitimine girmez; öteki dört ölçüm değişmez.
--ek-gercek kinetics ile Kinetics'in gerçek videoları da eğitime eklenir (PLAN.md 5.8g, adım 2):
train ve bozulmalı kopyası iki dalın başlıklarına, val'i birleştiriciye girer. Ölçümlerin
tanımları değişmez (görülmemiş ve görülmüş ölçümler yine GenVideo gerçeklerine, Celeb-DF ölçümleri
Celeb-DF'nin gerçeklerine karşı).
EER ve AUC'nin yanında yakalanan pay ve yanlış alarm iki eşikte verilir: 0 (olasılık 0,5) ve son
sistemin eşiği (video_esik.yaml). Katların sistemleri son sistemle tam aynı veriyle eğitilmediği
için son sistemin eşiği onlara tam uymayabilir; yaklaşık bir gösterge. Kare dalının tek başına
EER'ı da yazılır (5.4b ile karşılaştırmak için).

Öğrenilen birleştirici, görülmemiş ölçümde kullanılan GenVideo val gerçeklerini de görüyor
(4 parametre; video_birlestir.py'deki gibi küçük bir iyimserlik).

Her videonun dal ve son skorları da kaydedilir; 5.8b (eşik ve kalibrasyon) bu tabloyla yapılır.
Test bölümleri ve test üreticileri (SEINE, ZeroScope) hiç okunmaz.

--haric ile verilen üreticiler hiçbir katta eğitime, birleştiriciye ve ölçümlere girmez. Yeni bir
üretici eklendiğinde öznitelik dosyaları baştan çıkarıldığı için (satır sırası değişiyor) başlangıç
sayısı yeni dosyalarla, yeni üreticiler hariç tutularak yeniden ölçülür; yeni üreticilerin kazancı
bu sayıyla karşılaştırılır (PLAN.md 5.8e).

--oznitelik ile başlıklar başka bir öznitelik klasöründen eğitilir ve skorlanır: son çıktı (clip)
ya da CLIP'in ara katman grupları (ör. clip_ara_orta; PLAN.md 5.8c). Varsayılanı son sistemin
özniteliği (video_clip.yaml, birlestirme.oznitelik). İki dal da aynı klasörü kullanır; kurgu aynı
kalır. Öznitelik clip değilse çıktıların adına _<öznitelik> eklenir (--ad verilse de).

Kullanım (proje kökünden):
    python araclar/video_uretici_disarida.py
    python araclar/video_uretici_disarida.py --ureticiler Latte
    python araclar/video_uretici_disarida.py --haric VideoCrafter DynamiCrafter SD
    python araclar/video_uretici_disarida.py --haric VideoCrafter DynamiCrafter SD \
        --dis-gercek msrvtt
    python araclar/video_uretici_disarida.py --haric VideoCrafter DynamiCrafter SD \
        --dis-gercek msrvtt --ek-gercek kinetics
    python araclar/video_uretici_disarida.py --ureticiler Latte OpenSora SVD pika \
        --ad yeni_ureticiler
    python araclar/video_uretici_disarida.py --ureticiler Latte OpenSora SVD pika \
        --dis-gercek msrvtt --ad yeni_ureticiler --oznitelik clip_ara_orta
"""

import argparse
import time

import numpy as np
import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE, ayar_yukle
from deepfake_tespit.degerlendirme.birlestirme import OGRENILEN, birlestirici_egit
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla, metrikleri_hesapla
from deepfake_tespit.degerlendirme.video_sistemi import (
    CLIP_KLASORU,
    dal_skorlari,
    oznitelik_eki,
    oznitelik_klasoru,
    oznitelik_secenekleri,
    sistem_degeri,
    sistem_oku,
    son_skorlar,
)
from deepfake_tespit.mimariler.video_baslik import baslik_egit, baslik_olustur, karelere_ac
from deepfake_tespit.oznitelikler.video_oznitelik import egitim_bolumleri, veri_setlerini_oku
from deepfake_tespit.veri_isleme.video.tablo import KINETICS, MSRVTT, MSRVTT_BOLUMU

VERI_SETLERI = ["celebdf_v2", "genvideo"]
URETILMIS_VERI_SETI = "genvideo"
CELEBDF_VERI_SETI = "celebdf_v2"
# Eğitime eklenebilecek gerçek video kaynakları (train, bozulmalı kopyası ve val bölümleriyle).
EK_GERCEK_VERI_SETLERI = [KINETICS]
GERCEK_ALT_KUMESI = "gercek"
KAYNAKLAR = ["yuz", "kare"]
# Skor tablosundaki roller: katın val videoları (birleştirici bunlarla eğitilir), dışarıdaki
# üreticinin videoları ve eğitimde hiç kullanılmayan kaynaktan gelen gerçek videolar.
ROL_VAL = "val"
ROL_GORULMEMIS = "gorulmemis"
ROL_DIS_GERCEK = "dis_gercek"
# Eğitimde kullanılmayan gerçek video kaynakları ve skorlanan bölümleri.
DIS_GERCEK_BOLUMLERI = {MSRVTT: MSRVTT_BOLUMU}
CIKTI_ADI = "video_uretici_disarida"
GOSTERILEN_ORANLAR = ["eer", "kare_dali_eer", "yakalanan_0", "yakalanan_esik", "yanlis_alarm_0",
                      "yanlis_alarm_esik"]


# Komut satırı seçeneklerini okur. Öznitelik klasörünün seçenekleri son çıktı ve ayar dosyasındaki
# ara katman grupları; varsayılanı son sistemin özniteliği.
def secenekleri_oku(ara_gruplar, sistem_ozniteligi):
    ayristirici = argparse.ArgumentParser(description="Son video sistemini, her eğitim üreticisini "
                                                      "sırayla dışarıda bırakarak ölçer.")
    ayristirici.add_argument("--ureticiler", nargs="+", default=None,
                             help="Yalnızca bu üreticiler dışarıda bırakılır; çıktıların adına "
                                  "_kismi eklenir.")
    ayristirici.add_argument("--haric", nargs="+", default=[],
                             help="Bu üreticiler hiçbir katta kullanılmaz (eğitim, birleştirici, "
                                  "ölçüm); çıktıların adına _haric eklenir.")
    ayristirici.add_argument("--ad", default=None,
                             help="Çıktıların adına _kismi ve _haric yerine bu ek eklenir "
                                  "(ör. yeni_ureticiler).")
    ayristirici.add_argument("--dis-gercek", nargs="+", default=[],
                             choices=sorted(DIS_GERCEK_BOLUMLERI),
                             help="Eğitimde kullanılmayan bu kaynağın gerçek videolarına karşı da "
                                  "ölçer; --ad verilmezse çıktıların adına kaynağın adı eklenir.")
    ayristirici.add_argument("--ek-gercek", nargs="+", default=[], choices=EK_GERCEK_VERI_SETLERI,
                             help="Bu kaynağın gerçek videolarını da eğitime ve birleştiriciye "
                                  "ekler; --ad verilmezse çıktıların adına _ek_<kaynak> eklenir.")
    ayristirici.add_argument("--oznitelik", default=sistem_ozniteligi,
                             choices=oznitelik_secenekleri(ara_gruplar),
                             help="Başlıkların öznitelik klasörü (veri/islenmis/video/<ad>); "
                                  "clip dışındaysa çıktıların adına _<ad> eklenir.")
    return ayristirici.parse_args()


# Katlarda eğitilecek başlıkların son sistemin başlıklarıyla aynı kurguda olduğunu denetler: adlar
# kaynak + "_birlesik" + ("_bozulmali") + "_" + model + (öznitelik eki) biçiminde olmalı.
def baslik_adlarini_denetle(birlestirme, disarida_ayari):
    for kaynak in KAYNAKLAR:
        beklenen = (kaynak + "_birlesik" + ("_bozulmali" if disarida_ayari["bozulmali"] else "")
                    + "_" + disarida_ayari["model"]
                    + oznitelik_eki(sistem_degeri(birlestirme, "oznitelik")))
        if birlestirme[kaynak + "_basligi"] != beklenen:
            raise ValueError("video_clip.yaml'daki " + kaynak + " başlığı ("
                             + birlestirme[kaynak + "_basligi"] + ") uretici_disarida ayarlarıyla "
                             "kurulan başlık (" + beklenen + ") değil.")


# Bir kaynağın eğitim bölümlerini (train ve bozulmalı kopyaları) verilen veri setlerinden okur.
def egitim_verisini_oku(kaynak, bolumler, veri_setleri, clip_klasoru=CLIP_KLASORU):
    parcalar = [veri_setlerini_oku(clip_klasoru / kaynak, veri_setleri, bolum)
                for bolum in bolumler]
    return (np.concatenate([parca[0] for parca in parcalar]),
            pd.concat([parca[1] for parca in parcalar], ignore_index=True))


# Bir tablodaki, verilen üreticilerden birine ait GenVideo videolarını gösteren maskeyi döndürür.
# Tek bir üretici adı da verilebilir.
def disaridaki_maskesi(bilgi, ureticiler):
    ureticiler = [ureticiler] if isinstance(ureticiler, str) else list(ureticiler)
    return ((bilgi["veri_seti"] == URETILMIS_VERI_SETI)
            & bilgi["alt_kume"].isin(ureticiler)).to_numpy()


# Başlığı, dışarıdaki üreticinin ve hariç tutulan üreticilerin videoları çıkarılmış eğitim
# verisiyle eğitip döndürür.
def disarida_egit(oznitelikler, bilgi, uretici, model_adi, parametreler, haric=()):
    kalan = ~disaridaki_maskesi(bilgi, [uretici, *haric])
    kareler, kare_etiketleri = karelere_ac(oznitelikler[kalan], bilgi["etiket"].to_numpy()[kalan])
    return baslik_egit(baslik_olustur(model_adi, parametreler), kareler, kare_etiketleri)


# Katın başlıklarıyla val'in (eğitime eklenen gerçek kaynakların val'i dahil), dışarıdaki
# üreticinin train videolarının ve (verilirse) dış gerçek kaynakların videolarının dal skorlarını
# hesaplar, birleştiriciyi katın val videolarıyla eğitir ve son skorları ekler. Hariç tutulan
# üreticilerin videoları tablodan çıkarılır. Video başına bir satır.
def kat_skorlari(basliklar, uretici, birlestirme, haric=(), dis_gercek=(), ek_gercek=(),
                 clip_klasoru=CLIP_KLASORU):
    yontem = birlestirme["kare_yontemi"]
    en_yuksek_sayisi = birlestirme["en_yuksek_sayisi"]
    val = dal_skorlari(basliklar["yuz"], basliklar["kare"], VERI_SETLERI + list(ek_gercek), "val",
                       yontem, en_yuksek_sayisi, clip_klasoru).assign(bolum="val")
    val = val[~disaridaki_maskesi(val, haric)]
    val["rol"] = np.where(disaridaki_maskesi(val, uretici), ROL_GORULMEMIS, ROL_VAL)
    train = dal_skorlari(basliklar["yuz"], basliklar["kare"], [URETILMIS_VERI_SETI], "train",
                         yontem, en_yuksek_sayisi, clip_klasoru)
    train = train[disaridaki_maskesi(train, uretici)].assign(bolum="train", rol=ROL_GORULMEMIS)
    dislar = [dal_skorlari(basliklar["yuz"], basliklar["kare"], [ad], DIS_GERCEK_BOLUMLERI[ad],
                           yontem, en_yuksek_sayisi, clip_klasoru)
              .assign(bolum=DIS_GERCEK_BOLUMLERI[ad], rol=ROL_DIS_GERCEK)
              for ad in dis_gercek]
    tablo = pd.concat([val, train, *dislar], ignore_index=True)
    if (tablo.loc[tablo["rol"] == ROL_DIS_GERCEK, "etiket"] != ETIKET_GERCEK).any():
        raise ValueError("Dış gerçek kaynakta etiketi sahte olan video var.")
    birlestirici = None
    if birlestirme["dal_yontemi"] == OGRENILEN:
        egitim = tablo[tablo["rol"] == ROL_VAL]
        birlestirici = birlestirici_egit(egitim["yuz"], egitim["kare"], egitim["etiket"])
    tablo["son"] = son_skorlar(tablo, birlestirme["dal_yontemi"], birlestirici)
    return tablo.assign(disaridaki=uretici)


# Katın skor tablosundan dört ölçümün (görülmemiş, görülmüş, Celeb-DF, görülmemiş sahteler
# Celeb-DF gerçeklerine karşı) satırlarını hesaplar. Tabloda dış gerçek kaynaklar varsa her biri
# için iki ölçüm daha: görülmemiş ve görülmüş sahteler o kaynağın gerçeklerine karşı.
def olcumleri_hesapla(tablo, esik):
    etiketler = tablo["etiket"].to_numpy()
    val = (tablo["rol"] == ROL_VAL).to_numpy()
    uretilmis = (tablo["veri_seti"] == URETILMIS_VERI_SETI).to_numpy()
    celebdf = (tablo["veri_seti"] == CELEBDF_VERI_SETI).to_numpy()
    gercek = etiketler == ETIKET_GERCEK
    sahte = etiketler == ETIKET_SAHTE
    gorulmemis = (tablo["rol"] == ROL_GORULMEMIS).to_numpy()
    olcumler = [("gorulmemis", val & uretilmis & gercek, gorulmemis),
                ("gorulmus", val & uretilmis & gercek, val & uretilmis & sahte),
                ("celebdf_v2", val & celebdf & gercek, val & celebdf & sahte),
                ("gorulmemis_celebdf_gercek", val & celebdf & gercek, gorulmemis)]
    dis = (tablo["rol"] == ROL_DIS_GERCEK).to_numpy()
    for ad in sorted(set(tablo.loc[dis, "veri_seti"])):
        kaynagin_gercekleri = dis & (tablo["veri_seti"] == ad).to_numpy()
        olcumler += [("gorulmemis_" + ad, kaynagin_gercekleri, gorulmemis),
                     ("gorulmus_" + ad, kaynagin_gercekleri, val & uretilmis & sahte)]
    son = tablo["son"].to_numpy()
    satirlar = []
    for olcum, gercekler, sahteler in olcumler:
        secili = gercekler | sahteler
        metrikler = metrikleri_hesapla(etiketler[secili], son[secili])
        satirlar.append({
            "disaridaki": tablo["disaridaki"].iloc[0],
            "olcum": olcum,
            "gercek": int(gercekler.sum()),
            "sahte": int(sahteler.sum()),
            "eer": metrikler["eer"],
            "auc": metrikler["auc"],
            "kare_dali_eer": eer_hesapla(etiketler[secili], tablo["kare"].to_numpy()[secili])[0],
            "yakalanan_0": float(np.mean(son[sahteler] > 0)),
            "yakalanan_esik": float(np.mean(son[sahteler] > esik)),
            "yanlis_alarm_0": float(np.mean(son[gercekler] > 0)),
            "yanlis_alarm_esik": float(np.mean(son[gercekler] > esik)),
        })
    return satirlar


# Oranları yüzdeye, AUC'yi dört basamağa yuvarlayıp gösterilecek tabloyu döndürür.
def gosterime_cevir(tablo):
    gosterilen = tablo.copy()
    for sutun in GOSTERILEN_ORANLAR:
        gosterilen[sutun] = (100 * gosterilen[sutun]).round(2)
    gosterilen["auc"] = gosterilen["auc"].round(4)
    return gosterilen


# Her eğitim üreticisini sırayla dışarıda bırakır, son sistemi yeniden kurup ölçer; ölçüm ve
# skor tablolarını kaydeder.
def main():
    ayarlar = ayar_yukle("video_clip.yaml")
    secenekler = secenekleri_oku(ayarlar["ara_katmanlar"],
                                 sistem_degeri(ayarlar["birlestirme"], "oznitelik"))
    clip_klasoru = oznitelik_klasoru(secenekler.oznitelik)
    birlestirme = ayarlar["birlestirme"]
    disarida_ayari = ayarlar["uretici_disarida"]
    baslik_adlarini_denetle(birlestirme, disarida_ayari)
    esik = sistem_oku(birlestirme=birlestirme)["esik"]
    model_adi = disarida_ayari["model"]
    parametreler = ayarlar["basliklar"]["parametreler"][model_adi]
    bolumler = egitim_bolumleri(disarida_ayari["bozulmali"], ayarlar["bozulma"]["kopya_sayisi"])

    egitim_veri_setleri = VERI_SETLERI + secenekler.ek_gercek
    egitim = {kaynak: egitim_verisini_oku(kaynak, bolumler, egitim_veri_setleri, clip_klasoru)
              for kaynak in KAYNAKLAR}
    kare_bilgisi = egitim["kare"][1]
    ureticiler = sorted(set(kare_bilgisi.loc[kare_bilgisi["veri_seti"] == URETILMIS_VERI_SETI,
                                             "alt_kume"]) - {GERCEK_ALT_KUMESI})
    haric = secenekler.haric
    bilinmeyen = sorted(set(haric) - set(ureticiler))
    if bilinmeyen:
        raise ValueError("Eğitimde olmayan üretici hariç tutulamaz: " + ", ".join(bilinmeyen))
    ureticiler = [uretici for uretici in ureticiler if uretici not in haric]
    kismi = secenekler.ureticiler is not None
    if kismi:
        bilinmeyen = sorted(set(secenekler.ureticiler) - set(ureticiler))
        if bilinmeyen:
            raise ValueError("Eğitimde olmayan üretici: " + ", ".join(bilinmeyen)
                             + ". Seçenekler: " + ", ".join(ureticiler))
        ureticiler = [uretici for uretici in ureticiler if uretici in secenekler.ureticiler]
    print("Sistem:", birlestirme["yuz_basligi"], "+", birlestirme["kare_basligi"], "+",
          birlestirme["kare_yontemi"], "+", birlestirme["dal_yontemi"], "| eşik (logit):",
          round(esik, 4))
    print("Eğitim veri setleri:", egitim_veri_setleri, "| bölümler:", bolumler,
          "| öznitelik:", secenekler.oznitelik)
    print("Dışarıda bırakılacaklar:", ureticiler, "| hariç:", haric if haric else "yok",
          "| dış gerçek:", secenekler.dis_gercek if secenekler.dis_gercek else "yok")
    for kaynak in KAYNAKLAR:
        print("  ", kaynak, "eğitim videoları:", len(egitim[kaynak][1]))

    satirlar = []
    tablolar = []
    for uretici in ureticiler:
        baslangic = time.time()
        basliklar = {kaynak: disarida_egit(egitim[kaynak][0], egitim[kaynak][1], uretici,
                                           model_adi, parametreler, haric)
                     for kaynak in KAYNAKLAR}
        tablo = kat_skorlari(basliklar, uretici, birlestirme, haric, secenekler.dis_gercek,
                             secenekler.ek_gercek, clip_klasoru)
        kat_satirlari = olcumleri_hesapla(tablo, esik)
        satirlar += kat_satirlari
        tablolar.append(tablo)
        print("  ", uretici, "dışarıda | süre (dk):", round((time.time() - baslangic) / 60, 1),
              "| görülmemiş EER:", round(100 * kat_satirlari[0]["eer"], 2),
              "| görülmüş EER:", round(100 * kat_satirlari[1]["eer"], 2),
              "| Celeb-DF EER:", round(100 * kat_satirlari[2]["eer"], 2),
              "| görülmemiş, Celeb-DF gerçeklerine karşı:", round(100 * kat_satirlari[3]["eer"], 2))
        for satir in kat_satirlari[4:]:
            print("     ", satir["olcum"], "| EER:", round(100 * satir["eer"], 2),
                  "| gerçeklerde yanlış alarm (eşik):", round(100 * satir["yanlis_alarm_esik"], 2))

    sonuc = pd.DataFrame(satirlar)
    ek = ("_" + secenekler.ad if secenekler.ad
          else ("_haric" if haric else "") + ("_kismi" if kismi else "")
          + "".join("_ek_" + ad for ad in secenekler.ek_gercek)
          + "".join("_" + ad for ad in secenekler.dis_gercek))
    ek += oznitelik_eki(secenekler.oznitelik)
    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    olcum_yolu = METRIK_KLASORU / (CIKTI_ADI + ek + ".csv")
    skor_yolu = METRIK_KLASORU / (CIKTI_ADI + "_skorlar" + ek + ".csv")
    sonuc.to_csv(olcum_yolu, index=False)
    pd.concat(tablolar, ignore_index=True).to_csv(skor_yolu, index=False)

    print()
    print("Katlar (%; AUC hariç; eşik: son sistemin eşiği):")
    print(gosterime_cevir(sonuc).to_string(index=False))
    print()
    print("Katların ortalaması:")
    ortalama = sonuc.groupby("olcum", sort=False)[["eer", "auc"] + GOSTERILEN_ORANLAR[1:]].mean()
    print(gosterime_cevir(ortalama).to_string())
    print("Kaydedildi:", olcum_yolu, "ve", skor_yolu)


if __name__ == "__main__":
    main()
