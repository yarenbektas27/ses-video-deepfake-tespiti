"""CLIP öznitelikleri üzerinde başlık (lojistik regresyon ya da MLP) eğitir ve val'de ölçer.

Her kare ayrı bir örnek olarak eğitilir (etiketi videonun etiketi). Val'de her karenin skoru
alınır; video skoru kare skorlarının ortalaması. Kare skorları da kaydedilir, böylece 5.5'te
öteki birleştirme yöntemleri yeniden eğitmeden denenebilir. Toplam metriklerin yanında alt
kümeye ve çözünürlüğe göre EER ve AUC kaydedilir (KARARLAR.md 24).

Hangi (kaynak, veri seti) çiftlerinin eğitileceği video_clip.yaml'da (basliklar.egitimler).
Veri seti "birlesik" ise Celeb-DF ve GenVideo'nun train ve val'leri birleştirilir (5.5b); val
sonuçları veri setlerine göre de ayrılır.

--bozulmali ile train'in bozulmalı kopyaları da eğitime eklenir (5.2); başlığın adına
"_bozulmali" eklenir (ör. kare_birlesik_bozulmali_mlp). Val'in bozulmalı kopyası varsa başlık
orada da ölçülür.

--sbi ile (yalnızca yüz dalında) Celeb-DF train gerçeklerinden üretilen SBI kopyaları sahte örnek
olarak eğitime eklenir (5.3); başlığın adına "_sbi" eklenir (ör. yuz_birlesik_bozulmali_sbi_mlp).

--oznitelik ile başlık son çıktı (clip) yerine başka bir öznitelik klasöründen eğitilir, ör.
CLIP'in orta blokları (clip_ara_orta, PLAN.md 5.8c); başlığın adının sonuna "_<öznitelik>" eklenir
(ör. kare_birlesik_bozulmali_mlp_clip_ara_orta). Eski başlıkların üzerine yazılmaz.

Kullanım (proje kökünden):
    python araclar/clip_baslik_egit.py --model lojistik_regresyon
    python araclar/clip_baslik_egit.py --model mlp --kaynak yuz --veri-seti celebdf_v2
    python araclar/clip_baslik_egit.py --model mlp --veri-seti birlesik --bozulmali
    python araclar/clip_baslik_egit.py --model mlp --veri-seti birlesik --kaynak yuz \
        --bozulmali --sbi
    python araclar/clip_baslik_egit.py --model mlp --veri-seti birlesik --bozulmali \
        --oznitelik clip_ara_orta
"""

import argparse
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from deepfake_tespit.ayar import MODEL_KLASORU, ayar_yukle
from deepfake_tespit.degerlendirme.birlestirme import video_skoru
from deepfake_tespit.degerlendirme.kayit import (
    METRIK_KLASORU,
    dev_skorlarini_kaydet,
    gunluge_yaz,
    sonuclari_kaydet,
)
from deepfake_tespit.degerlendirme.metrikler import grup_metrikleri, metrikleri_hesapla
from deepfake_tespit.degerlendirme.video_sistemi import (
    oznitelik_eki,
    oznitelik_klasoru,
    oznitelik_secenekleri,
)
from deepfake_tespit.mimariler.klasik import skor_hesapla
from deepfake_tespit.mimariler.video_baslik import (
    BASLIK_ADLARI,
    baslik_egit,
    baslik_olustur,
    karelere_ac,
)
from deepfake_tespit.oznitelikler.clip_oznitelik import SON_CIKTI_KLASORU
from deepfake_tespit.oznitelikler.video_oznitelik import (
    egitim_bolumleri,
    oznitelik_parcasi_oku,
    veri_setlerini_oku,
)

GRUP_SUTUNLARI = ["veri_seti", "alt_kume", "cozunurluk"]
VERI_SETLERI = ["celebdf_v2", "genvideo"]
BIRLESIK = "birlesik"
BOZULMALI_VAL = "val_bozulmali1"
# Val'deki video skorunun birleştirme yöntemi; öteki yöntemler 5.5'te karşılaştırılacak.
BIRLESTIRME = "ortalama"


# Komut satırı seçeneklerini okur. Öznitelik seçenekleri son çıktı ve ayar dosyasındaki ara katman
# grupları.
def secenekleri_oku(ara_gruplar):
    ayristirici = argparse.ArgumentParser(description="CLIP öznitelikleri üzerinde başlık "
                                                      "eğitip val'de ölçer.")
    ayristirici.add_argument("--model", choices=BASLIK_ADLARI, required=True)
    ayristirici.add_argument("--kaynak", choices=["kare", "yuz"],
                             help="Yalnızca bu kaynak; verilmezse yaml'daki bütün çiftler.")
    ayristirici.add_argument("--bozulmali", action="store_true",
                             help="Train'in bozulmalı kopyalarını da eğitime ekler (PLAN.md 5.2).")
    ayristirici.add_argument("--sbi", action="store_true",
                             help="Celeb-DF'nin SBI kopyalarını yüz dalının eğitimine ekler "
                                  "(PLAN.md 5.3).")
    ayristirici.add_argument("--veri-seti", choices=VERI_SETLERI + [BIRLESIK],
                             help="Yalnızca bu veri seti; verilmezse yaml'daki bütün çiftler.")
    ayristirici.add_argument("--oznitelik", default=SON_CIKTI_KLASORU,
                             choices=oznitelik_secenekleri(ara_gruplar),
                             help="Öznitelik klasörü (veri/islenmis/video/<ad>); clip dışındaysa "
                                  "başlığın adına _<ad> eklenir.")
    return ayristirici.parse_args()


# Bir kaynağın bir bölümünü öznitelik klasöründen okur; veri seti "birlesik" ise iki veri setini
# art arda ekler. Video bilgilerine veri seti sütunu eklenir.
def bolum_oku(kaynak, veri_seti, bolum, klasor):
    return veri_setlerini_oku(klasor / kaynak,
                              VERI_SETLERI if veri_seti == BIRLESIK else [veri_seti], bolum)


# Başlığı val'in bozulmalı kopyasında ölçer; veri seti başına ve toplam EER ile AUC'yi döndürür.
# Kopya yoksa None.
def bozulmali_valde_olc(baslik, kaynak, veri_seti, klasor):
    try:
        X_bozuk, bozuk_bilgisi = bolum_oku(kaynak, veri_seti, BOZULMALI_VAL, klasor)
    except FileNotFoundError:
        return None
    kareler_bozuk, _ = karelere_ac(X_bozuk, bozuk_bilgisi["etiket"])
    skorlar = video_skoru(skor_hesapla(baslik, kareler_bozuk).reshape(X_bozuk.shape[:2]),
                          BIRLESTIRME)
    etiketler = bozuk_bilgisi["etiket"].to_numpy()
    sonuc = {"toplam": metrikleri_hesapla(etiketler, skorlar)}
    for satir in grup_metrikleri(etiketler, skorlar, bozuk_bilgisi["veri_seti"].to_numpy()):
        sonuc[satir["grup"]] = {"eer": satir["eer"], "auc": satir["auc"]}
    return sonuc


# Celeb-DF'nin SBI kopyalarını (öznitelik, bilgi) çiftleri olarak okur; bilgilere veri seti
# sütunu eklenir. SBI yalnızca yüz dalı içindir.
def sbi_parcalarini_oku(kaynak, kopya_sayisi, klasor):
    if kaynak != "yuz":
        raise ValueError("SBI kopyaları yalnızca yüz dalı için var.")
    parcalar = []
    for kopya in range(1, kopya_sayisi + 1):
        oznitelikler, bilgi = oznitelik_parcasi_oku(klasor / kaynak, "celebdf_v2",
                                                    "train_sbi" + str(kopya))
        parcalar.append((oznitelikler, bilgi.assign(veri_seti="celebdf_v2")))
    return parcalar


# Bir (kaynak, veri seti) çiftinde başlığı eğitir, val'de ölçer; modeli, metrikleri, grup
# metriklerini, video ve kare skorlarını ve günlük satırını kaydeder. Öznitelikler verilen
# öznitelik klasöründen okunur.
def ciftte_egit(kaynak, veri_seti, model_adi, parametreler, clip_ayarlari, bozulmali=False,
                sbi=False, oznitelik=SON_CIKTI_KLASORU):
    klasor = oznitelik_klasoru(oznitelik)
    parcalar = [bolum_oku(kaynak, veri_seti, bolum, klasor) for bolum in
                egitim_bolumleri(bozulmali, clip_ayarlari["bozulma"]["kopya_sayisi"])]
    if sbi:
        parcalar += sbi_parcalarini_oku(kaynak, clip_ayarlari["sbi"]["kopya_sayisi"], klasor)
    X_egitim = np.concatenate([oznitelikler for oznitelikler, _ in parcalar])
    egitim_bilgisi = pd.concat([bilgi for _, bilgi in parcalar], ignore_index=True)
    X_val, val_bilgisi = bolum_oku(kaynak, veri_seti, "val", klasor)
    y_val = val_bilgisi["etiket"].to_numpy()
    kareler_egitim, kare_etiketleri = karelere_ac(X_egitim, egitim_bilgisi["etiket"])
    kareler_val, _ = karelere_ac(X_val, y_val)
    print(kaynak, veri_seti, "| model:", model_adi, "| öznitelik:", oznitelik, "| train:",
          X_egitim.shape, "| val:", X_val.shape)

    baslangic = time.time()
    baslik = baslik_egit(baslik_olustur(model_adi, parametreler), kareler_egitim,
                         kare_etiketleri)
    egitim_suresi = time.time() - baslangic

    kare_skorlari = skor_hesapla(baslik, kareler_val).reshape(X_val.shape[:2])
    video_skorlari = video_skoru(kare_skorlari, BIRLESTIRME)
    metrikler = metrikleri_hesapla(y_val, video_skorlari)
    kare_metrikleri = metrikleri_hesapla(np.repeat(y_val, X_val.shape[1]), kare_skorlari.ravel())

    on_ad = ("video_clip_" + kaynak + "_" + veri_seti + ("_bozulmali" if bozulmali else "")
             + ("_sbi" if sbi else ""))
    deney_adi = on_ad + "_" + model_adi + oznitelik_eki(oznitelik)
    bozuk = bozulmali_valde_olc(baslik, kaynak, veri_seti, klasor)
    MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    joblib.dump(baslik, MODEL_KLASORU / (deney_adi + ".joblib"))
    np.save(METRIK_KLASORU / (deney_adi + "_val_kare_skorlari.npy"), kare_skorlari)

    grup_satirlari = []
    for sutun in GRUP_SUTUNLARI:
        for satir in grup_metrikleri(y_val, video_skorlari, val_bilgisi[sutun].to_numpy()):
            grup_satirlari.append({"sutun": sutun, **satir})
    gruplar = pd.DataFrame(grup_satirlari)
    gruplar.to_csv(METRIK_KLASORU / (deney_adi + "_val_gruplar.csv"), index=False)

    tarih = datetime.now().strftime("%Y-%m-%d %H:%M")
    sonuclari_kaydet(deney_adi, {
        "tarih": tarih,
        "kaynak": kaynak,
        "veri_seti": veri_seti,
        "model": model_adi,
        "model_parametreleri": parametreler,
        "clip": clip_ayarlari["model"],
        "oznitelik": oznitelik,
        "birlestirme": BIRLESTIRME,
        "egitim_suresi_sn": round(egitim_suresi, 1),
        # Kayıt dosyalarının ortak biçimi "dev_metrikleri"; burada ölçülen küme val (video
        # düzeyinde). Kare düzeyindeki metrikler ayrıca.
        "dev_metrikleri": metrikler,
        "kare_metrikleri": kare_metrikleri,
        "bozulmali_egitim": bozulmali,
        "sbi_egitim": sbi,
        "bozulmali_val_metrikleri": bozuk,
    })
    dev_skorlarini_kaydet(deney_adi, y_val, video_skorlari)
    gunluge_yaz(tarih, on_ad, model_adi + oznitelik_eki(oznitelik), metrikler,
                egitim_suresi, not_metni="val, video")

    print("   eğitim süresi (sn):", round(egitim_suresi, 1), "| val EER (video):",
          str(round(100 * metrikler["eer"], 2)) + "%", "| AUC:", round(metrikler["auc"], 4),
          "| kare EER:", str(round(100 * kare_metrikleri["eer"], 2)) + "%")
    # Birleşik eğitimde asıl önemli satırlar veri setlerine göre olanlar; tek sınıflı alt kümeler
    # öteki sınıfın iki veri setindeki bütün videolarıyla karşılaştırılıyor.
    gosterilen = gruplar[gruplar["sutun"].isin(["veri_seti", "alt_kume"])].copy()
    gosterilen["eer"] = (100 * gosterilen["eer"]).round(2)
    gosterilen["auc"] = gosterilen["auc"].round(4)
    print(gosterilen.to_string(index=False))
    if bozuk is not None:
        print("   bozulmalı val EER (video, %):",
              {grup: round(100 * deger["eer"], 2) for grup, deger in bozuk.items()})


# Ayarları okur ve seçilen (kaynak, veri seti) çiftlerinde başlığı eğitir.
def main():
    clip_ayarlari = ayar_yukle("video_clip.yaml")
    secenekler = secenekleri_oku(clip_ayarlari["ara_katmanlar"])
    parametreler = clip_ayarlari["basliklar"]["parametreler"][secenekler.model]
    for cift in clip_ayarlari["basliklar"]["egitimler"]:
        if secenekler.kaynak and cift["kaynak"] != secenekler.kaynak:
            continue
        if secenekler.veri_seti and cift["veri_seti"] != secenekler.veri_seti:
            continue
        ciftte_egit(cift["kaynak"], cift["veri_seti"], secenekler.model, parametreler,
                    clip_ayarlari, secenekler.bozulmali, secenekler.sbi, secenekler.oznitelik)


if __name__ == "__main__":
    main()
