"""Son video sisteminin karar eşiğini val'de seçer (PLAN.md 5.5c).

Skorlar logit (PLAN.md 5.5e); eşik de logit olarak seçilir ve olasılık karşılığıyla birlikte
yazılır. Son skor, video_clip.yaml'daki yöntemlerle hesaplanır: kare skorlarından video skoru
(kare_yontemi) ve iki dalın birleştirilmesi (dal_yontemi). Her videonun iki dal skoru
video_birlestir.py'nin kaydettiği tablodan okunur; model yeniden çalıştırılmaz.

Seçim kuralı (önceden): iki veri setinin dengeli hatalarının ((yanlış alarm + kaçırılan) / 2)
ortalamasını en aza indiren eşik (`degerlendirme/esik.py`). Karşılaştırma için 0,5 ve iki veri
seti tek havuzdayken EER noktasındaki eşik de ölçülür; bunlar seçimi değiştirmez. Aynı val
kümesinde hem seçip hem ölçmek sonucu iyimser gösterir; ne kadar iyimser olduğu çapraz
doğrulamayla tahmin edilir (her video, kendisini görmeden seçilen bir eşikle karar alır).

val'in bozulmalı kopyasının skorları varsa (video_birlestir.py --bozulmali-val, PLAN.md 5.2)
seçilen eşik orada da değiştirilmeden ölçülür.

Çıktılar raporlar/metrikler/ altında: video_esik_karsilastirma.csv, video_esik_alt_kumeler.csv
ve demonun okuyacağı video_esik.yaml.

Kullanım (proje kökünden):
    python araclar/video_birlestir.py
    python araclar/video_esik_sec.py
"""

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE, TOHUM, ayar_yukle
from deepfake_tespit.degerlendirme.birlestirme import (OGRENILEN, dallari_birlestir,
                                                       skor_tablosu_adi)
from deepfake_tespit.degerlendirme.esik import (capraz_esikler, dengeli_esik_sec,
                                                grup_hata_oranlari)
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla
from deepfake_tespit.degerlendirme.video_sistemi import sistem_degeri

VERI_SETLERI = ["celebdf_v2", "genvideo"]
# Logit 0, olasılığın 0,5 olduğu nokta.
SABIT_ESIK = 0.0
SECILEN_KURAL = "dengeli"
SKOR_OLCEGI = "logit"
BOZULMALI_VAL = "val_bozulmali1"


# Yüz ve kare başlıklarının video skorlarını okur ve son sistemin skorunu ekler. Skorlar logit
# değilse ya da başka bir kare yöntemiyle hesaplanmışsa durur.
def skorlari_oku(birlestirme, bolum="val"):
    yol = METRIK_KLASORU / skor_tablosu_adi(birlestirme["yuz_basligi"],
                                            birlestirme["kare_basligi"], bolum)
    if not yol.exists():
        raise FileNotFoundError(str(yol) + " yok; önce araclar/video_birlestir.py çalıştırılmalı.")
    tablo = pd.read_csv(yol, dtype={"dosya_id": str})
    if "skor_olcegi" not in tablo or set(tablo["skor_olcegi"]) != {SKOR_OLCEGI}:
        raise ValueError(str(yol) + " logit skorlarıyla yazılmamış (eski tablo); önce "
                         "araclar/video_birlestir.py yeniden çalıştırılmalı.")
    kullanilan = sorted(set(tablo["kare_yontemi"]))
    if kullanilan != [birlestirme["kare_yontemi"]]:
        raise ValueError("Skorlar " + ", ".join(kullanilan) + " yöntemiyle hesaplanmış, ayarda "
                         + birlestirme["kare_yontemi"] + " yazıyor.")
    if birlestirme["dal_yontemi"] != OGRENILEN:
        tablo["skor"] = dallari_birlestir(tablo["yuz"], tablo["kare"], birlestirme["dal_yontemi"])
        return tablo
    if OGRENILEN not in tablo:
        raise ValueError(str(yol) + " öğrenilen birleştirmenin skorlarını içermiyor; önce "
                         "araclar/video_birlestir.py yeniden çalıştırılmalı.")
    # Öğrenilen birleştirmede her video, kendisini görmeden eğitilen modelden gelen skoru
    # (çapraz doğrulama) kullanır; val'in tamamıyla eğitilen model yalnızca test ve demo için.
    tablo["skor"] = tablo[OGRENILEN]
    return tablo


# Eşiği (tek bir değer ya da video başına bir değer) veri setlerinde ölçer: yanlış alarm,
# yakalanan, dengeli hata ve iki veri setinin ortalama dengeli hatası.
def esigi_olc(tablo, kural, esikler):
    oranlar = grup_hata_oranlari(tablo["etiket"], tablo["skor"], tablo["veri_seti"], esikler)
    satir = {"kural": kural, "esik": float(np.mean(esikler)),
             "esik_olasilik": float(np.mean(expit(esikler)))}
    dengeli_hatalar = []
    for veri_seti in VERI_SETLERI:
        yanlis_alarm, kacirilan = oranlar[veri_seti]
        satir[veri_seti + "_yanlis_alarm"] = yanlis_alarm
        satir[veri_seti + "_yakalanan"] = 1 - kacirilan
        satir[veri_seti + "_dengeli_hata"] = (yanlis_alarm + kacirilan) / 2
        dengeli_hatalar.append((yanlis_alarm + kacirilan) / 2)
    satir["ortalama_dengeli_hata"] = float(np.mean(dengeli_hatalar))
    return satir


# Seçilen eşikte her alt kümede "sahte" denilen videoların payını döndürür: gerçeklerde yanlış
# alarm, sahtelerde yakalanan. Yüzü olan ve olmayan videolar ayrı satırlarda.
def alt_kume_tablosu(tablo, esik):
    tablo = tablo.assign(yuz_var=tablo["yuz"].notna())
    satirlar = []
    for (veri_seti, alt_kume, etiket, yuz_var), parca in tablo.groupby(
            ["veri_seti", "alt_kume", "etiket", "yuz_var"]):
        satirlar.append({"veri_seti": veri_seti, "alt_kume": alt_kume, "etiket": int(etiket),
                         "yuz_var": bool(yuz_var), "video": len(parca),
                         "sahte_denilen": float(np.mean(parca["skor"] > esik))})
    return pd.DataFrame(satirlar)


# Eşikleri karşılaştırır, seçilen eşiği ve tabloları kaydeder.
def main():
    ayarlar = ayar_yukle("video_clip.yaml")
    birlestirme = ayarlar["birlestirme"]
    tablo = skorlari_oku(birlestirme)
    etiketler = tablo["etiket"].to_numpy()
    skorlar = tablo["skor"].to_numpy()
    print("Son sistem:", birlestirme["yuz_basligi"], "+", birlestirme["kare_basligi"],
          "| kare:", birlestirme["kare_yontemi"], "| dal:", birlestirme["dal_yontemi"],
          "| öznitelik:", sistem_degeri(birlestirme, "oznitelik"))
    for veri_seti in VERI_SETLERI:
        parca = tablo[tablo["veri_seti"] == veri_seti]
        print(veri_seti, "| video:", len(parca),
              "| gerçek:", int((parca["etiket"] == ETIKET_GERCEK).sum()),
              "| sahte:", int((parca["etiket"] == ETIKET_SAHTE).sum()))

    esikler = {
        "sabit_0_5": SABIT_ESIK,
        "birlesik_eer": eer_hesapla(etiketler, skorlar)[1],
        SECILEN_KURAL: dengeli_esik_sec(etiketler, skorlar, tablo["veri_seti"].to_numpy()),
    }
    satirlar = [esigi_olc(tablo, kural, esik) for kural, esik in esikler.items()]
    capraz = capraz_esikler(etiketler, skorlar, tablo["veri_seti"].to_numpy(),
                            ayarlar["esik"]["capraz_dogrulama_katlari"], TOHUM)
    satirlar.append(esigi_olc(tablo, SECILEN_KURAL + "_capraz_dogrulama", capraz))
    sonuc = pd.DataFrame(satirlar).set_index("kural")
    sonuc.to_csv(METRIK_KLASORU / "video_esik_karsilastirma.csv")

    print()
    print("Eşikler (logit ve olasılık):")
    print(sonuc[["esik", "esik_olasilik"]].round(4).to_string())
    print("Çapraz doğrulamada katların eşikleri (logit):", round(float(capraz.min()), 4), "-",
          round(float(capraz.max()), 4))
    print()
    print("Oranlar (%):")
    print((100 * sonuc.drop(columns=["esik", "esik_olasilik"])).round(2).T.to_string())

    secilen = esikler[SECILEN_KURAL]
    alt_kumeler = alt_kume_tablosu(tablo, secilen)
    alt_kumeler.to_csv(METRIK_KLASORU / "video_esik_alt_kumeler.csv", index=False)
    print()
    print("Seçilen eşikte (logit", round(secilen, 4), ") alt kümelerde \"sahte\" denilen pay (%):")
    gosterilen = alt_kumeler.assign(sahte_denilen=(100 * alt_kumeler["sahte_denilen"]).round(2))
    print(gosterilen.to_string(index=False))

    kayit = {
        "esik": secilen,
        "esik_olasilik": float(expit(secilen)),
        "skor_olcegi": SKOR_OLCEGI,
        "kural": SECILEN_KURAL,
        "oznitelik": sistem_degeri(birlestirme, "oznitelik"),
        "yuz_basligi": birlestirme["yuz_basligi"],
        "kare_basligi": birlestirme["kare_basligi"],
        "kare_yontemi": birlestirme["kare_yontemi"],
        "dal_yontemi": birlestirme["dal_yontemi"],
        # Öğrenilen birleştirmede val'in tamamıyla eğitilen model (modeller/ altında).
        "birlestirici": ("video_dal_birlestirici_" + birlestirme["yuz_basligi"] + "_"
                         + birlestirme["kare_basligi"] + ".joblib"
                         if birlestirme["dal_yontemi"] == OGRENILEN else None),
        "val": {veri_seti: {oran: float(sonuc.loc[SECILEN_KURAL, veri_seti + "_" + oran])
                            for oran in ["yanlis_alarm", "yakalanan"]}
                for veri_seti in VERI_SETLERI},
    }
    bozuk_yolu = METRIK_KLASORU / skor_tablosu_adi(birlestirme["yuz_basligi"],
                                                   birlestirme["kare_basligi"], BOZULMALI_VAL)
    if bozuk_yolu.exists():
        # Eşik temiz val'de seçildi; bozulmalı val'e değiştirilmeden uygulanır.
        bozuk = esigi_olc(skorlari_oku(birlestirme, BOZULMALI_VAL), SECILEN_KURAL, secilen)
        print()
        print("Aynı eşik val'in bozulmalı kopyasında (%):")
        oranlar = pd.Series(bozuk).drop(["kural", "esik", "esik_olasilik"]).astype(float)
        print((100 * oranlar).round(2).to_string())
        kayit["val_bozulmali"] = {veri_seti: {oran: float(bozuk[veri_seti + "_" + oran])
                                              for oran in ["yanlis_alarm", "yakalanan"]}
                                  for veri_seti in VERI_SETLERI}
    esik_yolu = METRIK_KLASORU / "video_esik.yaml"
    with open(esik_yolu, "w", encoding="utf-8") as dosya:
        yaml.safe_dump(kayit, dosya, allow_unicode=True, sort_keys=False)
    print()
    print("Seçilen eşik: logit", round(secilen, 4), "| olasılık", round(float(expit(secilen)), 6),
          "| kayıt:", esik_yolu)


if __name__ == "__main__":
    main()
