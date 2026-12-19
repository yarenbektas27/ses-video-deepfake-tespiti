"""Son video sisteminin karar eşiğini val'de seçer (PLAN.md 5.5c).

Son skor, video_clip.yaml'daki yöntemlerle hesaplanır: kare skorlarından video skoru
(kare_yontemi) ve iki dalın birleştirilmesi (dal_yontemi). Her videonun iki dal skoru
video_birlestir.py'nin kaydettiği tablodan okunur; model yeniden çalıştırılmaz.

Seçim kuralı (önceden): iki veri setinin dengeli hatalarının ((yanlış alarm + kaçırılan) / 2)
ortalamasını en aza indiren eşik (`degerlendirme/esik.py`). Karşılaştırma için 0,5 ve iki veri
seti tek havuzdayken EER noktasındaki eşik de ölçülür; bunlar seçimi değiştirmez. Aynı val
kümesinde hem seçip hem ölçmek sonucu iyimser gösterir; ne kadar iyimser olduğu çapraz
doğrulamayla tahmin edilir (her video, kendisini görmeden seçilen bir eşikle karar alır).

Çıktılar raporlar/metrikler/ altında: video_esik_karsilastirma.csv, video_esik_alt_kumeler.csv
ve demonun okuyacağı video_esik.yaml.

Kullanım (proje kökünden):
    python araclar/video_birlestir.py
    python araclar/video_esik_sec.py
"""

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE, TOHUM, ayar_yukle
from deepfake_tespit.degerlendirme.birlestirme import dallari_birlestir
from deepfake_tespit.degerlendirme.esik import dengeli_esik_sec, hata_oranlari
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla

VERI_SETLERI = ["celebdf_v2", "genvideo"]
SABIT_ESIK = 0.5
SECILEN_KURAL = "dengeli"


# Kare dalı başlığının video skorlarını okur ve son sistemin skorunu ekler. Skorlar başka bir
# kare yöntemiyle hesaplanmışsa durur.
def skorlari_oku(birlestirme):
    yol = METRIK_KLASORU / ("video_dal_skorlari_" + birlestirme["kare_basligi"] + ".csv")
    if not yol.exists():
        raise FileNotFoundError(str(yol) + " yok; önce araclar/video_birlestir.py çalıştırılmalı.")
    tablo = pd.read_csv(yol, dtype={"dosya_id": str})
    kullanilan = sorted(set(tablo["kare_yontemi"]))
    if kullanilan != [birlestirme["kare_yontemi"]]:
        raise ValueError("Skorlar " + ", ".join(kullanilan) + " yöntemiyle hesaplanmış, ayarda "
                         + birlestirme["kare_yontemi"] + " yazıyor.")
    tablo["skor"] = dallari_birlestir(tablo["yuz"], tablo["kare"], birlestirme["dal_yontemi"])
    return tablo


# Eşiği (tek bir değer ya da video başına bir değer) veri setlerinde ölçer: yanlış alarm,
# yakalanan, dengeli hata ve iki veri setinin ortalama dengeli hatası.
def esigi_olc(tablo, kural, esikler):
    esikler = np.broadcast_to(np.asarray(esikler, dtype=np.float64), (len(tablo),))
    # Skor eşikten büyükse fark sıfırdan büyük; böylece video başına farklı eşik de ölçülebiliyor.
    farklar = tablo["skor"].to_numpy() - esikler
    etiketler = tablo["etiket"].to_numpy()
    satir = {"kural": kural, "esik": float(np.mean(esikler))}
    dengeli_hatalar = []
    for veri_seti in VERI_SETLERI:
        secili = (tablo["veri_seti"] == veri_seti).to_numpy()
        yanlis_alarm, kacirilan = hata_oranlari(etiketler[secili], farklar[secili], 0.0)
        satir[veri_seti + "_yanlis_alarm"] = yanlis_alarm
        satir[veri_seti + "_yakalanan"] = 1 - kacirilan
        satir[veri_seti + "_dengeli_hata"] = (yanlis_alarm + kacirilan) / 2
        dengeli_hatalar.append((yanlis_alarm + kacirilan) / 2)
    satir["ortalama_dengeli_hata"] = float(np.mean(dengeli_hatalar))
    return satir


# Val'i katlara böler; her katın videolarına öteki katlarda seçilen eşiği verir. Video başına
# eşikleri döndürür. Katlar veri seti ve etikete göre dengeli.
def capraz_esikler(tablo, kat_sayisi):
    etiketler = tablo["etiket"].to_numpy()
    skorlar = tablo["skor"].to_numpy()
    gruplar = tablo["veri_seti"].to_numpy()
    katmanlar = tablo["veri_seti"] + "_" + tablo["etiket"].astype(str)
    katlar = StratifiedKFold(n_splits=kat_sayisi, shuffle=True, random_state=TOHUM)
    esikler = np.zeros(len(tablo))
    for egitim, ayrilan in katlar.split(skorlar, katmanlar):
        esikler[ayrilan] = dengeli_esik_sec(etiketler[egitim], skorlar[egitim], gruplar[egitim])
    return esikler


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
          "| kare:", birlestirme["kare_yontemi"], "| dal:", birlestirme["dal_yontemi"])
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
    capraz = capraz_esikler(tablo, ayarlar["esik"]["capraz_dogrulama_katlari"])
    satirlar.append(esigi_olc(tablo, SECILEN_KURAL + "_capraz_dogrulama", capraz))
    sonuc = pd.DataFrame(satirlar).set_index("kural")
    sonuc.to_csv(METRIK_KLASORU / "video_esik_karsilastirma.csv")

    print()
    print("Eşikler:")
    print(sonuc["esik"].round(4).to_string())
    print("Çapraz doğrulamada katların eşikleri:", round(float(capraz.min()), 4), "-",
          round(float(capraz.max()), 4))
    print()
    print("Oranlar (%):")
    print((100 * sonuc.drop(columns="esik")).round(2).T.to_string())

    secilen = esikler[SECILEN_KURAL]
    alt_kumeler = alt_kume_tablosu(tablo, secilen)
    alt_kumeler.to_csv(METRIK_KLASORU / "video_esik_alt_kumeler.csv", index=False)
    print()
    print("Seçilen eşikte (", round(secilen, 4), ") alt kümelerde \"sahte\" denilen pay (%):")
    gosterilen = alt_kumeler.assign(sahte_denilen=(100 * alt_kumeler["sahte_denilen"]).round(2))
    print(gosterilen.to_string(index=False))

    kayit = {
        "esik": secilen,
        "kural": SECILEN_KURAL,
        "yuz_basligi": birlestirme["yuz_basligi"],
        "kare_basligi": birlestirme["kare_basligi"],
        "kare_yontemi": birlestirme["kare_yontemi"],
        "dal_yontemi": birlestirme["dal_yontemi"],
        "val": {veri_seti: {oran: float(sonuc.loc[SECILEN_KURAL, veri_seti + "_" + oran])
                            for oran in ["yanlis_alarm", "yakalanan"]}
                for veri_seti in VERI_SETLERI},
    }
    esik_yolu = METRIK_KLASORU / "video_esik.yaml"
    with open(esik_yolu, "w", encoding="utf-8") as dosya:
        yaml.safe_dump(kayit, dosya, allow_unicode=True, sort_keys=False)
    print()
    print("Seçilen eşik:", round(secilen, 4), "| kayıt:", esik_yolu)


if __name__ == "__main__":
    main()
