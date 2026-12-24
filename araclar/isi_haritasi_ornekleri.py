"""Isı haritalarını gerçek modelle gözle kontrol etmek için val'den örnekler çizer (PLAN.md 7.2).

Her veri setinden üç video seçilir: skoru en yüksek sahte (en emin doğru), skoru en yüksek gerçek
(en emin yanlış alarm) ve skoru en düşük sahte (en emin kaçırılan). Her video tahminciyle
değerlendirilir; en şüpheli tam kare ve (varsa) en şüpheli yüz, kapatma haritalarıyla birlikte
çizilir. Kırmızı bölgeler skoru "sahte" yönüne, maviler "gerçek" yönüne itiyor. Test kümelerine
dokunulmaz; seçim kayıtlı val skorlarından yapılır.

Kullanım (proje kökünden):
    python araclar/isi_haritasi_ornekleri.py
"""

import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from deepfake_tespit.ayar import (  # noqa: E402
    ARA_VERI_KLASORU,
    ETIKET_GERCEK,
    ETIKET_SAHTE,
    RAPOR_KLASORU,
    VERI_KOKU,
    ayar_yukle,
)
from deepfake_tespit.degerlendirme.birlestirme import skor_tablosu_adi  # noqa: E402
from deepfake_tespit.degerlendirme.isi_haritasi import haritayi_boya  # noqa: E402
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU  # noqa: E402
from deepfake_tespit.degerlendirme.video_sistemi import son_skorlar  # noqa: E402
from deepfake_tespit.tahmin.video_tahminci import (  # noqa: E402
    VideoTahminci,
    en_supheli_kareler,
)

VERI_SETLERI = ["celebdf_v2", "genvideo"]
GRAFIK_YOLU = RAPOR_KLASORU / "grafikler" / "isi_haritasi_ornekleri_val.png"
# (açıklama, etiket, en yüksek skor mu)
SECIMLER = [("en emin doğru sahte", ETIKET_SAHTE, True),
            ("en emin yanlış alarm", ETIKET_GERCEK, True),
            ("en emin kaçırılan sahte", ETIKET_SAHTE, False)]
SUTUNLAR = ["kare", "kare haritası", "yüz", "yüz haritası"]
KAYNAK_ADLARI = {"kare": "kare", "yuz": "yüz"}


# Kayıtlı val dal skorlarından her veri seti için SECIMLER'deki videoları seçer.
def ornekleri_sec(tahminci):
    sistem = tahminci.sistem
    tablo = pd.read_csv(METRIK_KLASORU / skor_tablosu_adi(sistem["yuz_basligi"],
                                                          sistem["kare_basligi"]),
                        dtype={"dosya_id": str})
    tablo = tablo[tablo["kare_yontemi"] == sistem["kare_yontemi"]].reset_index(drop=True)
    tablo["son"] = son_skorlar(tablo, sistem["dal_yontemi"], tahminci.birlestirici)
    secilen = []
    for veri_seti in VERI_SETLERI:
        yollar = pd.read_csv(ARA_VERI_KLASORU / "video" / (veri_seti + "_tablo.csv"),
                             dtype={"dosya_id": str})[["dosya_id", "yol"]]
        parca = tablo[tablo["veri_seti"] == veri_seti].merge(yollar, on="dosya_id")
        for aciklama, etiket, en_yuksek in SECIMLER:
            sinif = parca[parca["etiket"] == etiket]
            satir = sinif.loc[sinif["son"].idxmax() if en_yuksek else sinif["son"].idxmin()]
            secilen.append({**satir.to_dict(), "aciklama": aciklama})
    return secilen


# Bir videonun en şüpheli karesini ve yüzünü haritalarıyla bir satıra çizer.
def satiri_ciz(eksenler, tahminci, ornek, ayarlar):
    sonuc = tahminci.tahmin_et(VERI_KOKU / ornek["yol"], dosya_id=ornek["dosya_id"])
    harita_ayarlari = ayarlar["isi_haritasi"]
    for kaynak, (kare_ekseni, harita_ekseni) in [("kare", eksenler[:2]), ("yuz", eksenler[2:])]:
        for eksen in (kare_ekseni, harita_ekseni):
            eksen.axis("off")
        if sonuc[kaynak + "_kareleri"] is None:
            kare_ekseni.text(0.5, 0.5, "yüz yok", ha="center", va="center")
            continue
        sira = en_supheli_kareler(sonuc[kaynak + "_kare_skorlari"], 1)[0]
        kare = sonuc[kaynak + "_kareleri"][sira]
        harita, temel = tahminci.isi_haritasi(kare, kaynak, harita_ayarlari["pencere"],
                                              harita_ayarlari["adim"], harita_ayarlari["batch"])
        kare_ekseni.imshow(kare)
        kare_ekseni.set_title(KAYNAK_ADLARI[kaynak] + " " + str(sira + 1) + ". kare | logit "
                              + str(round(temel, 2)), fontsize=8)
        harita_ekseni.imshow(haritayi_boya(kare, harita))
        harita_ekseni.set_title("en büyük etki " + str(round(float(abs(harita).max()), 2)),
                                fontsize=8)
    eksenler[0].text(-0.1, 0.5, ornek["veri_seti"] + "\n" + ornek["dosya_id"] + "\n"
                     + ornek["aciklama"] + "\nP(sahte) " + str(round(sonuc["olasilik"], 3)),
                     transform=eksenler[0].transAxes, ha="right", va="center", fontsize=8)


# Örnekleri seçer, haritaları hesaplar ve grafiği kaydeder.
def main():
    ayarlar = ayar_yukle("demo.yaml")
    tahminci = VideoTahminci.yukle()
    ornekler = ornekleri_sec(tahminci)
    sekil, eksenler = plt.subplots(len(ornekler), len(SUTUNLAR),
                                   figsize=(2.6 * len(SUTUNLAR), 2.6 * len(ornekler)))
    baslangic = time.time()
    for satir_eksenleri, ornek in zip(eksenler, ornekler):
        satiri_ciz(satir_eksenleri, tahminci, ornek, ayarlar)
    print("Video başına süre (sn, iki harita dahil):",
          round((time.time() - baslangic) / len(ornekler), 2))
    sekil.suptitle("Kapatma haritaları (val). Kırmızı: skoru sahte yönüne, mavi: gerçek yönüne "
                   "itiyor", fontsize=9)
    sekil.tight_layout()
    GRAFIK_YOLU.parent.mkdir(parents=True, exist_ok=True)
    sekil.savefig(GRAFIK_YOLU, dpi=150, bbox_inches="tight")
    print("Grafik:", GRAFIK_YOLU)


if __name__ == "__main__":
    main()
