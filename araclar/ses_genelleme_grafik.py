"""Ses modellerinin dev, ASVspoof eval ve In-the-Wild EER'lerini tek bir grafikte karşılaştırır.

In-the-Wild sonuçları konuşmacıya göre ayrılan test yarısından (Faz 3B; tam kümenin Faz 3
sonuçları genelleme_eer.csv'de kalıyor). Hepsi sessizlik kırpma açık modeller.

Kullanım (proje kökünden, degerlendir.py --itw-yarisi test çalıştırıldıktan sonra):
    python araclar/ses_genelleme_grafik.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from deepfake_tespit.ayar import RAPOR_KLASORU  # noqa: E402

METRIK_KLASORU = RAPOR_KLASORU / "metrikler"
GRAFIK_YOLU = RAPOR_KLASORU / "grafikler" / "ses_genelleme_eer.png"
TABLO_YOLU = METRIK_KLASORU / "ses_genelleme_ozet.csv"

GENELLEME_YOLU = METRIK_KLASORU / "genelleme_eer_itw_test.csv"

# (degerlendir.py'deki model adı, grafikteki etiket, dev metriklerinin bulunduğu dosya)
MODELLER = [
    ("lr_kirpma_acik", "LFCC\n+ lojistik reg.", "ses_lfcc_lojistik_regresyon.yaml"),
    ("svm_kirpma_acik", "LFCC\n+ SVM", "ses_lfcc_svm.yaml"),
    ("cnn_kirpma_acik", "CNN", "ses_log_spektrogram_cnn.yaml"),
    ("cnn_bozulmali_kirpma_acik", "CNN\nbozulmalı", "ses_log_spektrogram_bozulmali_cnn.yaml"),
    ("xlsr_orta_svm", "XLS-R orta\n+ SVM", "ses_xlsr_orta_svm.yaml"),
    ("xlsr_ince_ayar", "XLS-R\nince ayar", "ses_xlsr_ince_ayar.yaml"),
]
# (sütun adı, gösterim adı, renk). Renkler varsayılan kategorik paletin ilk üç sırası.
TESTLER = [
    ("dev", "Dev (bilinen saldırılar)", "#257de0"),
    ("asvspoof_eval", "ASVspoof eval (yeni saldırılar)", "#f47230"),
    ("in_the_wild_pencereli", "In-the-Wild test yarısı (gerçek dünya)", "#00b894"),
]
SANS_SEVIYESI = 50


# Dev EER'lerini metrik dosyalarından, test EER'lerini degerlendir.py'nin tablosundan okur.
def ozet_tablosu():
    genelleme = pd.read_csv(GENELLEME_YOLU, index_col="model")
    satirlar = []
    for model, etiket, dev_dosyasi in MODELLER:
        with open(METRIK_KLASORU / dev_dosyasi, encoding="utf-8") as dosya:
            dev_eer = yaml.safe_load(dosya)["dev_metrikleri"]["eer"]
        satirlar.append({
            "model": model, "etiket": etiket, "dev": round(100 * dev_eer, 2),
            "asvspoof_eval": genelleme.loc[model, "asvspoof_eval"],
            "in_the_wild_ilk_4sn": genelleme.loc[model, "in_the_wild_ilk_4sn"],
            "in_the_wild_pencereli": genelleme.loc[model, "in_the_wild_pencereli"],
        })
    return pd.DataFrame(satirlar)


# Her model için üç testin EER'sini yan yana çubuklarla çizer; %50 şans çizgisini ekler.
def grafik_ciz(tablo):
    sekil, eksen = plt.subplots(figsize=(11, 5))
    konumlar = np.arange(len(tablo))
    genislik = 0.26

    for sira, (sutun, ad, renk) in enumerate(TESTLER):
        cubuklar = eksen.bar(konumlar + (sira - 1) * genislik, tablo[sutun], genislik * 0.92,
                             color=renk, label=ad, zorder=3)
        # Yalnızca gerçek dünya çubuklarına değer yazılır; asıl mesaj orada.
        if sutun == "in_the_wild_pencereli":
            eksen.bar_label(cubuklar, fmt="%.0f", padding=2, fontsize=9, color="#333333")

    eksen.axhline(SANS_SEVIYESI, color="#555555", linestyle="--", linewidth=1, zorder=2)
    # Etiket son grubun sağındaki boşluğa yazılır ki çubuklarla çakışmasın.
    eksen.set_xlim(-0.6, len(tablo) - 0.4 + 0.5)
    eksen.text(len(tablo) + 0.05, SANS_SEVIYESI + 1.5, "şans\n(%50)", ha="right", va="bottom",
               fontsize=9, color="#555555")
    eksen.set_xticks(konumlar, tablo["etiket"], fontsize=9)
    eksen.set_ylabel("EER (%) — düşük daha iyi")
    eksen.set_ylim(0, 100)
    eksen.set_title("Laboratuvardan gerçek dünyaya: ses modellerinin hata oranı")
    eksen.grid(axis="y", alpha=0.3, zorder=0)
    for kenar in ("top", "right"):
        eksen.spines[kenar].set_visible(False)
    eksen.legend(loc="upper left", fontsize=9, frameon=False)

    GRAFIK_YOLU.parent.mkdir(parents=True, exist_ok=True)
    sekil.savefig(GRAFIK_YOLU, dpi=150, bbox_inches="tight")
    plt.close(sekil)


# Özet tabloyu kaydeder, ekrana yazar ve grafiği çizer.
def main():
    tablo = ozet_tablosu()
    tablo.drop(columns="etiket").to_csv(TABLO_YOLU, index=False)
    print(tablo.drop(columns="etiket").to_string(index=False))
    grafik_ciz(tablo)
    print("Tablo:", TABLO_YOLU)
    print("Grafik:", GRAFIK_YOLU)


if __name__ == "__main__":
    main()
