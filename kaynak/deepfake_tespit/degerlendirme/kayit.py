"""Deney sonuçlarını raporlar/ altına kaydeder ve deney günlüğüne satır ekler."""

import numpy as np
import yaml

from deepfake_tespit.ayar import RAPOR_KLASORU

METRIK_KLASORU = RAPOR_KLASORU / "metrikler"
DENEY_GUNLUGU = RAPOR_KLASORU / "deney_gunlugu.md"
GUNLUK_BASLIGI = (
    "# Deney günlüğü\n\n"
    "| Tarih | Öznitelik | Model | Dev EER | Dev AUC | Eğitim süresi (sn) |\n"
    "|---|---|---|---|---|---|\n"
)


# Metrikleri ve kullanılan ayarları raporlar/metrikler/<deney adı>.yaml dosyasına yazar.
def sonuclari_kaydet(deney_adi, kayit):
    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    with open(METRIK_KLASORU / (deney_adi + ".yaml"), "w", encoding="utf-8") as dosya:
        yaml.safe_dump(kayit, dosya, allow_unicode=True, sort_keys=False)


# Dev skorlarını ve etiketlerini kaydeder; ROC eğrileri bunlardan çizilir.
def dev_skorlarini_kaydet(deney_adi, etiketler, skorlar):
    METRIK_KLASORU.mkdir(parents=True, exist_ok=True)
    np.save(METRIK_KLASORU / (deney_adi + "_dev_skorlar.npy"), np.asarray(skorlar))
    np.save(METRIK_KLASORU / (deney_adi + "_dev_etiketler.npy"), np.asarray(etiketler))


# Deney günlüğüne bir satır ekler; dosya yoksa önce başlığını yazar. not_metni verilirse model
# adının yanına parantez içinde yazılır (ör. In-the-Wild geliştirme yarısındaki sonuç); tablonun
# sütunları değişmesin diye ayrı sütun açılmıyor.
def gunluge_yaz(tarih, oznitelik, model_adi, metrikler, egitim_suresi, not_metni=None,
                gunluk_yolu=DENEY_GUNLUGU):
    if not gunluk_yolu.exists() or gunluk_yolu.stat().st_size == 0:
        gunluk_yolu.parent.mkdir(parents=True, exist_ok=True)
        gunluk_yolu.write_text(GUNLUK_BASLIGI, encoding="utf-8")

    if not_metni:
        model_adi = model_adi + " (" + not_metni + ")"
    satir = ("| " + tarih + " | " + oznitelik + " | " + model_adi
             + " | " + str(round(100 * metrikler["eer"], 2)) + "%"
             + " | " + str(round(metrikler["auc"], 4))
             + " | " + str(round(egitim_suresi, 1)) + " |\n")
    with open(gunluk_yolu, "a", encoding="utf-8") as dosya:
        dosya.write(satir)
