"""XLS-R'ı ASVspoof train kümesinde deepfake tespiti için ince ayarlar (Faz 3B.7, Colab).

Her epoch train'den rastgele 4 saniyelik kesitler alınır ve bozulmalar (MP3 dahil) uygulanır. Her
epoch sonunda dev'de ve In-the-Wild geliştirme yarısında (pencereli) ölçülür; geliştirme EER'ı en
düşük epoch'un ağırlıkları kaydedilir. Test kümelerine bakılmaz. Ayarlar: ayarlar/ses_xlsr.yaml
(model, ince_ayar, bozulma).

Colab'de --gecici-klasor verilir: en iyi model önce Colab'in diskine yazılır, eğitim bitince bir
kez modeller/ klasörüne (Drive) kopyalanır. Her iyileşmede Drive'a yazmak kotayı doldurabilir;
Drive, üzerine yazılan dosyaların eski sürümlerini de bir süre saklıyor.

Kullanım (proje kökünden):
    python araclar/egit_xlsr.py --sinir 2000 --epoch 1 --gecici-klasor /content/xlsr_egitim
    python araclar/egit_xlsr.py --gecici-klasor /content/xlsr_egitim
"""

import argparse
import shutil
import time
from datetime import datetime
from pathlib import Path

from torch.utils.data import DataLoader

from deepfake_tespit.ayar import MODEL_KLASORU, ayar_yukle
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU, gunluge_yaz, sonuclari_kaydet
from deepfake_tespit.egitim.egitici import cihaz_sec
from deepfake_tespit.egitim.ince_ayar import ince_ayar_egit
from deepfake_tespit.mimariler.ses_xlsr import model_olustur
from deepfake_tespit.veri_isleme.bolme import itw_yarisi_sec
from deepfake_tespit.veri_isleme.ses.veri_kumesi import (
    SesVeriKumesi,
    TemsilVeriKumesi,
    pencereleri_birlestir,
    sinif_oraniyla_ornekle,
    tablo_oku,
)
from deepfake_tespit.yardimci.tohum import tohum_sabitle

DENEY_ADI = "ses_xlsr_ince_ayar"


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="XLS-R'ı ince ayarlar.")
    ayristirici.add_argument("--sinir", type=int,
                             help="Train, dev ve In-the-Wild geliştirme yarısından sınıf oranını "
                                  "koruyarak yaklaşık N kayıt alır (kısa deneme için).")
    ayristirici.add_argument("--epoch", type=int,
                             help="Epoch sayısı; verilmezse ses_xlsr.yaml'daki değer.")
    ayristirici.add_argument("--gecici-klasor",
                             help="En iyi modelin eğitim sırasında yazılacağı klasör; eğitim "
                                  "bitince modeller/ klasörüne kopyalanır.")
    ayristirici.add_argument("--model",
                             help="Hugging Face model adı veya yerel klasör; verilmezse "
                                  "ses_xlsr.yaml'daki model.")
    return ayristirici.parse_args()


# Eğitim, dev ve In-the-Wild geliştirme yarısının tablolarını okur; denemede alt küme alır.
def tablolari_oku(sinir):
    egitim = sinif_oraniyla_ornekle(tablo_oku("asvspoof2019", "train"), sinir)
    dev = sinif_oraniyla_ornekle(tablo_oku("asvspoof2019", "dev"), sinir)
    gelistirme = itw_yarisi_sec(tablo_oku("in_the_wild"), "gelistirme")
    return egitim, dev, sinif_oraniyla_ornekle(gelistirme, sinir)


# Üç veri kümesinin yükleyicilerini kurar. Eğitimde her epoch rastgele kesit ve bozulma; dev'de
# kaydın başından tek kesit; In-the-Wild'da kaydın tamamını kapsayan pencereler.
def yukleyicileri_olustur(tablolar, on_isleme_ayarlari, xlsr_ayarlari, cihaz):
    ince_ayar = xlsr_ayarlari["ince_ayar"]
    is_sayisi = ince_ayar["is_sayisi"]
    ortak = {"num_workers": is_sayisi, "persistent_workers": is_sayisi > 0,
             "pin_memory": cihaz.type == "cuda"}
    egitim, dev, gelistirme = tablolar
    return {
        # Son yarım batch atlanır; tek örnekli bir batch'in kaybı gürültülü oluyor.
        "egitim": DataLoader(SesVeriKumesi(egitim, on_isleme_ayarlari, egitim_mi=True,
                                           bozulma_ayarlari=xlsr_ayarlari["bozulma"]),
                             batch_size=ince_ayar["batch"], shuffle=True, drop_last=True,
                             **ortak),
        "dev": DataLoader(SesVeriKumesi(dev, on_isleme_ayarlari),
                          batch_size=ince_ayar["degerlendirme_batch"], **ortak),
        "gelistirme": DataLoader(
            TemsilVeriKumesi(gelistirme, on_isleme_ayarlari,
                             pencere_adimi_sn=xlsr_ayarlari["temsil"]["pencere_adimi_sn"]),
            batch_size=ince_ayar["degerlendirme_batch"], collate_fn=pencereleri_birlestir,
            **ortak),
    }


# Öğrenilen katman ağırlıklarını 3B.5'teki katman gruplarına göre toplar; modelin hangi
# katmanlara güvendiği, klasik koldaki "orta katmanlar en iyi" bulgusuyla karşılaştırılabilsin.
def grup_agirliklari(katman_olasiliklari, katman_gruplari):
    return {grup: round(sum(katman_olasiliklari[ilk:son + 1]), 3)
            for grup, (ilk, son) in katman_gruplari.items() if grup != "hepsi"}


# Ayarları okur, modeli eğitir; en iyi modeli, sonuçları ve epoch günlüğünü kaydeder.
def main():
    secenekler = secenekleri_oku()
    xlsr_ayarlari = ayar_yukle("ses_xlsr.yaml")
    ince_ayar = xlsr_ayarlari["ince_ayar"]
    if secenekler.epoch:
        ince_ayar["epoch_sayisi"] = secenekler.epoch
    on_isleme_ayarlari = ayar_yukle("ses_veri.yaml")["on_isleme"]
    model_adi = secenekler.model or xlsr_ayarlari["model"]["ad"]
    deney_adi = DENEY_ADI + ("_deneme" if secenekler.sinir else "")

    tohum_sabitle()
    cihaz = cihaz_sec()
    tablolar = tablolari_oku(secenekler.sinir)
    yukleyiciler = yukleyicileri_olustur(tablolar, on_isleme_ayarlari, xlsr_ayarlari, cihaz)

    model = model_olustur(model_adi, ince_ayar)
    if ince_ayar["gradyan_kontrol_noktasi"]:
        model.xlsr.gradient_checkpointing_enable()
    egitilebilir = sum(parametre.numel() for parametre in model.parameters()
                       if parametre.requires_grad)
    print("Deney:", deney_adi, "| cihaz:", cihaz,
          "| eğitilebilir parametre (milyon):", round(egitilebilir / 1e6, 1))
    print("Train:", len(tablolar[0]), "| dev:", len(tablolar[1]),
          "| In-the-Wild geliştirme:", len(tablolar[2]), "kayıt",
          "| epoch başına adım:", len(yukleyiciler["egitim"]))

    kayit_klasoru = Path(secenekler.gecici_klasor) if secenekler.gecici_klasor else MODEL_KLASORU
    kayit_yolu = kayit_klasoru / (deney_adi + ".pt")
    baslangic = time.time()
    en_iyi = ince_ayar_egit(
        model, yukleyiciler, tablolar[0]["etiket"], tablolar[2]["etiket"].to_numpy(), ince_ayar,
        cihaz, kayit_yolu=kayit_yolu,
        gunluk_yolu=METRIK_KLASORU / (deney_adi + "_epochlar.csv"),
        ek_bilgi={"model_adi": model_adi, "ince_ayar_ayarlari": ince_ayar,
                  "on_isleme_ayarlari": on_isleme_ayarlari},
        bildir=print,
    )
    egitim_suresi = time.time() - baslangic
    if secenekler.gecici_klasor:
        MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kayit_yolu, MODEL_KLASORU / kayit_yolu.name)

    gruplar = grup_agirliklari(en_iyi["katman_olasiliklari"],
                               xlsr_ayarlari["temsil"]["katman_gruplari"])
    tarih = datetime.now().strftime("%Y-%m-%d %H:%M")
    sonuclari_kaydet(deney_adi, {
        "tarih": tarih,
        "model": model_adi,
        "model_parametreleri": {"ince_ayar": ince_ayar, "bozulma": xlsr_ayarlari["bozulma"]},
        "en_iyi_epoch": en_iyi["epoch"],
        "egitim_suresi_sn": round(egitim_suresi, 1),
        "dev_metrikleri": en_iyi["dev_metrikleri"],
        "in_the_wild_gelistirme_metrikleri": en_iyi["gelistirme_metrikleri"],
        "katman_olasiliklari": en_iyi["katman_olasiliklari"],
        "katman_grubu_agirliklari": gruplar,
    })
    # Kısa denemeler asıl deney günlüğünü kirletmesin diye günlüğe yazılmaz.
    if not secenekler.sinir:
        gunluge_yaz(tarih, "xlsr_ince_ayar", "xlsr", en_iyi["dev_metrikleri"], egitim_suresi,
                    not_metni="In-the-Wild geliştirme EER %"
                              + str(round(100 * en_iyi["gelistirme_metrikleri"]["eer"], 2))
                              + ", en iyi epoch " + str(en_iyi["epoch"]))

    print("Toplam süre (dk):", round(egitim_suresi / 60, 1))
    print("En iyi epoch:", en_iyi["epoch"],
          "| In-the-Wild geliştirme EER:",
          str(round(100 * en_iyi["gelistirme_metrikleri"]["eer"], 2)) + "%",
          "| dev EER:", str(round(100 * en_iyi["dev_metrikleri"]["eer"], 2)) + "%")
    print("Katman ağırlıkları (gruplara göre toplam):", gruplar)
    print("Model:", MODEL_KLASORU / kayit_yolu.name)


if __name__ == "__main__":
    main()
