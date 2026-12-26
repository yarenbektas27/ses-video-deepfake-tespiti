"""Celeb-DF v2, GenVideo, MSR-VTT ve Kinetics-400 videolarını aynı sütunlardan oluşan tablolara
dönüştürür."""

from pathlib import Path

import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE, VERI_KOKU

VIDEO_UZANTISI = ".mp4"

# Celeb-DF'nin klasörleri ve içlerindeki videoların etiketi.
CELEBDF_KLASORLERI = {
    "Celeb-real": ETIKET_GERCEK,
    "YouTube-real": ETIKET_GERCEK,
    "Celeb-synthesis": ETIKET_SAHTE,
}
CELEBDF_TEST_LISTESI = "List_of_testing_videos.txt"
# Celeb-DF'nin test listesinde etiketler bizim sözleşmemizin tersi: 1 gerçek, 0 sahte.
CELEBDF_LISTE_ETIKETLERI = {1: ETIKET_GERCEK, 0: ETIKET_SAHTE}
GERCEK_KLASORU = "gercek"
# MSR-VTT: YouTube'dan 10.000 gerçek klip. Eğitimde hiç kullanılmaz; modelin hiç görmediği bir
# kaynaktan gelen gerçek videolarda nasıl davrandığını ölçmek için (PLAN.md 5.8g). Bütün videoları
# "val" bölümünde (seçimde kullanılıyor, test kümesi değil).
MSRVTT = "msrvtt"
MSRVTT_BOLUMU = "val"
# Kinetics-400: YouTube'dan insan hareketi klipleri. Eğitime eklenebilecek ikinci bir gerçek video
# kaynağı (PLAN.md 5.8g, adım 2); tablo train havuzu olarak kurulur, val'i bolme.kinetics_bol
# ayırır. Dosya adları <YouTube kimliği>_<başlangıç>_<bitiş> biçiminde (ör.
# "-3B32lodo2M_000059_000069").
KINETICS = "kinetics"

# Bütün video tabloları bu sütunlardan ve bu sırayla oluşur.
# kimlik: aynı kişiye ya da kaynağa ait videoların ortak adı (bölmede sızıntıyı önlemek için).
# kaynak_kimlik: yüz değiştirmede yüzü kullanılan ikinci kişi; öteki videolarda boş.
# bolum: "test" resmi test kümesi; "train" eğitim havuzu, 4.5'te train/val/test'e bölünür.
TABLO_SUTUNLARI = ["dosya_id", "yol", "kimlik", "kaynak_kimlik", "alt_kume", "uretici",
                   "sahte_turu", "etiket", "bolum", "veri_seti"]


# Celeb-DF dosya adından (uzantısız) kimliği ve yüz değiştirmede yüzü kullanılan kişiyi döndürür.
# Celeb-real: "id0_0000" → ("id0", ""); Celeb-synthesis: "id0_id16_0000" → ("id0", "id16");
# YouTube-real'da kişi bilinmediği için her video kendi kimliği: "00000" → ("yt00000", "").
def celebdf_kimlikleri(alt_kume, ad):
    parcalar = ad.split("_")
    if alt_kume == "YouTube-real":
        return "yt" + ad, ""
    if alt_kume == "Celeb-synthesis":
        return parcalar[0], parcalar[1]
    return parcalar[0], ""


# Celeb-DF test listesini okuyup {göreli yol: etiket} sözlüğü döndürür (etiketler bizim
# sözleşmemize çevrilmiş olarak).
def celebdf_test_listesi_oku(celebdf_koku):
    liste = pd.read_csv(celebdf_koku / CELEBDF_TEST_LISTESI, sep=" ", header=None,
                        names=["liste_etiketi", "goreli_yol"])
    etiketler = liste["liste_etiketi"].map(CELEBDF_LISTE_ETIKETLERI)
    if etiketler.isna().any():
        raise ValueError("Celeb-DF test listesinde bilinmeyen bir etiket var.")
    return dict(zip(liste["goreli_yol"], etiketler.astype(int)))


# Celeb-DF'nin üç klasöründeki videoları tabloya çevirir. Test listesindekilerin bölümü "test",
# ötekilerin "train". Listede olup diskte bulunmayan ya da etiketi klasörüyle çelişen video varsa
# hata verir.
def celebdf_tablosu(veri_koku=VERI_KOKU):
    celebdf_koku = veri_koku / "celebdf_v2"
    test_listesi = celebdf_test_listesi_oku(celebdf_koku)
    satirlar = []
    for alt_kume, etiket in CELEBDF_KLASORLERI.items():
        for yol in sorted((celebdf_koku / alt_kume).glob("*" + VIDEO_UZANTISI)):
            kimlik, kaynak_kimlik = celebdf_kimlikleri(alt_kume, yol.stem)
            goreli = alt_kume + "/" + yol.name
            if goreli in test_listesi and test_listesi[goreli] != etiket:
                raise ValueError("Test listesindeki etiket klasörle çelişiyor: " + goreli)
            satirlar.append({
                "dosya_id": yol.stem, "yol": yol.relative_to(veri_koku).as_posix(),
                "kimlik": kimlik, "kaynak_kimlik": kaynak_kimlik, "alt_kume": alt_kume,
                "uretici": "celebdf" if etiket == ETIKET_SAHTE else GERCEK_KLASORU,
                "sahte_turu": "yuz" if etiket == ETIKET_SAHTE else "gercek",
                "etiket": etiket, "bolum": "test" if goreli in test_listesi else "train",
                "veri_seti": "celebdf_v2",
            })
    tablo = pd.DataFrame(satirlar, columns=TABLO_SUTUNLARI)

    eksikler = set(test_listesi) - {Path(yol).relative_to("celebdf_v2").as_posix()
                                    for yol in tablo["yol"]}
    if eksikler:
        raise FileNotFoundError("Test listesindeki videolar diskte yok: "
                                + str(sorted(eksikler)[:5]))
    tekrarlari_denetle(tablo)
    return tablo


# GenVideo seçim listesini (klasör, dosya adı) tabloya çevirir. Gerçek videoların klasörü
# "gercek"; test üreticilerinin videolarının bölümü "test", ötekilerin "train". Kişi bilgisi
# olmadığı için her video kendi kimliği.
def genvideo_tablosu(secim, test_ureticileri):
    gercek_mi = secim["klasor"] == GERCEK_KLASORU
    tablo = pd.DataFrame({
        "dosya_id": [Path(ad).stem for ad in secim["dosya_adi"]],
        "yol": ["genvideo/" + klasor + "/" + ad
                for klasor, ad in zip(secim["klasor"], secim["dosya_adi"])],
        "alt_kume": secim["klasor"].to_numpy(),
        "uretici": secim["klasor"].to_numpy(),
        "sahte_turu": gercek_mi.map({True: "gercek", False: "uretilmis"}).to_numpy(),
        "etiket": gercek_mi.map({True: ETIKET_GERCEK, False: ETIKET_SAHTE}).to_numpy(),
        "bolum": secim["klasor"].isin(test_ureticileri).map({True: "test", False: "train"})
        .to_numpy(),
        "veri_seti": "genvideo",
    })
    tablo["kimlik"] = tablo["dosya_id"]
    tablo["kaynak_kimlik"] = ""
    tablo = tablo[TABLO_SUTUNLARI]
    tekrarlari_denetle(tablo)
    return tablo


# veri/ham/msrvtt/ altındaki bütün mp4 videolarını (arşivden çıkarken araya giren klasörler de
# taranır) tabloya çevirir. Adı nokta ile başlayan dosyalar (macOS'un arşive eklediği "._"
# dosyaları) alınmaz. Hepsi gerçek; kişi bilgisi olmadığı için her video kendi kimliği. Klasörde
# video yoksa hata verir.
def msrvtt_tablosu(veri_koku=VERI_KOKU):
    yollar = sorted(yol for yol in (veri_koku / MSRVTT).rglob("*" + VIDEO_UZANTISI)
                    if not yol.name.startswith("."))
    if not yollar:
        raise FileNotFoundError("MSR-VTT videoları bulunamadı: " + str(veri_koku / MSRVTT))
    tablo = pd.DataFrame({
        "dosya_id": [yol.stem for yol in yollar],
        "yol": [yol.relative_to(veri_koku).as_posix() for yol in yollar],
        "alt_kume": MSRVTT,
        "uretici": GERCEK_KLASORU,
        "sahte_turu": "gercek",
        "etiket": ETIKET_GERCEK,
        "bolum": MSRVTT_BOLUMU,
        "veri_seti": MSRVTT,
    })
    tablo["kimlik"] = tablo["dosya_id"]
    tablo["kaynak_kimlik"] = ""
    tablo = tablo[TABLO_SUTUNLARI]
    tekrarlari_denetle(tablo)
    return tablo


# Kinetics dosya adından (uzantısız) YouTube kimliğini döndürür: sondaki iki sayısal parça
# (başlangıç ve bitiş saniyesi) atılır. Ad bu biçimde değilse adın kendisi kimliktir.
def kinetics_kimligi(ad):
    parcalar = ad.rsplit("_", 2)
    if len(parcalar) == 3 and parcalar[0] and parcalar[1].isdigit() and parcalar[2].isdigit():
        return parcalar[0]
    return ad


# veri/ham/kinetics/ altındaki bütün mp4 videolarını (alt klasörler de taranır, adı nokta ile
# başlayan dosyalar alınmaz) tabloya çevirir. Hepsi gerçek ve train havuzunda; kimlik YouTube
# kimliği, aynı YouTube videosundan iki klip bölmede aynı tarafa düşsün diye. Klasörde video
# yoksa hata verir.
def kinetics_tablosu(veri_koku=VERI_KOKU):
    yollar = sorted(yol for yol in (veri_koku / KINETICS).rglob("*" + VIDEO_UZANTISI)
                    if not yol.name.startswith("."))
    if not yollar:
        raise FileNotFoundError("Kinetics videoları bulunamadı: " + str(veri_koku / KINETICS))
    tablo = pd.DataFrame({
        "dosya_id": [yol.stem for yol in yollar],
        "yol": [yol.relative_to(veri_koku).as_posix() for yol in yollar],
        "kimlik": [kinetics_kimligi(yol.stem) for yol in yollar],
        "kaynak_kimlik": "",
        "alt_kume": KINETICS,
        "uretici": GERCEK_KLASORU,
        "sahte_turu": "gercek",
        "etiket": ETIKET_GERCEK,
        "bolum": "train",
        "veri_seti": KINETICS,
    })[TABLO_SUTUNLARI]
    tekrarlari_denetle(tablo)
    return tablo


# Aynı dosya kimliği iki kez geçiyorsa hata verir; dosya_id tablolar arasında anahtar olarak
# kullanılıyor.
def tekrarlari_denetle(tablo):
    tekrarlar = tablo.loc[tablo["dosya_id"].duplicated(), "dosya_id"]
    if len(tekrarlar):
        raise ValueError("Tabloda tekrar eden dosya kimliği var: " + str(list(tekrarlar[:5])))
