"""ASVspoof 2019 LA ve In-the-Wild etiket dosyalarını aynı yapıda tablolara dönüştürür."""

import pandas as pd

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE, VERI_KOKU

# Her bölüm için protokol dosyasının adı ve ses dosyalarının bulunduğu klasör.
ASVSPOOF_BOLUMLER = {
    "train": ("ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
    "dev": ("ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev"),
    "eval": ("ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval"),
}

# Protokol dosyalarında başlık satırı yok; sütun adlarını biz veriyoruz.
PROTOKOL_SUTUNLARI = ["konusmaci", "dosya_id", "kullanilmayan", "saldiri", "anahtar"]

# İki veri seti etiketleri farklı yazıyor: ASVspoof "bonafide", In-the-Wild "bona-fide".
ASVSPOOF_ETIKETLERI = {"bonafide": ETIKET_GERCEK, "spoof": ETIKET_SAHTE}
ITW_ETIKETLERI = {"bona-fide": ETIKET_GERCEK, "spoof": ETIKET_SAHTE}

# İki veri setinin tablosu da bu sütunlardan ve bu sırayla oluşur.
TABLO_SUTUNLARI = ["dosya_id", "yol", "konusmaci", "saldiri", "etiket", "bolum", "veri_seti"]


# ASVspoof verisinin kök klasörünü döndürür.
# LA.zip içindeki LA klasörü korunarak açıldıysa asvspoof2019/LA, açılmadıysa asvspoof2019 olur.
def asvspoof_koku_bul(veri_koku=VERI_KOKU):
    la_koku = veri_koku / "asvspoof2019" / "LA"
    if la_koku.exists():
        return la_koku
    return veri_koku / "asvspoof2019"


# Tek bir bölümün (train, dev veya eval) protokol dosyasını okuyup ortak yapıdaki tabloya çevirir.
# Yolları veri köküne göre göreli tutar; veri başka bir yere taşındığında tablo bozulmaz.
def asvspoof_bolum_oku(bolum, veri_koku=VERI_KOKU):
    la_koku = asvspoof_koku_bul(veri_koku)
    protokol_adi, ses_klasoru_adi = ASVSPOOF_BOLUMLER[bolum]
    protokol_yolu = la_koku / "ASVspoof2019_LA_cm_protocols" / protokol_adi
    ses_klasoru = la_koku / ses_klasoru_adi / "flac"

    tablo = pd.read_csv(protokol_yolu, sep=r"\s+", header=None, names=PROTOKOL_SUTUNLARI)

    tablo["etiket"] = tablo["anahtar"].map(ASVSPOOF_ETIKETLERI)
    if tablo["etiket"].isna().any():
        raise ValueError(bolum + " protokolünde bilinmeyen bir etiket var.")

    # Gerçek kayıtlarda saldırı sütunu "-" içeriyor.
    tablo["saldiri"] = tablo["saldiri"].replace("-", "gercek")

    tablo["yol"] = [
        (ses_klasoru / (dosya_id + ".flac")).relative_to(veri_koku).as_posix()
        for dosya_id in tablo["dosya_id"]
    ]
    tablo["bolum"] = bolum
    tablo["veri_seti"] = "asvspoof2019_la"

    return tablo[TABLO_SUTUNLARI]


# Train, dev ve eval bölümlerini tek bir tabloda birleştirir.
def asvspoof_tablosu(veri_koku=VERI_KOKU):
    parcalar = [asvspoof_bolum_oku(bolum, veri_koku) for bolum in ASVSPOOF_BOLUMLER]
    return pd.concat(parcalar, ignore_index=True)


# In-the-Wild'ın meta.csv dosyasını önce kök klasörde, sonra bir alt klasörde arar.
# Zip açılırken araya bir klasör girmiş olabilir; bulamazsa hata verir.
def itw_meta_bul(itw_koku):
    adaylar = [itw_koku / "meta.csv"] + list(itw_koku.glob("*/meta.csv"))
    for aday in adaylar:
        if aday.exists():
            return aday
    raise FileNotFoundError("In-the-Wild meta.csv dosyası bulunamadı: " + str(itw_koku))


# In-the-Wild'ın meta.csv dosyasını ASVspoof tablosuyla aynı yapıya çevirir.
# Bu veri seti yalnızca test için kullanılacağından bütün kayıtların bölümü "test" olur.
def in_the_wild_tablosu(veri_koku=VERI_KOKU):
    meta_yolu = itw_meta_bul(veri_koku / "in_the_wild")
    ses_klasoru = meta_yolu.parent
    meta = pd.read_csv(meta_yolu)

    eksik_sutunlar = [sutun for sutun in ["file", "speaker", "label"] if sutun not in meta.columns]
    if eksik_sutunlar:
        raise KeyError("meta.csv'de beklenen sütunlar yok: " + str(eksik_sutunlar)
                       + ". Mevcut sütunlar: " + str(list(meta.columns)))

    tablo = pd.DataFrame()
    tablo["dosya_id"] = [dosya.rsplit(".", 1)[0] for dosya in meta["file"]]
    tablo["yol"] = [
        (ses_klasoru / dosya).relative_to(veri_koku).as_posix() for dosya in meta["file"]
    ]
    tablo["konusmaci"] = meta["speaker"]

    tablo["etiket"] = meta["label"].map(ITW_ETIKETLERI)
    if tablo["etiket"].isna().any():
        raise ValueError("In-the-Wild meta.csv dosyasında bilinmeyen bir etiket var.")

    # Sahte seslerin hangi yöntemle üretildiği bilinmiyor.
    tablo["saldiri"] = tablo["etiket"].map({ETIKET_GERCEK: "gercek", ETIKET_SAHTE: "bilinmiyor"})
    tablo["bolum"] = "test"
    tablo["veri_seti"] = "in_the_wild"

    return tablo[TABLO_SUTUNLARI]
