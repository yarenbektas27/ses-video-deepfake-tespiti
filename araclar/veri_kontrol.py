"""Ham veri setlerindeki dosya sayılarını beklenen değerlerle karşılaştırır.

Kullanım:
    python araclar/veri_kontrol.py
    python araclar/veri_kontrol.py --yalnizca-ses    (Colab'de; orada video verisi yok)
"""

import argparse

from deepfake_tespit.ayar import VERI_KOKU

# Zip'ten çıkarken araya fazladan klasör girebiliyor, o yüzden birkaç seviye aşağıya da bakıyoruz.
ARAMA_DERINLIGI = 4

# (veri seti, alt klasör, uzantı, beklenen sayı). Alt klasör None ise bütün veri setinde sayılır.
# ASVspoof'un dev ve eval klasörlerinde, CM protokolünde olmayan konuşmacı doğrulama (ASV) kayıt
# dosyaları da bulunuyor; bu yüzden klasördeki sayı protokoldeki satır sayısından fazla.
KLASOR_KONTROLLERI = [
    ("asvspoof2019", "ASVspoof2019_LA_train", ".flac", 25380),
    ("asvspoof2019", "ASVspoof2019_LA_dev", ".flac", 24986),
    ("asvspoof2019", "ASVspoof2019_LA_eval", ".flac", 71933),
    ("in_the_wild", None, ".wav", 31779),
    ("celebdf_v2", "Celeb-real", ".mp4", 590),
    ("celebdf_v2", "YouTube-real", ".mp4", 300),
    ("celebdf_v2", "Celeb-synthesis", ".mp4", 5639),
    # GenVideo-100K'dan çıkarılan alt küme (genvideo_ayikla.py; sayılar video_veri.yaml'da,
    # seçilen dosyalar veri/bolumler/genvideo_secim.csv'de). Okunamayan 137 video da diskte
    # duruyor; tablolara alınmıyorlar (KARARLAR.md 17).
    ("genvideo", "SVD", ".mp4", 2000),
    ("genvideo", "OpenSora", ".mp4", 2000),
    ("genvideo", "Latte", ".mp4", 2000),
    ("genvideo", "pika", ".mp4", 2000),
    ("genvideo", "SEINE", ".mp4", 2000),
    ("genvideo", "ZeroScope", ".mp4", 2000),
    ("genvideo", "gercek", ".mp4", 10000),
    # 5.8e'de eklenen eğitim üreticileri (PLAN.md 5.8)
    ("genvideo", "VideoCrafter", ".mp4", 2000),
    ("genvideo", "DynamiCrafter", ".mp4", 2000),
    ("genvideo", "SD", ".mp4", 2000),
    # Eğitimde kullanılmayan gerçek video kaynağı (PLAN.md 5.8g)
    ("msrvtt", None, ".mp4", 10000),
    # Eğitime eklenen gerçek video kaynağı: Kinetics-400 train arşivlerinden part_0–part_6
    # (PLAN.md 5.8g, adım 2)
    ("kinetics", None, ".mp4", 7000),
]

# (veri seti, dosya adı)
DOSYA_KONTROLLERI = [
    ("asvspoof2019", "ASVspoof2019.LA.cm.train.trn.txt"),
    ("asvspoof2019", "ASVspoof2019.LA.cm.dev.trl.txt"),
    ("asvspoof2019", "ASVspoof2019.LA.cm.eval.trl.txt"),
    ("in_the_wild", "meta.csv"),
    ("celebdf_v2", "List_of_testing_videos.txt"),
]

# --yalnizca-ses seçildiğinde kontrol edilen veri setleri.
SES_VERI_SETLERI = ("asvspoof2019", "in_the_wild")


# Komut satırından yalnızca ses verisinin mi kontrol edileceğini okur.
def argumanlari_oku():
    ayristirici = argparse.ArgumentParser(description="Ham veri setlerinin dosya sayılarını "
                                                      "kontrol eder.")
    ayristirici.add_argument("--yalnizca-ses", action="store_true",
                             help="Yalnızca ses veri setlerini (ASVspoof, In-the-Wild) kontrol et")
    return ayristirici.parse_args()


# Kontrol listesinden yalnızca istenen veri setlerine ait satırları döndürür.
# Her satırın ilk öğesi veri setinin adıdır.
def kontrolleri_sec(kontroller, veri_setleri):
    return [kontrol for kontrol in kontroller if kontrol[0] in veri_setleri]


# Kök klasörün altında adı verilen klasörü veya dosyayı arar.
# Kökten başlayıp seviye seviye aşağı iner; bulamazsa None döndürür.
def yol_bul(kok, ad, klasor_mu):
    for derinlik in range(ARAMA_DERINLIGI):
        desen = "/".join(["*"] * derinlik + [ad])
        for yol in kok.glob(desen):
            if klasor_mu and yol.is_dir():
                return yol
            if not klasor_mu and yol.is_file():
                return yol
    return None


# Bir veri setindeki klasörde verilen uzantıya sahip dosyaları sayar.
# Klasör hiç yoksa 0 değil None döndürür; böylece "yok" ile "boş" ayırt edilir.
def dosya_say(veri_koku, veri_seti, alt_klasor, uzanti):
    kok = veri_koku / veri_seti
    if not kok.exists():
        return None

    if alt_klasor is None:
        klasor = kok
    else:
        klasor = yol_bul(kok, alt_klasor, klasor_mu=True)
        if klasor is None:
            return None

    return sum(1 for _ in klasor.rglob("*" + uzanti))


# Bulunan ve beklenen sayıyı karşılaştırıp OK, UYUMSUZ veya KLASÖR YOK döndürür.
def durum_belirle(bulunan, beklenen):
    if bulunan is None:
        return "KLASÖR YOK"
    if bulunan == beklenen:
        return "OK"
    return "UYUMSUZ"


# Bütün klasör ve dosya kontrollerini çalıştırıp sonuçları yazdırır.
# Başarısız bir kontrol varsa programı 1 çıkış koduyla bitirir.
def main():
    argumanlar = argumanlari_oku()
    klasor_kontrolleri = KLASOR_KONTROLLERI
    dosya_kontrolleri = DOSYA_KONTROLLERI
    if argumanlar.yalnizca_ses:
        klasor_kontrolleri = kontrolleri_sec(KLASOR_KONTROLLERI, SES_VERI_SETLERI)
        dosya_kontrolleri = kontrolleri_sec(DOSYA_KONTROLLERI, SES_VERI_SETLERI)

    basarisiz_sayisi = 0

    print("=" * 50)
    print("Klasör kontrolleri")
    print("=" * 50)
    for veri_seti, alt_klasor, uzanti, beklenen in klasor_kontrolleri:
        bulunan = dosya_say(VERI_KOKU, veri_seti, alt_klasor, uzanti)
        durum = durum_belirle(bulunan, beklenen)
        if durum != "OK":
            basarisiz_sayisi += 1

        if alt_klasor is None:
            kontrol_adi = veri_seti + " (*" + uzanti + ")"
        else:
            kontrol_adi = veri_seti + "/" + alt_klasor

        gosterilen = bulunan if bulunan is not None else "-"
        print(" ", kontrol_adi, "->", gosterilen, "/", beklenen, "[" + durum + "]")

    print()
    print("=" * 50)
    print("Dosya kontrolleri")
    print("=" * 50)
    for veri_seti, dosya_adi in dosya_kontrolleri:
        kok = VERI_KOKU / veri_seti
        dosya_yolu = yol_bul(kok, dosya_adi, klasor_mu=False) if kok.exists() else None
        if dosya_yolu is None:
            basarisiz_sayisi += 1
            print(" ", veri_seti + "/" + dosya_adi, "-> [BULUNAMADI]")
        else:
            print(" ", veri_seti + "/" + dosya_adi, "-> [OK]", dosya_yolu)

    print()
    if basarisiz_sayisi == 0:
        print("Bütün kontroller başarılı.")
    else:
        print("Başarısız kontrol sayısı:", basarisiz_sayisi)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
