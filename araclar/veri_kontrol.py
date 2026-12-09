"""Ham veri setlerindeki dosya sayılarını beklenen değerlerle karşılaştırır.

Kullanım:
    python araclar/veri_kontrol.py
"""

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
]

# (veri seti, dosya adı)
DOSYA_KONTROLLERI = [
    ("asvspoof2019", "ASVspoof2019.LA.cm.train.trn.txt"),
    ("asvspoof2019", "ASVspoof2019.LA.cm.dev.trl.txt"),
    ("asvspoof2019", "ASVspoof2019.LA.cm.eval.trl.txt"),
    ("in_the_wild", "meta.csv"),
    ("celebdf_v2", "List_of_testing_videos.txt"),
]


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
    basarisiz_sayisi = 0

    print("=" * 50)
    print("Klasör kontrolleri")
    print("=" * 50)
    for veri_seti, alt_klasor, uzanti, beklenen in KLASOR_KONTROLLERI:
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
    for veri_seti, dosya_adi in DOSYA_KONTROLLERI:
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
