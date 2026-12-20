"""Gerçek dünya test kümesinin tablosunu ve videolarını denetler, dengesini özetler.

Toplama sırasında her oturumun sonunda çalıştırılır (belgeler/GERCEK_DUNYA_KUMESI.md):
1. Tablo: sütunlar, etiketler, içerik türleri, adresler, tarihler
   (veri_isleme/video/gercek_dunya.py).
2. Dosyalar: her satırın tek bir dosyası var mı, dosya gerçekten video mu (sayfa kaydedilmemiş mi),
   uzantı biçimine uyuyor mu, video açılabiliyor mu (PyAV).
3. Denge: gerçek ve sahte sayıları; içerik, platform, kodek ve filigranın sınıflara göre dağılımı.
   Bir özellik yalnızca bir sınıfta varsa model sahteliği değil o özelliği ölçebilir (GenVideo'daki
   biçim tuzağı, KARARLAR.md 17); bu yüzden dağılımlar baştan izleniyor.
4. Kapatma listesi: yönergenin 6. bölümündeki koşullar.

Videoların biçim bilgileri veri/ara/video/gercek_dunya_bilgileri.csv'ye yazılır (Faz 6'da
kullanılacak). Bu script modeli çalıştırmaz; küme kapatılana kadar model bu videolara bakmaz.

Kullanım (proje kökünden):
    python araclar/gercek_dunya_kontrol.py
"""

import pandas as pd

from deepfake_tespit.ayar import (
    ARA_VERI_KLASORU,
    BOLUM_KLASORU,
    ETIKET_GERCEK,
    ETIKET_SAHTE,
    VERI_KOKU,
)
from deepfake_tespit.veri_isleme.video.gercek_dunya import (
    SAHTE_TURLERI,
    dosyalari_denetle,
    tablo_oku,
    tabloyu_denetle,
)
from deepfake_tespit.veri_isleme.video.video_bilgisi import video_bilgisi_oku

TABLO_YOLU = BOLUM_KLASORU / "gercek_dunya.csv"
VIDEO_KLASORU = VERI_KOKU / "gercek_dunya"
BILGI_YOLU = ARA_VERI_KLASORU / "video" / "gercek_dunya_bilgileri.csv"
# Kapatma koşulları (yönerge, 6. bölüm)
EN_AZ_VIDEO = 40
# Gerçek ve sahte sayıları arasındaki fark toplamın bu payını geçmemeli.
EN_COK_SINIF_FARKI = 0.2
ETIKET_ADLARI = {str(ETIKET_GERCEK): "gercek", str(ETIKET_SAHTE): "sahte"}


# (kimlik, mesaj) listesini başlığıyla yazdırır; liste boşsa "yok" yazar.
def listeyi_yazdir(baslik, ogeler):
    print(baslik + ":", "yok" if not ogeler else len(ogeler))
    for kimlik, mesaj in ogeler:
        print("   ", kimlik, "|", mesaj)


# Eşleşen videoların biçim bilgilerini okur; okunamayan videoları hata olarak döndürür.
def video_bilgilerini_oku(eslesenler):
    satirlar = []
    hatalar = []
    for dosya_id, yol in eslesenler.items():
        bilgi = video_bilgisi_oku(yol)
        if bilgi is None:
            hatalar.append((dosya_id, "video açılamadı ya da ilk karesi çözülemedi"))
            continue
        satirlar.append({"dosya_id": dosya_id, "dosya_adi": yol.name, **bilgi})
    return pd.DataFrame(satirlar), hatalar


# Bir sütunun etiketlere göre dağılımını (satırlar değerler, sütunlar gerçek ve sahte) yazdırır.
def dagilimi_yazdir(tablo, sutun, baslik):
    print()
    print(baslik + ":")
    dagilim = pd.crosstab(tablo[sutun], tablo["etiket"].map(ETIKET_ADLARI))
    print(dagilim.to_string())


# Yönergenin kapatma koşullarını sırayla değerlendirip yazdırır.
def kapatma_listesi(tablo, hata_sayisi):
    gercek = int((tablo["etiket"] == str(ETIKET_GERCEK)).sum())
    sahte = int((tablo["etiket"] == str(ETIKET_SAHTE)).sum())
    toplam = len(tablo)
    sahte_turleri = set(tablo.loc[tablo["etiket"] == str(ETIKET_SAHTE), "sahte_turu"])
    icerik = pd.crosstab(tablo["icerik"], tablo["etiket"])
    tek_sinifli = [tur for tur in icerik.index
                   if (icerik.loc[tur] > 0).sum() < 2] if icerik.shape[1] == 2 else []
    kosullar = [
        ("En az " + str(EN_AZ_VIDEO) + " video (" + str(toplam) + ")", toplam >= EN_AZ_VIDEO),
        ("Gerçek ve sahte sayıları yakın (" + str(gercek) + " / " + str(sahte) + ")",
         toplam > 0 and abs(gercek - sahte) <= EN_COK_SINIF_FARKI * toplam),
        ("Sahtelerde iki tür de var (" + ", ".join(sorted(sahte_turleri)) + ")",
         set(SAHTE_TURLERI) <= sahte_turleri),
        ("Her içerik türü iki sınıfta da var"
         + (" (yalnızca bir sınıfta: " + ", ".join(tek_sinifli) + ")" if tek_sinifli else ""),
         icerik.shape[1] == 2 and not tek_sinifli),
        ("Tablo ve dosyalarda hata yok", hata_sayisi == 0),
    ]
    print()
    print("Kapatma listesi:")
    for aciklama, saglandi in kosullar:
        print("   ", "[x]" if saglandi else "[ ]", aciklama)


# Tabloyu ve videoları denetler, özetleri yazdırır, biçim bilgilerini kaydeder.
def main():
    if not TABLO_YOLU.exists():
        raise FileNotFoundError(str(TABLO_YOLU) + " yok.")
    tablo = tablo_oku(TABLO_YOLU)
    print("Tablo:", TABLO_YOLU, "|", len(tablo), "satır")
    print("Video klasörü:", VIDEO_KLASORU)
    tablo_hatalari, uyarilar = tabloyu_denetle(tablo)
    if tablo_hatalari and tablo_hatalari[0][0] == "tablo":
        listeyi_yazdir("Hatalar", tablo_hatalari)
        return
    dosya_hatalari, eslesenler = dosyalari_denetle(tablo, VIDEO_KLASORU)
    bilgiler, video_hatalari = video_bilgilerini_oku(eslesenler)
    hatalar = tablo_hatalari + dosya_hatalari + video_hatalari
    print()
    listeyi_yazdir("Hatalar", hatalar)
    listeyi_yazdir("Uyarılar", uyarilar)
    if tablo.empty:
        return

    print()
    print("Sınıflar:", tablo["etiket"].map(ETIKET_ADLARI).value_counts().to_dict(),
          "| sahte türleri:",
          tablo.loc[tablo["etiket"] == str(ETIKET_SAHTE), "sahte_turu"].value_counts().to_dict(),
          "| üreticiler:",
          tablo.loc[tablo["etiket"] == str(ETIKET_SAHTE), "uretici"].value_counts().to_dict())
    tablo = tablo.assign(filigran_var=(tablo["filigran"] != "yok").map({True: "var",
                                                                       False: "yok"}))
    dagilimi_yazdir(tablo, "icerik", "İçerik")
    dagilimi_yazdir(tablo, "platform", "Platform")
    dagilimi_yazdir(tablo, "filigran_var", "Filigran")
    if not bilgiler.empty:
        birlesik = tablo.merge(bilgiler, on="dosya_id")
        birlesik["cozunurluk"] = (birlesik["genislik"].astype(str) + "x"
                                  + birlesik["yukseklik"].astype(str))
        dagilimi_yazdir(birlesik, "kodek", "Kodek")
        print()
        print("Süre (sn) ve kare hızı, ortanca:")
        print(birlesik.groupby(birlesik["etiket"].map(ETIKET_ADLARI))[["sure_sn", "kare_hizi"]]
              .median().round(2).to_string())
        BILGI_YOLU.parent.mkdir(parents=True, exist_ok=True)
        bilgiler.to_csv(BILGI_YOLU, index=False)
        print()
        print("Biçim bilgileri:", BILGI_YOLU)
    kapatma_listesi(tablo, len(hatalar))


if __name__ == "__main__":
    main()
