"""GenVideo-100K arşivlerinden üretici başına seçilen videoları veri/ham/genvideo/ altına çıkarır.

Her arşivde videolar listelenir, tohuma bağlı bir alt küme seçilir (sayılar
ayarlar/video_veri.yaml'da) ve yalnızca seçilenler çıkarılır; arşivlerin tamamını açmak için gereken
geçici yer gerekmez. Seçilen dosyaların listesi veri/bolumler/genvideo_secim.csv'ye yazılır. Hedefte
aynı boyutta dosyası olan video atlanır; yarıda kesilen çalıştırma tekrar başlatıldığında kaldığı
yerden sürer.

Kullanım (proje kökünden; arşivlerin bulunduğu klasör verilir):
    python araclar/genvideo_ayikla.py --arsiv-klasoru "C:/Users/.../GEN100K" --arsivler OpenSora
    python araclar/genvideo_ayikla.py --arsiv-klasoru "C:/Users/.../GEN100K"
"""

import argparse
import shutil
import tarfile
import time
from pathlib import Path

import pandas as pd

from deepfake_tespit.ayar import BOLUM_KLASORU, TOHUM, VERI_KOKU, ayar_yukle
from deepfake_tespit.veri_isleme.video.arsiv import ornek_sec, uyeleri_cikar, video_uyelerini_oku

GENVIDEO_KLASORU = VERI_KOKU / "genvideo"
SECIM_YOLU = BOLUM_KLASORU / "genvideo_secim.csv"
# Diskte çıkarılacak videolardan sonra en az bu kadar yer kalmalı (GB).
BOS_YER_PAYI_GB = 20
# Kaç videoda bir ilerleme satırı yazılacağı.
ILERLEME_ARALIGI = 1000


# Komut satırı seçeneklerini okur.
def secenekleri_oku(klasor_adlari):
    ayristirici = argparse.ArgumentParser(description="GenVideo alt kümesini çıkarır.")
    ayristirici.add_argument("--arsiv-klasoru", required=True,
                             help="GenVideo arşivlerinin bulunduğu klasör.")
    ayristirici.add_argument("--arsivler", nargs="+", choices=klasor_adlari,
                             help="Yalnızca bu arşivler işlenir; verilmezse hepsi.")
    return ayristirici.parse_args()


# Seçilen videolardan diskte henüz olmayanların toplam boyutunu (bayt) döndürür.
def eksik_boyut(secilenler, hedef_klasor):
    toplam = 0
    for uye in secilenler:
        hedef = hedef_klasor / Path(uye.name).name
        if not (hedef.exists() and hedef.stat().st_size == uye.size):
            toplam += uye.size
    return toplam


# Bir arşivi listeler, alt kümeyi seçer ve çıkarır; seçilen dosya adlarını döndürür.
def arsivi_isle(arsiv_yolu, hedef_klasor, sayi):
    baslangic = time.time()
    with tarfile.open(arsiv_yolu, "r:*") as arsiv:
        uyeler, atlanan = video_uyelerini_oku(arsiv)
        if atlanan:
            print("Arşivin sonu kesik; verisi eksik olabilecek son video atlandı:", atlanan)
        adlara_gore = {Path(uye.name).name: uye for uye in uyeler}
        secilen_adlar = ornek_sec(list(adlara_gore), sayi, TOHUM)
        secilenler = [adlara_gore[ad] for ad in secilen_adlar]
        if len(secilenler) < sayi:
            print("Uyarı: arşivde", len(uyeler), "video var,", sayi, "istenmişti; hepsi alınıyor.")

        gereken = eksik_boyut(secilenler, hedef_klasor)
        GENVIDEO_KLASORU.mkdir(parents=True, exist_ok=True)
        bos = shutil.disk_usage(GENVIDEO_KLASORU).free
        print("Arşivdeki video:", len(uyeler), "| seçilen:",
              len(secilenler), "| çıkarılacak (GB):", round(gereken / 1e9, 2),
              "| diskteki boş yer (GB):", round(bos / 1e9, 1))
        if bos - gereken < BOS_YER_PAYI_GB * 1e9:
            raise RuntimeError("Diskte yeterli yer yok; çıkarmadan sonra en az "
                               + str(BOS_YER_PAYI_GB) + " GB boş kalmalı.")

        # Arşivdeki sırayla parça parça çıkarılır; her parçadan sonra ilerleme yazılır.
        secilenler.sort(key=lambda uye: uye.offset_data)
        cikarilan = 0
        atlanan = 0
        for bas in range(0, len(secilenler), ILERLEME_ARALIGI):
            parca = secilenler[bas:bas + ILERLEME_ARALIGI]
            parca_cikarilan, parca_atlanan = uyeleri_cikar(arsiv, parca, hedef_klasor)
            cikarilan += parca_cikarilan
            atlanan += parca_atlanan
            print("  ", bas + len(parca), "/", len(secilenler), "| süre (dk):",
                  round((time.time() - baslangic) / 60, 1))
    print("Çıkarılan:", cikarilan, "| zaten vardı:", atlanan,
          "| süre (dk):", round((time.time() - baslangic) / 60, 1))
    return secilen_adlar


# Önceki seçim listesindeki öteki arşivlerin satırlarını korur, yeni satırları olan arşivlerinkini
# yenileriyle değiştirip kaydeder.
def secimi_kaydet(yeni_satirlar):
    tablo = pd.DataFrame(yeni_satirlar, columns=["klasor", "dosya_adi"])
    if SECIM_YOLU.exists():
        onceki = pd.read_csv(SECIM_YOLU)
        onceki = onceki[~onceki["klasor"].isin(tablo["klasor"].unique())]
        tablo = pd.concat([onceki, tablo])
    BOLUM_KLASORU.mkdir(parents=True, exist_ok=True)
    tablo.sort_values(["klasor", "dosya_adi"]).to_csv(SECIM_YOLU, index=False)


# Ayarları okur, istenen arşivleri sırayla işler ve seçim listesini kaydeder.
def main():
    ayarlar = ayar_yukle("video_veri.yaml")["genvideo"]
    secenekler = secenekleri_oku(list(ayarlar["arsivler"]))
    arsiv_klasoru = Path(secenekler.arsiv_klasoru)
    klasorler = secenekler.arsivler or list(ayarlar["arsivler"])

    # Eksik arşiv varsa saatler sonra değil, başta haber verilir.
    eksikler = [ayarlar["arsivler"][klasor] for klasor in klasorler
                if not (arsiv_klasoru / ayarlar["arsivler"][klasor]).exists()]
    if eksikler:
        raise FileNotFoundError("Arşiv bulunamadı: " + ", ".join(eksikler) + " ("
                                + str(arsiv_klasoru) + ")")

    satirlar = []
    for klasor in klasorler:
        print("\n===", klasor, "===")
        sayi = (ayarlar["gercek_sayisi"] if klasor == ayarlar["gercek_klasoru"]
                else ayarlar["sahte_sayisi"])
        secilen_adlar = arsivi_isle(arsiv_klasoru / ayarlar["arsivler"][klasor],
                                    GENVIDEO_KLASORU / klasor, sayi)
        satirlar += [(klasor, ad) for ad in secilen_adlar]
        # Her arşivden sonra kaydedilir; sonraki bir arşivde hata çıkarsa yapılan iş kaybolmaz.
        secimi_kaydet(satirlar)

    print("\nSeçim listesi:", SECIM_YOLU)
    print("Videolar:", GENVIDEO_KLASORU)


if __name__ == "__main__":
    main()
