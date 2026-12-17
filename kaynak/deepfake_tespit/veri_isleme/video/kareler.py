"""Videolardan eşit aralıklı kareler alır, aynı boyuta ve aynı JPEG kalitesine getirir.

Bir videonun kareleri yan yana tek bir JPEG şeridine yazılır (boyut x kare sayısı * boyut); yüz
binlerce küçük dosya yerine video başına bir dosya olur. Boyut 16'nın katı olduğu için JPEG her
kareyi ayrı kaydedilmiş gibi sıkıştırır. OpenCV kareleri BGR sırasıyla tutar; şerit okunurken RGB'ye
çevrilir.
"""

import zlib

import cv2
import numpy as np

from deepfake_tespit.ayar import TOHUM


# Videoya özgü, her çalıştırmada aynı rastgele sayı üretecini döndürür; işlem sırasından ve paralel
# işlem sayısından bağımsızdır.
def video_ureteci(dosya_id):
    return np.random.default_rng([TOHUM, zlib.crc32(dosya_id.encode("utf-8"))])


# Karelerin alınacağı zaman penceresini [başlangıç, bitiş) kare numarası olarak döndürür. Pencerenin
# süresi pencere_araligi'ndan (saniye) rastgele seçilir; video daha kısaysa pencere videonun tamamı.
def pencere_sec(kare_hizi, kare_sayisi, uretec, pencere_araligi):
    pencere = int(round(uretec.uniform(*pencere_araligi) * kare_hizi))
    if pencere >= kare_sayisi:
        return 0, kare_sayisi
    baslangic = int(uretec.integers(0, kare_sayisi - pencere + 1))
    return baslangic, baslangic + pencere


# Penceredeki sayi tane eşit aralıklı kare numarasını döndürür. Pencerede yeterli kare yoksa bazı
# numaralar tekrar eder.
def kare_numaralari(baslangic, bitis, sayi):
    return np.linspace(baslangic, bitis - 1, sayi).round().astype(int)


# Videodan istenen numaralı kareleri sırayla okur (BGR). Kareler baştan sona okunur ama yalnızca
# istenenler çözülür; atlama (seek) bazı kodeklerde yanlış kareye gittiği için kullanılmaz.
# Video beklenenden erken biterse okunabilen kareleri döndürür.
def kareleri_oku(yol, numaralar):
    video = cv2.VideoCapture(str(yol))
    kareler = []
    try:
        istenen = sorted(numaralar)
        siradaki = 0
        for numara in range(istenen[-1] + 1):
            if not video.grab():
                break
            while siradaki < len(istenen) and istenen[siradaki] == numara:
                basarili, kare = video.retrieve()
                if not basarili:
                    return kareler
                kareler.append(kare)
                siradaki += 1
    finally:
        video.release()
    return kareler


# Karenin kısa kenarını boyut'a getirir ve ortadan boyut x boyut kırpar. Küçültürken alan
# ortalaması, büyütürken kübik ara değerleme kullanılır.
def kare_hazirla(kare, boyut):
    yukseklik, genislik = kare.shape[:2]
    oran = boyut / min(yukseklik, genislik)
    yeni_genislik = max(boyut, int(round(genislik * oran)))
    yeni_yukseklik = max(boyut, int(round(yukseklik * oran)))
    yontem = cv2.INTER_AREA if oran < 1 else cv2.INTER_CUBIC
    kare = cv2.resize(kare, (yeni_genislik, yeni_yukseklik), interpolation=yontem)
    ust = (yeni_yukseklik - boyut) // 2
    sol = (yeni_genislik - boyut) // 2
    return kare[ust:ust + boyut, sol:sol + boyut]


# Kareleri (BGR) yan yana tek bir JPEG dosyasına yazar.
def seridi_kaydet(kareler, yol, jpeg_kalitesi):
    yol.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(yol), np.hstack(kareler), [cv2.IMWRITE_JPEG_QUALITY, jpeg_kalitesi]):
        raise OSError("Kare şeridi yazılamadı: " + str(yol))


# Kare şeridini okur ve (kare sayısı, boyut, boyut, 3) boyutunda RGB dizi olarak döndürür.
def seridi_oku(yol, boyut):
    serit = cv2.imread(str(yol))
    if serit is None:
        raise OSError("Kare şeridi okunamadı: " + str(yol))
    serit = cv2.cvtColor(serit, cv2.COLOR_BGR2RGB)
    return np.stack(np.split(serit, serit.shape[1] // boyut, axis=1))


# Videonun penceresini [başlangıç, bitiş) kare numarası olarak döndürür. Yalnızca dosya kimliğine
# ve videonun kare bilgilerine bağlı; her çalıştırmada aynı pencere çıkar.
def videonun_penceresi(dosya_id, kare_hizi, kare_sayisi, ayarlar):
    return pencere_sec(kare_hizi, kare_sayisi, video_ureteci(dosya_id),
                       ayarlar["pencere_suresi_araligi"])


# Videonun penceresini saniye cinsinden, durum tablosuna yazılacak sözlük olarak döndürür.
def pencere_satiri(dosya_id, kare_hizi, kare_sayisi, ayarlar):
    baslangic, bitis = videonun_penceresi(dosya_id, kare_hizi, kare_sayisi, ayarlar)
    return {"dosya_id": dosya_id, "pencere_baslangic_sn": round(baslangic / kare_hizi, 3),
            "pencere_suresi_sn": round((bitis - baslangic) / kare_hizi, 3)}


# Tek bir videonun karelerini çıkarıp şeridini kaydeder. Paralel işlemlerde çağrılmak üzere tek
# sözlük alır ve döndürür: girdide dosya_id, yol, cikti, kare_hizi, kare_sayisi ve ayarlar;
# çıktıda dosya_id, pencere bilgisi ve durum (tamam, okunamadi, eksik_kare).
def videoyu_isle(gorev):
    ayarlar = gorev["ayarlar"]
    baslangic, bitis = videonun_penceresi(gorev["dosya_id"], gorev["kare_hizi"],
                                          gorev["kare_sayisi"], ayarlar)
    sonuc = pencere_satiri(gorev["dosya_id"], gorev["kare_hizi"], gorev["kare_sayisi"], ayarlar)
    numaralar = kare_numaralari(baslangic, bitis, ayarlar["kare_sayisi"])
    kareler = kareleri_oku(gorev["yol"], numaralar)
    if not kareler:
        return {**sonuc, "durum": "okunamadi"}
    if len(kareler) < len(numaralar):
        return {**sonuc, "durum": "eksik_kare"}
    seridi_kaydet([kare_hazirla(kare, ayarlar["boyut"]) for kare in kareler], gorev["cikti"],
                  ayarlar["jpeg_kalitesi"])
    return {**sonuc, "durum": "tamam"}
