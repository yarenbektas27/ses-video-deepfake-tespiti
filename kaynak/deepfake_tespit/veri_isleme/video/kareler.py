"""Videolardan eşit zaman aralıklı kareler alır, aynı boyuta ve aynı JPEG kalitesine getirir.

Bir videonun kareleri yan yana tek bir JPEG şeridine yazılır (boyut x kare sayısı * boyut); yüz
binlerce küçük dosya yerine video başına bir dosya olur. Boyut 16'nın katı olduğu için JPEG her
kareyi ayrı kaydedilmiş gibi sıkıştırır. Videolar PyAV ile okunur (OpenCV değişken kare hızlı
videolarda kareleri yarıda kesiyordu); kareler BGR olarak işlenip yazılır, şerit okunurken RGB'ye
çevrilir.
"""

import zlib

import av
import cv2
import numpy as np

from deepfake_tespit.ayar import TOHUM


# Videoya özgü, her çalıştırmada aynı rastgele sayı üretecini döndürür; işlem sırasından ve paralel
# işlem sayısından bağımsızdır.
def video_ureteci(dosya_id):
    return np.random.default_rng([TOHUM, zlib.crc32(dosya_id.encode("utf-8"))])


# Karelerin alınacağı zaman penceresini (başlangıç, bitiş) saniye olarak döndürür. Pencerenin
# süresi pencere_araligi'ndan rastgele seçilir; video daha kısaysa pencere videonun tamamı.
def pencere_sec(sure, uretec, pencere_araligi):
    pencere = uretec.uniform(*pencere_araligi)
    if pencere >= sure:
        return 0.0, sure
    baslangic = uretec.uniform(0, sure - pencere)
    return baslangic, baslangic + pencere


# Pencereyi sayi eşit parçaya böler ve her parçanın ortasındaki zamanı döndürür (saniye).
def hedef_zamanlar(baslangic, bitis, sayi):
    adim = (bitis - baslangic) / sayi
    return baslangic + adim * (np.arange(sayi) + 0.5)


# Karenin videonun başından itibaren zamanını (saniye) döndürür; zaman bilgisi yoksa hata verir.
def kare_zamani(kare):
    if kare.time is None:
        raise ValueError("Karenin zaman bilgisi yok.")
    return kare.time


# Her hedef zamanda ekranda olan kareyi (o zamana kadar başlamış son kareyi) BGR dizi olarak
# döndürür. Zamanlar videonun ilk karesine göre saniye ve sıralı olmalı. Kareler zamana göre
# seçildiği için değişken kare hızlı videolarda da doğrudur. Video son hedeften önce biterse son
# kare kullanılır; son hedefe ulaşılınca okuma durur.
def kareleri_oku(yol, zamanlar):
    secilenler = []
    with av.open(str(yol)) as kap:
        ilk_zaman = None
        onceki = None
        for kare in kap.decode(video=0):
            if ilk_zaman is None:
                ilk_zaman = kare_zamani(kare)
            goreli = kare_zamani(kare) - ilk_zaman
            while len(secilenler) < len(zamanlar) and goreli > zamanlar[len(secilenler)]:
                ekrandaki = onceki if onceki is not None else kare
                secilenler.append(ekrandaki.to_ndarray(format="bgr24"))
            if len(secilenler) == len(zamanlar):
                break
            onceki = kare
        while onceki is not None and len(secilenler) < len(zamanlar):
            secilenler.append(onceki.to_ndarray(format="bgr24"))
    return secilenler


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


# Karelerin sağ alt köşesindeki kenar x kenar pikseli siyaha boyar ve yeni dizi döndürür. kareler
# tek kare (yükseklik, genişlik, kanal) ya da kare yığını (..., yükseklik, genişlik, kanal)
# olabilir. pika'nın filigranını kapatmak için bütün videolara aynı uygulanır (KARARLAR.md 22).
def kose_maskele(kareler, kenar):
    maskeli = np.array(kareler, copy=True)
    if kenar > 0:
        maskeli[..., -kenar:, -kenar:, :] = 0
    return maskeli


# Videonun penceresini (başlangıç, bitiş) saniye olarak döndürür. Yalnızca dosya kimliğine ve
# videonun süresine bağlı; her çalıştırmada aynı pencere çıkar. aralik (başlangıç, bitiş) verilirse
# pencere yalnızca bu aralığın içinden seçilir: gerçek dünya kümesinde videonun yalnızca bir kısmı
# sahteyse (GERCEK_DUNYA_KUMESI.md). Aralık yoksa sonuç eskisiyle aynı.
def videonun_penceresi(dosya_id, sure, ayarlar, aralik=None):
    alt, ust = (0.0, sure) if aralik is None else (max(0.0, aralik[0]), min(sure, aralik[1]))
    if ust <= alt:
        raise ValueError("Aralık videonun içinde değil: " + str(aralik))
    baslangic, bitis = pencere_sec(ust - alt, video_ureteci(dosya_id),
                                   ayarlar["pencere_suresi_araligi"])
    return alt + baslangic, alt + bitis


# Tablo satırındaki aralığı (aralik_baslangic_sn, aralik_bitis_sn) döndürür; sütunlar yoksa ya da
# boşsa None (bütün video).
def satir_araligi(satir):
    baslangic = satir.get("aralik_baslangic_sn")
    bitis = satir.get("aralik_bitis_sn")
    if baslangic is None or bitis is None or np.isnan(float(baslangic)) or np.isnan(float(bitis)):
        return None
    return float(baslangic), float(bitis)


# Kare ya da yüz durum tablosunun dosya adını döndürür (ör. kare_bilgileri.csv). Tek bir veri seti
# ayrı işlendiyse adı eklenir (kare_bilgileri_gercek_dunya.csv); denemede "_deneme" eklenir.
def durum_tablosu_adi(on_ek, veri_seti=None, deneme=False):
    return (on_ek + ("_" + veri_seti if veri_seti else "") + ("_deneme" if deneme else "")
            + ".csv")


# Videonun penceresini, durum tablosuna yazılacak sözlük olarak döndürür.
def pencere_satiri(dosya_id, sure, ayarlar, aralik=None):
    baslangic, bitis = videonun_penceresi(dosya_id, sure, ayarlar, aralik)
    return {"dosya_id": dosya_id, "pencere_baslangic_sn": round(baslangic, 3),
            "pencere_suresi_sn": round(bitis - baslangic, 3)}


# Tek bir videonun karelerini çıkarıp şeridini kaydeder. Paralel işlemlerde çağrılmak üzere tek
# sözlük alır ve döndürür: girdide dosya_id, yol, cikti, sure_sn, ayarlar ve isteğe bağlı aralik;
# çıktıda dosya_id, pencere bilgisi ve durum (tamam, okunamadi).
def videoyu_isle(gorev):
    ayarlar = gorev["ayarlar"]
    aralik = gorev.get("aralik")
    baslangic, bitis = videonun_penceresi(gorev["dosya_id"], gorev["sure_sn"], ayarlar, aralik)
    sonuc = pencere_satiri(gorev["dosya_id"], gorev["sure_sn"], ayarlar, aralik)
    try:
        kareler = kareleri_oku(gorev["yol"], hedef_zamanlar(baslangic, bitis,
                                                            ayarlar["kare_sayisi"]))
    except (av.error.FFmpegError, ValueError):
        return {**sonuc, "durum": "okunamadi"}
    if len(kareler) < ayarlar["kare_sayisi"]:
        return {**sonuc, "durum": "okunamadi"}
    seridi_kaydet([kare_hazirla(kare, ayarlar["boyut"]) for kare in kareler], gorev["cikti"],
                  ayarlar["jpeg_kalitesi"])
    return {**sonuc, "durum": "tamam"}
