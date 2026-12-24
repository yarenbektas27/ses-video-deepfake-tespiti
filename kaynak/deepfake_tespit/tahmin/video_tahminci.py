"""Tek bir videoyu son video sistemiyle değerlendirir (Faz 7 demosu).

Test edilen sistemin aynısı çalışır; ön işleme yeniden yazılmadı, eğitimdeki fonksiyonlar
kullanılıyor:
1. Kare ve yüz şeritleri kareler.videoyu_isle ve yuzler.videonun_yuzlerini_isle ile çıkarılıp
   JPEG olarak kaydedilir ve SeritVeriKumesi ile geri okunur. Tam karelerin sağ alt köşesi
   maskelenir (KARARLAR.md 22).
2. CLIP öznitelikleri çıkarılır; iki dalın başlıkları kare başına skor (logit) verir.
3. Video skoru kare skorlarından sistemde seçilen yöntemle (medyan) alınır; iki dal val'de
   eğitilen birleştiriciyle birleştirilir ve val'de seçilen eşikle karar verilir
   (video_esik.yaml, video_sistemi.sistem_oku).

Pencere: videodan tek bir pencere (16 kare) alınır, yeri dosya kimliğinden belirlenir. Dosya
kimliği verilmezse dosyanın içeriğinin özetinden türetilir; aynı video, adı ne olursa olsun,
her seferinde aynı pencereyi ve aynı sonucu verir. aralik (başlangıç, bitiş) verilirse pencere
bu aralıktan seçilir.

Bu bir analiz aracıdır; verdiği sayılar val ve test sonuçlarının yerine geçmez.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from deepfake_tespit.ayar import ayar_yukle
from deepfake_tespit.degerlendirme.birlestirme import video_skoru
from deepfake_tespit.degerlendirme.video_sistemi import (
    baslik_yukle,
    birlestirici_yukle,
    sistem_oku,
    son_skorlar,
)
from deepfake_tespit.mimariler.video_baslik import ham_skor_hesapla
from deepfake_tespit.oznitelikler.clip_oznitelik import clip_oznitelikleri, clip_yukle
from deepfake_tespit.veri_isleme.video.kareler import (
    hedef_zamanlar,
    videonun_penceresi,
    videoyu_isle,
)
from deepfake_tespit.veri_isleme.video.veri_kumesi import SeritVeriKumesi
from deepfake_tespit.veri_isleme.video.video_bilgisi import video_bilgisi_oku
from deepfake_tespit.veri_isleme.video.yuzler import (
    YUZ_MODEL_YOLU,
    dosya_ozeti,
    videonun_yuzlerini_isle,
    yuz_bulucu,
    yuz_modelini_hazirla,
)

KAYNAKLAR = ("kare", "yuz")
# Dosya kimliği verilmeyen videolarda kimliğe alınan özet karakteri sayısı
OZET_UZUNLUGU = 16
KARAR_SAHTE = "sahte"
KARAR_GERCEK = "gerçek"


# Video sisteminin skorunu (logit) sahte olasılığına çevirir.
def olasiliga_cevir(skor):
    return float(expit(skor))


# Videonun içeriğinden dosya kimliği türetir (pencerenin yerini belirler).
def icerik_kimligi(yol):
    return "demo_" + dosya_ozeti(yol)[:OZET_UZUNLUGU]


# Videonun şerit çıkarmaya uygun olup olmadığını denetler; kare_cikar.py'deki kurallar. Uygun
# değilse nedenini, uygunsa None döndürür.
def video_uygun_mu(bilgi, kare_ayarlari):
    if bilgi is None:
        return "video okunamadı"
    if min(bilgi["genislik"], bilgi["yukseklik"]) < kare_ayarlari["en_kucuk_kenar"]:
        return ("videonun kısa kenarı " + str(kare_ayarlari["en_kucuk_kenar"])
                + " pikselden küçük")
    if bilgi["kare_sayisi"] < kare_ayarlari["en_az_kare"]:
        return "videoda " + str(kare_ayarlari["en_az_kare"]) + " kareden az kare var"
    return None


# Son video sistemini çalıştıran tahminci. Modeller bir kez yüklenir, her video için tahmin_et
# çağrılır. Bileşenler dışarıdan verilir (testler için); dosyalardan kurmak için yukle.
class VideoTahminci:

    # sistem: sistem_oku'nun sözlüğü; clip: (kodlayıcı, ortalama, sapma); basliklar: kaynak ->
    # başlık; bulucu: yüz bulucu (YuNet ya da aynı arayüzde bir nesne).
    def __init__(self, sistem, kare_ayarlari, yuz_ayarlari, clip, basliklar, birlestirici,
                 bulucu):
        self.sistem = sistem
        self.kare_ayarlari = kare_ayarlari
        self.yuz_ayarlari = yuz_ayarlari
        self.kodlayici, self.ortalama, self.sapma = clip
        self.basliklar = basliklar
        self.birlestirici = birlestirici
        self.bulucu = bulucu

    # Ayar dosyalarından, val'de seçilen sistemden ve modeller/ klasöründen tahminciyi kurar.
    # cihaz verilmezse GPU varsa GPU kullanılır.
    @classmethod
    def yukle(cls, cihaz=None):
        veri_ayarlari = ayar_yukle("video_veri.yaml")
        clip_ayarlari = ayar_yukle("video_clip.yaml")
        sistem = sistem_oku(birlestirme=clip_ayarlari["birlestirme"])
        cihaz = cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
        clip = clip_yukle(clip_ayarlari["model"]["ad"], clip_ayarlari["model"]["agirliklar"],
                          cihaz)
        basliklar = {"kare": baslik_yukle(sistem["kare_basligi"]),
                     "yuz": baslik_yukle(sistem["yuz_basligi"])}
        yuz_ayarlari = veri_ayarlari["yuzler"]
        yuz_modelini_hazirla(YUZ_MODEL_YOLU, yuz_ayarlari["model_adresi"],
                             yuz_ayarlari["model_sha256"])
        bulucu = yuz_bulucu(YUZ_MODEL_YOLU, yuz_ayarlari["skor_esigi"])
        return cls(sistem, veri_ayarlari["kareler"], yuz_ayarlari, clip, basliklar,
                   birlestirici_yukle(sistem), bulucu)

    # Kaynağın (kare ya da yüz) şeridini okur, modelin gördüğü hâle getirir (kare şeridinde
    # köşe maskesi) ve kare başına skorları hesaplar. (kareler uint8 (16, boyut, boyut, 3),
    # kare skorları (16,) float64) döndürür.
    def seridi_skorla(self, serit_yolu, kaynak):
        maske = self.kare_ayarlari["filigran_maskesi"] if kaynak == "kare" else 0
        boyut = self.kare_ayarlari["boyut"] if kaynak == "kare" else self.yuz_ayarlari["boyut"]
        kareler = SeritVeriKumesi([serit_yolu], boyut, maske)[0]
        oznitelikler = clip_oznitelikleri(self.kodlayici, kareler, self.ortalama, self.sapma,
                                          len(kareler))
        return kareler.numpy(), ham_skor_hesapla(self.basliklar[kaynak], oznitelikler)

    # Kare skorlarından video skorunu (logit) sistemin yöntemiyle hesaplar.
    def video_skorunu_hesapla(self, kare_skorlari):
        return float(video_skoru(np.asarray(kare_skorlari)[None, :], self.sistem["kare_yontemi"],
                                 self.sistem["en_yuksek_sayisi"])[0])

    # İki dalın video skorlarından son skoru (logit) hesaplar; yüz skoru None ise yüz yok.
    def son_skor(self, kare_skoru, yuz_skoru):
        tablo = pd.DataFrame({"yuz": [np.nan if yuz_skoru is None else yuz_skoru],
                              "kare": [kare_skoru]})
        return float(son_skorlar(tablo, self.sistem["dal_yontemi"], self.birlestirici)[0])

    # Bir videoyu değerlendirir. Sonuç sözlüğü: dosya_id, pencere (başlangıç, bitiş, saniye),
    # zamanlar (16 karenin saniyeleri), kare ve yüz dallarının kare başına skorları ve video
    # skorları, modelin gördüğü kareler ve yüzler, yüz bulunan kare sayısı, son skor (logit),
    # sahte olasılığı, eşik ve karar. Video uygun değilse ValueError verir.
    def tahmin_et(self, yol, dosya_id=None, aralik=None):
        yol = Path(yol)
        dosya_id = dosya_id or icerik_kimligi(yol)
        bilgi = video_bilgisi_oku(yol)
        sorun = video_uygun_mu(bilgi, self.kare_ayarlari)
        if sorun is not None:
            raise ValueError("Video değerlendirilemiyor: " + sorun + ".")
        baslangic, bitis = videonun_penceresi(dosya_id, bilgi["sure_sn"], self.kare_ayarlari,
                                              aralik)
        sonuc = {"dosya_id": dosya_id, "pencere": (baslangic, bitis),
                 "zamanlar": hedef_zamanlar(baslangic, bitis, self.kare_ayarlari["kare_sayisi"]),
                 "video_bilgisi": bilgi}
        with tempfile.TemporaryDirectory() as klasor:
            klasor = Path(klasor)
            ortak = {"dosya_id": dosya_id, "yol": yol, "sure_sn": bilgi["sure_sn"],
                     "aralik": aralik}
            kare_durumu = videoyu_isle({**ortak, "cikti": klasor / "kare.jpg",
                                        "ayarlar": self.kare_ayarlari})
            if kare_durumu["durum"] != "tamam":
                raise ValueError("Video değerlendirilemiyor: kareler okunamadı.")
            yuz_durumu = videonun_yuzlerini_isle(
                {**ortak, "cikti": klasor / "yuz.jpg", "kare_ayarlari": self.kare_ayarlari,
                 "yuz_ayarlari": self.yuz_ayarlari, "model_yolu": YUZ_MODEL_YOLU},
                bulucu=self.bulucu)
            sonuc["yuzlu_kare"] = yuz_durumu.get("yuzlu_kare", 0)
            for kaynak in KAYNAKLAR:
                serit = klasor / (kaynak + ".jpg")
                if not serit.exists():
                    sonuc[kaynak + "_kareleri"] = None
                    sonuc[kaynak + "_kare_skorlari"] = None
                    sonuc[kaynak + "_skoru"] = None
                    continue
                kareler, skorlar = self.seridi_skorla(serit, kaynak)
                sonuc[kaynak + "_kareleri"] = kareler
                sonuc[kaynak + "_kare_skorlari"] = skorlar
                sonuc[kaynak + "_skoru"] = self.video_skorunu_hesapla(skorlar)
        skor = self.son_skor(sonuc["kare_skoru"], sonuc["yuz_skoru"])
        sonuc.update({"skor": skor, "olasilik": olasiliga_cevir(skor),
                      "esik": self.sistem["esik"],
                      "esik_olasilik": olasiliga_cevir(self.sistem["esik"]),
                      "karar": KARAR_SAHTE if skor > self.sistem["esik"] else KARAR_GERCEK})
        return sonuc
