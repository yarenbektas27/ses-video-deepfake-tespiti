"""Demoda gösterilen metinleri, galerileri ve tabloları doğrular: Türkçe sayı biçimi, eşiğe yakın
kararın işaretlenmesi, yüzsüz video, sessiz video ve pencere tablosu.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np

from deepfake_tespit.tahmin.sunum import (
    galeri_ogeleri,
    karar_metni,
    pencere_tablosu,
    ses_ozeti,
    sayi_yaz,
    video_ozeti,
    yuzde_yaz,
)

BILGI = {"genislik": 1280, "yukseklik": 720, "kare_hizi": 29.97, "sure_sn": 12.4, "kodek": "h264"}


# Testler için bir video sonucu; yuzlu False ise yüz dalı boş.
def video_sonucu(yuzlu=True):
    kareler = np.zeros((4, 8, 8, 3), dtype=np.uint8)
    return {"video_bilgisi": BILGI, "pencere": (3.25, 6.1), "zamanlar": [3.3, 4.2, 5.1, 6.0],
            "kare_skoru": 1.234, "yuz_skoru": -0.5 if yuzlu else None,
            "yuzlu_kare": 4 if yuzlu else 1, "kare_kareleri": kareler,
            "kare_kare_skorlari": np.array([0.1, 2.0, -1.0, 1.5]),
            "yuz_kareleri": kareler if yuzlu else None,
            "yuz_kare_skorlari": np.array([0.0, 0.0, 1.0, 0.0]) if yuzlu else None,
            "olasilik": 0.9724, "esik_olasilik": 0.6648, "karar": "sahte"}


# Isı haritası yerine sabit bir harita döndüren sahte tahminci.
class SahteTahminci:

    # Her karede ortada pozitif bir bölge olan haritayı ve sabit skoru döndürür.
    def isi_haritasi(self, kare, kaynak, pencere, adim, batch):
        harita = np.zeros(kare.shape[:2])
        harita[2:6, 2:6] = 0.75
        return harita, 2.0


def test_sayilar_turkce_yazilir():
    assert sayi_yaz(1.236) == "1,24"
    assert yuzde_yaz(0.8534) == "%85,3"


def test_esige_yakin_karar_isaretlenir():
    assert "güvenilmemeli" not in karar_metni("sahte", 0.97, 0.66)
    assert "güvenilmemeli" in karar_metni("sahte", 0.70, 0.66)
    assert karar_metni("gerçek", 0.2, 0.66).startswith("**Gerçek**")


def test_video_ozeti_yuzlu_ve_yuzsuz():
    metin = video_ozeti(video_sonucu())
    assert "**Sahte** (sahte olasılığı %97,2, eşik %66,5)" in metin
    assert "3,2–6,1 sn (4 kare)" in metin
    assert "Yüz dalının skoru: -0,5 (4/4 karede yüz bulundu)" in metin
    assert "1280x720" in metin
    assert "yeterli yüz bulunamadı (1/4" in video_ozeti(video_sonucu(yuzlu=False))


def test_galeri_en_supheli_kareleri_haritalariyla_verir():
    ogeler = galeri_ogeleri(SahteTahminci(), video_sonucu(), "kare",
                            {"pencere": 4, "adim": 2, "batch": 8}, 2)
    assert len(ogeler) == 4
    assert ogeler[0][1] == "2. kare, 4,2 sn, skor 2,0"
    assert ogeler[2][1].startswith("4. kare, 6,0 sn")
    assert ogeler[1][1] == "Harita, en büyük etki 0,75"
    assert ogeler[1][0][3, 3, 0] > ogeler[1][0][0, 0, 0]
    assert galeri_ogeleri(SahteTahminci(), video_sonucu(yuzlu=False), "yuz",
                          {"pencere": 4, "adim": 2, "batch": 8}, 2) == []


def test_ses_ozeti_ve_pencere_tablosu():
    sonuc = {"sure_sn": 5.0, "pencere_suresi_sn": 4.0, "pencere_baslangiclari": [0.0, 1.0],
             "pencere_olasiliklari": np.array([0.2, 0.9]), "olasilik": 0.81, "esik": 0.5,
             "karar": "sahte"}
    metin = ses_ozeti(sonuc)
    assert "**Sahte** (sahte olasılığı %81,0, eşik %50,0)" in metin
    assert "En şüpheli pencere: 1,0–5,0 sn (sahte olasılığı %90,0)" in metin
    tablo = pencere_tablosu(sonuc)
    assert tablo["Bitiş (sn)"].tolist() == [4.0, 5.0]
    assert tablo["Sahte olasılığı (%)"].tolist() == [20.0, 90.0]
    assert "videoda ses yok" in ses_ozeti(None, baslik="Videonun sesi")
    assert pencere_tablosu(None).empty
