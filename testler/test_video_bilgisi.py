"""Video biçim bilgilerinin doğru okunduğunu, geçici klasörde yazılan küçük videolarla doğrular;
değişken kare hızlı videoda kare sayısı ve süre de doğru çıkmalı.

Kullanım (proje kökünden):
    pytest
"""

import pytest
from video_yardimci import zamanli_video

from deepfake_tespit.veri_isleme.video.video_bilgisi import bilgileri_oku, video_bilgisi_oku

GENISLIK = 64
YUKSEKLIK = 48
# 10 kare/sn'de 25 kare: 0, 100, ..., 2400 ms.
SABIT_ZAMANLAR = [100 * numara for numara in range(25)]
# Aralıkları düzensiz 9 kare; son kare 1,99. saniyede.
DEGISKEN_ZAMANLAR = [0, 100, 150, 400, 420, 900, 1000, 1500, 1990]


def test_video_bilgisi_bilinen_degerleri_okur(tmp_path):
    bilgi = video_bilgisi_oku(zamanli_video(tmp_path / "sabit.mp4", SABIT_ZAMANLAR))
    assert (bilgi["genislik"], bilgi["yukseklik"]) == (GENISLIK, YUKSEKLIK)
    assert bilgi["kare_sayisi"] == len(SABIT_ZAMANLAR)
    # Son kare 2,4. saniyede başlıyor; süresi yazıcıya göre 20–100 ms.
    assert 2.4 < bilgi["sure_sn"] <= 2.5
    assert bilgi["kare_hizi"] == pytest.approx(10, abs=0.5)
    assert bilgi["kodek"] == "mpeg4"
    assert bilgi["bit_hizi_kbps"] > 0


def test_degisken_kare_hizli_videoda_kare_sayisi_ve_sure_dogru(tmp_path):
    bilgi = video_bilgisi_oku(zamanli_video(tmp_path / "degisken.mp4", DEGISKEN_ZAMANLAR))
    assert bilgi["kare_sayisi"] == len(DEGISKEN_ZAMANLAR)
    assert 1.99 < bilgi["sure_sn"] <= 2.1


def test_video_olmayan_dosyada_none_doner(tmp_path):
    yol = tmp_path / "bozuk.mp4"
    yol.write_bytes(b"video degil")
    assert video_bilgisi_oku(yol) is None


def test_bilgileri_oku_sirayi_ve_durumlari_korur(tmp_path):
    video = zamanli_video(tmp_path / "sabit.mp4", SABIT_ZAMANLAR)
    bozuk = tmp_path / "bozuk.mp4"
    bozuk.write_bytes(b"video degil")
    bildirimler = []
    tablo = bilgileri_oku([video, bozuk, tmp_path / "yok.mp4", video], ilerleme_araligi=2,
                          bildir=lambda *parcalar: bildirimler.append(parcalar))
    assert tablo["durum"].tolist() == ["tamam", "okunamadi", "eksik", "tamam"]
    assert tablo["genislik"].tolist()[0] == GENISLIK
    assert str(tablo["genislik"].dtype) == "Int64"
    assert len(bildirimler) == 2
