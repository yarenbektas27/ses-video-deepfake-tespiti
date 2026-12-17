"""Video biçim bilgilerinin doğru okunduğunu, OpenCV ile geçici klasörde yazılan küçük videolarla
doğrular.

Kullanım (proje kökünden):
    pytest
"""

import cv2
import numpy as np
import pytest

from deepfake_tespit.veri_isleme.video.video_bilgisi import kodek_adi, video_bilgisi_oku

GENISLIK = 64
YUKSEKLIK = 48
KARE_HIZI = 10
KARE_SAYISI = 25


# Geçici klasöre bilinen çözünürlük, kare hızı ve kare sayısıyla küçük bir mp4 yazar.
def ornek_video(klasor):
    yol = klasor / "ornek.mp4"
    yazici = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"mp4v"), KARE_HIZI,
                             (GENISLIK, YUKSEKLIK))
    uretec = np.random.default_rng(0)
    for _ in range(KARE_SAYISI):
        yazici.write(uretec.integers(0, 256, (YUKSEKLIK, GENISLIK, 3), dtype=np.uint8))
    yazici.release()
    return yol


def test_video_bilgisi_bilinen_degerleri_okur(tmp_path):
    bilgi = video_bilgisi_oku(ornek_video(tmp_path))
    assert (bilgi["genislik"], bilgi["yukseklik"]) == (GENISLIK, YUKSEKLIK)
    assert bilgi["kare_hizi"] == pytest.approx(KARE_HIZI)
    assert bilgi["kare_sayisi"] == KARE_SAYISI
    assert bilgi["sure_sn"] == pytest.approx(KARE_SAYISI / KARE_HIZI)
    # Kodek adı OpenCV'nin okuyucusuna göre değişiyor (aynı video "FMP4" ya da "mp4v").
    assert bilgi["kodek"]
    assert bilgi["bit_hizi_kbps"] > 0


def test_video_olmayan_dosyada_none_doner(tmp_path):
    yol = tmp_path / "bozuk.mp4"
    yol.write_bytes(b"video degil")
    assert video_bilgisi_oku(yol) is None


def test_kodek_adi_dort_karakteri_cozer():
    assert kodek_adi(cv2.VideoWriter_fourcc(*"avc1")) == "avc1"
