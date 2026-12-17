"""GenVideo arşivlerinden alt küme çıkaran fonksiyonları küçük, geçici arşivlerle doğrular: kesik
arşiv, tekrarlanabilir seçim, kaldığı yerden devam.

Kullanım (proje kökünden):
    pytest
"""

import random
import tarfile

import pytest

from deepfake_tespit.veri_isleme.video.arsiv import ornek_sec, uyeleri_cikar, video_uyelerini_oku

VIDEO_SAYISI = 6


# Geçici klasörde, GenVideo'daki gibi tek alt klasörlü bir arşiv yapar. Videoların içeriği rastgele
# bayt: mp4 gibi neredeyse hiç sıkışmıyor. Arşivin yolunu ve {dosya adı: içerik} sözlüğünü döndürür.
def ornek_arsiv(klasor, sikistir):
    kaynak = klasor / "kaynak" / "train_SVD"
    kaynak.mkdir(parents=True)
    icerikler = {}
    for numara in range(VIDEO_SAYISI):
        ad = "SVD_" + str(numara) + ".mp4"
        icerikler[ad] = random.Random(numara).randbytes(1000 * (numara + 1))
        (kaynak / ad).write_bytes(icerikler[ad])
    (kaynak / "notlar.txt").write_text("video değil")
    arsiv_yolu = klasor / ("arsiv.tar.gz" if sikistir else "arsiv.tar")
    with tarfile.open(arsiv_yolu, "w:gz" if sikistir else "w") as arsiv:
        arsiv.add(kaynak, arcname="./train_SVD")
    return arsiv_yolu, icerikler


@pytest.mark.parametrize("sikistir", [False, True])
def test_tam_arsivde_yalnizca_videolar_listelenir(tmp_path, sikistir):
    arsiv_yolu, icerikler = ornek_arsiv(tmp_path, sikistir)
    with tarfile.open(arsiv_yolu, "r:*") as arsiv:
        uyeler, atlanan = video_uyelerini_oku(arsiv)
    assert atlanan is None
    assert sorted(uye.name.split("/")[-1] for uye in uyeler) == sorted(icerikler)


# Arşivin baytlarını kesme noktasına kadar yeni bir dosyaya yazar ve yolunu döndürür.
def kesik_kopya(arsiv_yolu, kesme_noktasi):
    kesik_yol = arsiv_yolu.with_name("kesik_" + arsiv_yolu.name)
    kesik_yol.write_bytes(arsiv_yolu.read_bytes()[:kesme_noktasi])
    return kesik_yol


# Sıkıştırılmamış arşivde 4. videonun verisinin ortası; sıkıştırılmışta dosyanın yarısı.
def video_ortasi(arsiv_yolu, sikistir):
    if sikistir:
        return arsiv_yolu.stat().st_size // 2
    with tarfile.open(arsiv_yolu) as arsiv:
        uye = arsiv.getmember("./train_SVD/SVD_3.mp4")
    return uye.offset_data + uye.size // 2


@pytest.mark.parametrize("sikistir", [False, True])
def test_kesik_arsivde_son_video_atlanir_kalanlar_saglam(tmp_path, sikistir):
    arsiv_yolu, icerikler = ornek_arsiv(tmp_path, sikistir)
    kesik_yol = kesik_kopya(arsiv_yolu, video_ortasi(arsiv_yolu, sikistir))

    with tarfile.open(kesik_yol, "r:*") as arsiv:
        uyeler, atlanan = video_uyelerini_oku(arsiv)
        assert atlanan is not None
        assert 0 < len(uyeler) < VIDEO_SAYISI
        # Sıkıştırılmamış arşiv 4. videonun ortasından kesildi; atlanan o olmalı.
        if not sikistir:
            assert atlanan == "./train_SVD/SVD_3.mp4"
        cikarilan, _ = uyeleri_cikar(arsiv, uyeler, tmp_path / "hedef")
    assert cikarilan == len(uyeler)
    for uye in uyeler:
        ad = uye.name.split("/")[-1]
        assert (tmp_path / "hedef" / ad).read_bytes() == icerikler[ad]


def test_video_sinirinda_kesilen_arsivde_son_video_atilmaz(tmp_path):
    # Kesme tam bir videonun bitiminden sonraki blok sınırına denk gelirse son video eksiksizdir.
    arsiv_yolu, _ = ornek_arsiv(tmp_path, sikistir=False)
    with tarfile.open(arsiv_yolu) as arsiv:
        uye = arsiv.getmember("./train_SVD/SVD_3.mp4")
    blok_sonu = -(-(uye.offset_data + uye.size) // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
    with tarfile.open(kesik_kopya(arsiv_yolu, blok_sonu), "r:*") as arsiv:
        uyeler, atlanan = video_uyelerini_oku(arsiv)
    assert atlanan is None
    assert uyeler[-1].name == "./train_SVD/SVD_3.mp4"


def test_ornek_sec_tekrarlanabilir_ve_siradan_bagimsiz():
    adlar = ["v" + str(numara) + ".mp4" for numara in range(100)]
    secim = ornek_sec(adlar, 10, tohum=42)
    assert len(secim) == 10 and len(set(secim)) == 10
    assert secim == sorted(secim)
    assert ornek_sec(list(reversed(adlar)), 10, tohum=42) == secim
    assert ornek_sec(adlar, 10, tohum=7) != secim
    # Yeterli ad yoksa hepsi döner.
    assert ornek_sec(adlar[:5], 10, tohum=42) == sorted(adlar[:5])


def test_cikarma_kaldigi_yerden_surer_ve_yarim_dosyayi_yeniden_yazar(tmp_path):
    arsiv_yolu, icerikler = ornek_arsiv(tmp_path, sikistir=True)
    hedef = tmp_path / "hedef"
    with tarfile.open(arsiv_yolu, "r:*") as arsiv:
        uyeler, _ = video_uyelerini_oku(arsiv)
        assert uyeleri_cikar(arsiv, uyeler[:2], hedef) == (2, 0)

    # Biri eksik yazılmış gibi kısaltılır; ikinci çalıştırma onu yeniden yazmalı, ötekini atlamalı.
    yarim_dosya = hedef / uyeler[0].name.split("/")[-1]
    yarim_dosya.write_bytes(b"eksik")
    with tarfile.open(arsiv_yolu, "r:*") as arsiv:
        uyeler, _ = video_uyelerini_oku(arsiv)
        assert uyeleri_cikar(arsiv, uyeler, hedef) == (VIDEO_SAYISI - 1, 1)

    assert sorted(dosya.name for dosya in hedef.iterdir()) == sorted(icerikler)
    for ad, icerik in icerikler.items():
        assert (hedef / ad).read_bytes() == icerik


def test_ayni_adli_iki_video_hata_verir(tmp_path):
    arsiv_yolu = tmp_path / "cift.tar"
    for alt_klasor in ["a", "b"]:
        (tmp_path / alt_klasor).mkdir()
        (tmp_path / alt_klasor / "v.mp4").write_bytes(b"video")
    with tarfile.open(arsiv_yolu, "w") as arsiv:
        arsiv.add(tmp_path / "a" / "v.mp4", arcname="a/v.mp4")
        arsiv.add(tmp_path / "b" / "v.mp4", arcname="b/v.mp4")
    with tarfile.open(arsiv_yolu, "r:*") as arsiv, pytest.raises(ValueError):
        video_uyelerini_oku(arsiv)
