"""Video tahmincisini küçük bir sahte kodlayıcı, oyuncak başlıklar ve sahte yüz bulucuyla
doğrular: adımların sistemdeki fonksiyonlarla aynı hesaplanması, köşe maskesi, pencerenin
içerikten belirlenmesi, aralık, yüzsüz video ve uygun olmayan videolar. Sistem CLIP'in bir ara
katman grubunu kullanıyorsa karelerin o grubun öznitelikleriyle skorlanması (küçük, rastgele
ağırlıklı bir CLIP ile). Gerçek CLIP ve YuNet testlerde indirilmez.

Kullanım (proje kökünden):
    pytest
"""

import shutil

import numpy as np
import pytest
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from video_yardimci import SahteBulucu, zamanli_video

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.degerlendirme.birlestirme import OGRENILEN, ogrenilen_oznitelikler
from deepfake_tespit.mimariler.video_baslik import ham_skor_hesapla
from deepfake_tespit.oznitelikler.clip_oznitelik import (
    clip_ara_oznitelikleri,
    clip_oznitelikleri,
    clip_yukle,
)
from deepfake_tespit.tahmin.video_tahminci import (
    KARAR_GERCEK,
    KARAR_SAHTE,
    VideoTahminci,
    en_supheli_kareler,
    video_uygun_mu,
)
from deepfake_tespit.veri_isleme.video.kareler import kose_maskele

ZAMANLAR = list(range(0, 4000, 160))
GENISLIK, YUKSEKLIK = 128, 96
KARE_AYARLARI = {"kare_sayisi": 6, "pencere_suresi_araligi": [1.0, 2.0], "boyut": 32,
                 "jpeg_kalitesi": 90, "en_kucuk_kenar": 32, "en_az_kare": 8,
                 "filigran_maskesi": 4}
YUZ_AYARLARI = {"skor_esigi": 0.9, "tespit_kenari": 640, "en_kucuk_yuz": 10, "kenar_payi": 1.3,
                "en_az_yuzlu_kare": 3, "boyut": 32, "jpeg_kalitesi": 90}
YUZ_KUTUSU = (40, 30, 32, 32, 0.95)


# Kareleri kanal ortalamalarına ve genel ortalamaya indiren sahte kodlayıcı (CLIP'in yerine).
class SahteKodlayici(torch.nn.Module):

    # Kanal ortalamaları (3) ve genel ortalama (1): dört boyutlu öznitelik.
    def forward(self, girdi):
        kanallar = girdi.mean(dim=(2, 3))
        return torch.cat([kanallar, kanallar.mean(dim=1, keepdim=True)], dim=1)


# Dört boyutlu rastgele özniteliklerde eğitilmiş oyuncak başlık.
def oyuncak_baslik(tohum):
    uretec = np.random.default_rng(tohum)
    oznitelikler = uretec.normal(size=(100, 4))
    etiketler = np.where(oznitelikler[:, 3] > 0, ETIKET_SAHTE, ETIKET_GERCEK)
    return Pipeline([("olcekleyici", StandardScaler()),
                     ("model", LogisticRegression())]).fit(oznitelikler, etiketler)


# Oyuncak dal skorlarında eğitilmiş öğrenilen birleştirici.
def oyuncak_birlestirici():
    yuz = np.array([2.0, np.nan, -1.0, 0.5, np.nan, -2.0])
    kare = np.array([1.0, 3.0, -2.0, -0.5, -1.0, 0.0])
    etiketler = [ETIKET_SAHTE, ETIKET_SAHTE, ETIKET_GERCEK, ETIKET_GERCEK, ETIKET_GERCEK,
                 ETIKET_GERCEK]
    return LogisticRegression().fit(ogrenilen_oznitelikler(yuz, kare), etiketler)


# Sahte bileşenlerle tahminci kurar; yuzlu False ise bulucu hiç yüz bulmaz.
def tahminci(yuzlu=True, dal_yontemi=OGRENILEN):
    sistem = {"kare_yontemi": "medyan", "en_yuksek_sayisi": 4, "dal_yontemi": dal_yontemi,
              "esik": 0.1}
    clip = (SahteKodlayici(), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1))
    bulucu = SahteBulucu([YUZ_KUTUSU] if yuzlu else [], GENISLIK)
    return VideoTahminci(sistem, KARE_AYARLARI, YUZ_AYARLARI, clip,
                         {"kare": oyuncak_baslik(0), "yuz": oyuncak_baslik(1)},
                         oyuncak_birlestirici() if dal_yontemi == OGRENILEN else None, bulucu)


# Testlerde kullanılan küçük video.
def ornek_video(klasor, ad="v.mp4"):
    return zamanli_video(klasor / ad, ZAMANLAR, genislik=GENISLIK, yukseklik=YUKSEKLIK)


def test_adimlar_sistemdeki_hesapla_tutarli(tmp_path):
    model = tahminci()
    sonuc = model.tahmin_et(ornek_video(tmp_path))
    for kaynak in ["kare", "yuz"]:
        assert sonuc[kaynak + "_kareleri"].shape == (6, 32, 32, 3)
        assert sonuc[kaynak + "_kare_skorlari"].shape == (6,)
        assert sonuc[kaynak + "_skoru"] == pytest.approx(np.median(sonuc[kaynak
                                                                         + "_kare_skorlari"]))
    beklenen = model.birlestirici.decision_function(
        ogrenilen_oznitelikler([sonuc["yuz_skoru"]], [sonuc["kare_skoru"]]))[0]
    assert sonuc["skor"] == pytest.approx(beklenen)
    assert sonuc["olasilik"] == pytest.approx(expit(sonuc["skor"]))
    assert sonuc["esik_olasilik"] == pytest.approx(expit(0.1))
    assert sonuc["karar"] == (KARAR_SAHTE if sonuc["skor"] > 0.1 else KARAR_GERCEK)
    assert sonuc["yuzlu_kare"] == 6


def test_kare_seridinde_kose_maskeli_yuzde_degil(tmp_path):
    sonuc = tahminci().tahmin_et(ornek_video(tmp_path))
    assert (sonuc["kare_kareleri"][:, -4:, -4:] == 0).all()
    assert sonuc["yuz_kareleri"][:, -4:, -4:].max() > 0


def test_pencere_icerikten_belirlenir_aralik_icinden_secilir(tmp_path):
    model = tahminci()
    ilk = model.tahmin_et(ornek_video(tmp_path))
    kopya = shutil.copy(tmp_path / "v.mp4", tmp_path / "baska_ad.mp4")
    ikinci = model.tahmin_et(kopya)
    assert ilk["dosya_id"] == ikinci["dosya_id"]
    assert ilk["pencere"] == ikinci["pencere"]
    assert ilk["skor"] == ikinci["skor"]
    baslangic, bitis = model.tahmin_et(kopya, aralik=(2.5, 3.9))["pencere"]
    assert 2.5 <= baslangic < bitis <= 3.9
    assert model.tahmin_et(kopya, dosya_id="baska")["pencere"] != ilk["pencere"]


def test_yuz_yoksa_yuz_dali_bos_birlestirici_yalniz_kareyle(tmp_path):
    model = tahminci(yuzlu=False)
    sonuc = model.tahmin_et(ornek_video(tmp_path))
    assert sonuc["yuz_skoru"] is None and sonuc["yuz_kareleri"] is None
    assert sonuc["yuzlu_kare"] == 0
    beklenen = model.birlestirici.decision_function(
        ogrenilen_oznitelikler([np.nan], [sonuc["kare_skoru"]]))[0]
    assert sonuc["skor"] == pytest.approx(beklenen)


def test_sabit_kuralli_sistem_birlestirici_istemez(tmp_path):
    sonuc = tahminci(dal_yontemi="yalniz_kare").tahmin_et(ornek_video(tmp_path))
    assert sonuc["skor"] == pytest.approx(sonuc["kare_skoru"])


def test_uygun_olmayan_videolar_reddedilir(tmp_path):
    kucuk = zamanli_video(tmp_path / "k.mp4", ZAMANLAR, genislik=16, yukseklik=16)
    with pytest.raises(ValueError, match="kısa kenarı"):
        tahminci().tahmin_et(kucuk)
    bozuk = tmp_path / "bozuk.mp4"
    bozuk.write_bytes(b"video degil")
    with pytest.raises(ValueError, match="okunamadı"):
        tahminci().tahmin_et(bozuk)
    assert "kareden az" in video_uygun_mu({"genislik": 64, "yukseklik": 64, "kare_sayisi": 3},
                                          KARE_AYARLARI)
    assert video_uygun_mu({"genislik": 64, "yukseklik": 64, "kare_sayisi": 30},
                          KARE_AYARLARI) is None


def test_isi_haritasi_maskeli_koseyi_sifir_gosterir(tmp_path):
    model = tahminci()
    sonuc = model.tahmin_et(ornek_video(tmp_path))
    sira = en_supheli_kareler(sonuc["kare_kare_skorlari"], 1)[0]
    harita, temel = model.isi_haritasi(sonuc["kare_kareleri"][sira], "kare", 8, 4, 16)
    assert harita.shape == (32, 32)
    assert temel == pytest.approx(sonuc["kare_kare_skorlari"][sira])
    assert (harita[-4:, -4:] == 0).all()
    assert np.abs(harita).max() > 0
    yuz_haritasi, _ = model.isi_haritasi(sonuc["yuz_kareleri"][0], "yuz", 8, 4, 16)
    assert yuz_haritasi[-4:, -4:].any()


def test_en_supheli_kareler_skora_gore_siralanir():
    assert en_supheli_kareler([0.1, 2.0, -1.0, 2.0, 0.5], 3) == [1, 3, 4]


def test_ara_katman_grubuyla_kareler_o_grubun_oznitelikleriyle_skorlanir():
    torch.manual_seed(0)
    kodlayici, ortalama, sapma = clip_yukle("ViT-S-32", None, "cpu")
    genislik = kodlayici.transformer.width
    uretec = np.random.default_rng(3)
    baslik = Pipeline([("olcekleyici", StandardScaler()), ("model", LogisticRegression())]).fit(
        uretec.normal(size=(40, genislik)), np.arange(40) % 2)
    grup = {"orta": [5, 8]}
    model = VideoTahminci({}, KARE_AYARLARI, YUZ_AYARLARI, (kodlayici, ortalama, sapma),
                          {"kare": baslik, "yuz": baslik}, None, None, ara_grubu=grup)
    kareler = uretec.integers(0, 255, (2, 224, 224, 3)).astype(np.uint8)
    maskeli = kose_maskele(kareler, KARE_AYARLARI["filigran_maskesi"])
    beklenen = ham_skor_hesapla(baslik, clip_ara_oznitelikleri(kodlayici, maskeli, ortalama,
                                                               sapma, 2, grup)["orta"])
    assert np.allclose(model.kareleri_skorla(kareler, "kare"), beklenen)
    son_cikti = ham_skor_hesapla(baslik, clip_oznitelikleri(kodlayici, maskeli, ortalama, sapma, 2))
    assert not np.allclose(beklenen, son_cikti)
