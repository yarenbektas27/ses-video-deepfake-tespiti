"""Video sisteminin skor hesabını (dal skorları, birleştirici, son skor) doğrular.

Kullanım (proje kökünden):
    pytest
"""

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from deepfake_tespit.ayar import ETIKET_GERCEK, ETIKET_SAHTE
from deepfake_tespit.degerlendirme.birlestirme import (
    OGRENILEN,
    dallari_birlestir,
    ogrenilen_oznitelikler,
)
from deepfake_tespit.degerlendirme.video_sistemi import (
    SON_CIKTI_KLASORU,
    ara_grubu,
    birlestirici_skorlari,
    dal_skorlari,
    oznitelik_eki,
    oznitelik_klasoru,
    oznitelik_secenekleri,
    sistem_oku,
    son_skorlar,
)

TABLO = pd.DataFrame({"yuz": [2.0, np.nan, -1.0, 0.5], "kare": [1.0, 3.0, -2.0, -0.5],
                      "etiket": [ETIKET_SAHTE, ETIKET_SAHTE, ETIKET_GERCEK, ETIKET_GERCEK]})


# Sınıf sırası verilebilen, sabit kararlar döndüren sahte birleştirici (işaret çevirmeyi sınamak
# için).
class SabitBirlestirici:
    # Sınıf sırasını ve döndürülecek kararları saklar.
    def __init__(self, siniflar, kararlar):
        self.classes_ = np.array(siniflar)
        self.kararlar = np.array(kararlar)

    # Girdiden bağımsız olarak saklanan kararları döndürür.
    def decision_function(self, oznitelikler):
        return self.kararlar[:len(oznitelikler)]


# Etiketleri ilk boyutta ayrılan oyuncak öznitelikler üzerinde lojistik regresyon başlığı eğitir.
def oyuncak_baslik(uretec, boyut):
    oznitelikler = uretec.normal(size=(200, boyut))
    etiketler = np.where(oznitelikler[:, 0] > 0, ETIKET_SAHTE, ETIKET_GERCEK)
    return Pipeline([("olcekleyici", StandardScaler()),
                     ("model", LogisticRegression())]).fit(oznitelikler, etiketler)


# Bir kaynağın bir parçasını öznitelik dosyası ve bilgi tablosu olarak yazar.
def parca_yaz(klasor, on_ek, oznitelikler, dosya_kimlikleri):
    klasor.mkdir(parents=True, exist_ok=True)
    np.save(klasor / (on_ek + "_X.npy"), oznitelikler.astype(np.float16))
    pd.DataFrame({"dosya_id": dosya_kimlikleri, "etiket": ETIKET_GERCEK,
                  "alt_kume": "a"}).to_csv(klasor / (on_ek + "_bilgi.csv"), index=False)


def test_sabit_kurallar_dallari_birlestir_ile_ayni():
    for yontem in ["yalniz_kare", "en_yuksek", "ortalama"]:
        np.testing.assert_array_equal(son_skorlar(TABLO, yontem),
                                      dallari_birlestir(TABLO["yuz"], TABLO["kare"], yontem))


def test_ogrenilen_birlestirme_model_ister():
    with pytest.raises(ValueError):
        son_skorlar(TABLO, OGRENILEN)


def test_birlestirici_sahteyi_yukari_siralar_ve_float64_dondurur():
    model = LogisticRegression().fit(ogrenilen_oznitelikler(TABLO["yuz"], TABLO["kare"]),
                                     TABLO["etiket"])
    skorlar = son_skorlar(TABLO, OGRENILEN, model)
    assert skorlar.dtype == np.float64
    assert skorlar[:2].min() > skorlar[2:].max()


def test_sahte_birinci_siniftaysa_isaret_cevrilir():
    kararlar = [1.0, -2.0, 0.5, 3.0]
    np.testing.assert_array_equal(
        birlestirici_skorlari(SabitBirlestirici([ETIKET_GERCEK, ETIKET_SAHTE], kararlar), TABLO),
        kararlar)
    np.testing.assert_array_equal(
        birlestirici_skorlari(SabitBirlestirici([ETIKET_SAHTE, ETIKET_GERCEK], kararlar), TABLO),
        [-1.0, 2.0, -0.5, -3.0])


def test_dal_skorlari_yuzu_olmayan_videoya_nan_verir(tmp_path):
    uretec = np.random.default_rng(0)
    baslik = oyuncak_baslik(uretec, 8)
    kare_oznitelikleri = uretec.normal(size=(3, 4, 8))
    parca_yaz(tmp_path / "kare", "vs_val", kare_oznitelikleri, ["v1", "v2", "v3"])
    parca_yaz(tmp_path / "yuz", "vs_val", kare_oznitelikleri[[2, 0]], ["v3", "v1"])
    tablo = dal_skorlari(baslik, baslik, ["vs"], "val", "medyan", 4, tmp_path)
    assert list(tablo["dosya_id"]) == ["v1", "v2", "v3"]
    assert list(tablo["veri_seti"]) == ["vs"] * 3
    assert np.isnan(tablo.loc[1, "yuz"])
    np.testing.assert_allclose(tablo.loc[[0, 2], "yuz"], tablo.loc[[0, 2], "kare"])


def test_sistem_kaydi_okunur_ayarla_uyusmazsa_durur(tmp_path):
    birlestirme = {"yuz_basligi": "y", "kare_basligi": "k", "kare_yontemi": "medyan",
                   "dal_yontemi": OGRENILEN, "en_yuksek_sayisi": 4}
    yol = tmp_path / "video_esik.yaml"
    with pytest.raises(FileNotFoundError):
        sistem_oku(yol, birlestirme)
    kayit = {"yuz_basligi": "y", "kare_basligi": "k", "kare_yontemi": "medyan",
             "dal_yontemi": OGRENILEN, "esik": 0.684912, "skor_olcegi": "logit"}
    yol.write_text(yaml.safe_dump(kayit), encoding="utf-8")
    sistem = sistem_oku(yol, birlestirme)
    assert sistem["en_yuksek_sayisi"] == 4
    assert sistem["tanim"] == "y + k + medyan + " + OGRENILEN
    assert sistem["ad"].endswith("eşik 0.684912")
    with pytest.raises(ValueError, match="kare_basligi"):
        sistem_oku(yol, {**birlestirme, "kare_basligi": "baska"})
    yol.write_text(yaml.safe_dump({**kayit, "skor_olcegi": "olasilik"}), encoding="utf-8")
    with pytest.raises(ValueError, match="logit"):
        sistem_oku(yol, birlestirme)


def test_sistem_kaydinda_oznitelik_yoksa_son_cikti_sayilir_ve_uyusmazlik_yakalanir(tmp_path):
    birlestirme = {"yuz_basligi": "y", "kare_basligi": "k", "kare_yontemi": "medyan",
                   "dal_yontemi": OGRENILEN, "en_yuksek_sayisi": 4}
    yol = tmp_path / "video_esik.yaml"
    kayit = {"yuz_basligi": "y", "kare_basligi": "k", "kare_yontemi": "medyan",
             "dal_yontemi": OGRENILEN, "esik": 0.5, "skor_olcegi": "logit"}
    yol.write_text(yaml.safe_dump(kayit), encoding="utf-8")
    assert sistem_oku(yol, birlestirme)["oznitelik"] == SON_CIKTI_KLASORU
    with pytest.raises(ValueError, match="oznitelik"):
        sistem_oku(yol, {**birlestirme, "oznitelik": "clip_ara_orta"})
    yol.write_text(yaml.safe_dump({**kayit, "oznitelik": "clip_ara_orta"}), encoding="utf-8")
    sistem = sistem_oku(yol, {**birlestirme, "oznitelik": "clip_ara_orta"})
    assert sistem["tanim"] == "clip_ara_orta + y + k + medyan + " + OGRENILEN


def test_oznitelik_yardimcilari():
    gruplar = {"alt": [1, 4], "orta": [5, 8]}
    assert oznitelik_secenekleri(gruplar) == ["clip", "clip_ara_alt", "clip_ara_orta"]
    assert oznitelik_eki(SON_CIKTI_KLASORU) == ""
    assert oznitelik_eki("clip_ara_orta") == "_clip_ara_orta"
    assert oznitelik_klasoru("clip_ara_orta").name == "clip_ara_orta"
    assert ara_grubu(SON_CIKTI_KLASORU, gruplar) is None
    assert ara_grubu("clip_ara_orta", gruplar) == {"orta": [5, 8]}
    with pytest.raises(ValueError, match="Bilinmeyen öznitelik"):
        ara_grubu("clip_ara_ust", gruplar)
