"""Son video sistemini test kümelerinde ölçer (Faz 6).

Sistem ve eşik val'de seçildi ve raporlar/metrikler/video_esik.yaml'a yazıldı (PLAN.md 5.5c);
burada hiçbir şey seçilmez ve değiştirilmez. Test kümeleri: Celeb-DF'in resmi test listesi,
GenVideo'nun eğitimde görülmeyen üreticileri (SEINE, ZeroScope) ve kendi gerçek dünya kümemiz.

Test kümeleri bir kez kullanılır. Her veri setinin skorları ilk ölçümde
video_test_skorlari_<veri seti>.csv'ye yazılır; script yeniden çalıştırılırsa model çalışmaz,
raporlar bu skorlardan yeniden üretilir. Skorları yeniden hesaplamak için --yeniden gerekir; bu
bir protokol ihlalidir ve raporda belirtilmeli. Gerçek dünya kümesi yalnızca kapatıldıktan sonra
ölçülür (gercek_dunya_kontrol.py --kapat); tablo kapanıştan sonra değişmişse script durur.

Raporlar raporlar/metrikler/ altında:
- video_test_ozet.csv: veri seti başına EER ve AUC; son sistem için eşikte yanlış alarm,
  yakalanan ve dengeli hata. Ablasyon için yalnız kare dalı ve yalnız yüz dalı (yüzü olan
  videolarda) da ölçülür; dalların val'de seçilmiş eşiği olmadığından onlarda yalnızca EER ve
  AUC var.
- video_test_gruplar.csv: alt gruplarda (Celeb-DF alt kümeleri, GenVideo üreticileri, gerçek
  dünyada sahte türü, üretici, içerik, platform, filigran; her veri setinde yüz var/yok) video
  sayıları, eşikte "sahte" denilen pay, EER ve AUC. Tek sınıflı grup veri setinin öteki
  sınıfıyla karşılaştırılır (metrikler.grup_metrikleri).
- video_test_en_emin_yanlislar.csv: her veri setinde eşikte yanlış karar verilen videolardan en
  emin olunanlar: en yüksek skorlu yanlış alarmlar ve en düşük skorlu kaçırılan sahteler (tek
  tek incelenmek için).

--deneme: test yerine val bölümünde aynı hesabı yapar, çıktıların adına "_deneme" eklenir. Script
test kümelerine dokunulmadan böyle denenir. Öğrenilen birleştirici val'in tamamıyla eğitildiği
için denemedeki son sistem sonuçları iyimser; video_esik_sec.py'nin çapraz doğrulamalı
sonuçlarının yerine geçmez. Gerçek dünya kümesinin val'i olmadığı için denemede atlanır.

Kullanım (proje kökünden):
    python araclar/video_test_degerlendir.py --deneme       (val'de deneme)
    python araclar/video_test_degerlendir.py                (son ölçüm, bir kez)
    python araclar/video_test_degerlendir.py --veri-setleri gercek_dunya
"""

import argparse

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from deepfake_tespit.ayar import (
    ARA_VERI_KLASORU,
    BOLUM_KLASORU,
    ETIKET_GERCEK,
    ETIKET_SAHTE,
    MODEL_KLASORU,
    ayar_yukle,
)
from deepfake_tespit.degerlendirme.esik import hata_oranlari
from deepfake_tespit.degerlendirme.kayit import METRIK_KLASORU
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla, grup_metrikleri
from deepfake_tespit.degerlendirme.video_sistemi import (
    CLIP_KLASORU,
    baslik_yukle,
    dal_skorlari,
    son_skorlar,
)
from deepfake_tespit.veri_isleme.video.gercek_dunya import (
    TABLO_YOLU,
    VERI_SETI,
    kapanisi_sart_kos,
    tablo_oku,
)

VERI_SETLERI = ["celebdf_v2", "genvideo", VERI_SETI]
TABLO_KLASORU = ARA_VERI_KLASORU / "video"
SKOR_OLCEGI = "logit"
# Sistemi tanımlayan ayarlar: video_esik.yaml ve video_clip.yaml'da aynı olmalı.
SISTEM_ANAHTARLARI = ["yuz_basligi", "kare_basligi", "kare_yontemi", "dal_yontemi"]
# Her veri setinde ayrı ayrı bakılan alt gruplar.
GRUP_OZELLIKLERI = {
    "celebdf_v2": ["alt_kume", "yuz_var"],
    "genvideo": ["alt_kume", "yuz_var"],
    VERI_SETI: ["sahte_turu", "uretici", "icerik", "platform", "filigran_var", "yuz_var"],
}
# Gerçek dünya tablosundan skorlara eklenen sütunlar.
GERCEK_DUNYA_SUTUNLARI = ["dosya_id", "sahte_turu", "uretici", "icerik", "platform", "filigran"]
# Her veri setinde listelenen en emin yanlış sayısı (yanlış alarm ve kaçırılan, ayrı ayrı).
YANLIS_SAYISI = 10


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Son video sistemini test kümelerinde "
                                                      "ölçer.")
    ayristirici.add_argument("--deneme", action="store_true",
                             help="Test yerine val bölümünde dener; çıktılar _deneme ekli.")
    ayristirici.add_argument("--yeniden", action="store_true",
                             help="Kayıtlı test skorlarını yeniden hesaplar (protokol ihlali).")
    ayristirici.add_argument("--veri-setleri", nargs="+", choices=VERI_SETLERI,
                             default=VERI_SETLERI,
                             help="Ölçülecek veri setleri; verilmezse üçü de.")
    return ayristirici.parse_args()


# Val'de seçilmiş sistemi ve eşiği okur. Ayar dosyasındaki sistem eşiğin seçildiği sistemden
# farklıysa durur: eşik o sistem için seçilmemiştir.
def sistemi_oku():
    yol = METRIK_KLASORU / "video_esik.yaml"
    if not yol.exists():
        raise FileNotFoundError(str(yol) + " yok; önce araclar/video_esik_sec.py çalıştırılmalı.")
    with open(yol, encoding="utf-8") as dosya:
        sistem = yaml.safe_load(dosya)
    if sistem.get("skor_olcegi") != SKOR_OLCEGI:
        raise ValueError(str(yol) + " logit eşiğiyle yazılmamış; video_esik_sec.py yeniden "
                         "çalıştırılmalı.")
    birlestirme = ayar_yukle("video_clip.yaml")["birlestirme"]
    farkli = [anahtar for anahtar in SISTEM_ANAHTARLARI
              if birlestirme[anahtar] != sistem[anahtar]]
    if farkli:
        raise ValueError("video_clip.yaml'daki sistem eşiğin seçildiği sistemden farklı ("
                         + ", ".join(farkli) + "); önce video_birlestir.py ve "
                         "video_esik_sec.py yeniden çalıştırılmalı.")
    sistem["en_yuksek_sayisi"] = birlestirme["en_yuksek_sayisi"]
    # Kayıtlı skorların hangi sistemden ve hangi eşikle geldiğini tanımak için.
    sistem["tanim"] = " + ".join(str(sistem[anahtar]) for anahtar in SISTEM_ANAHTARLARI)
    sistem["ad"] = sistem["tanim"] + " | eşik " + str(round(sistem["esik"], 6))
    return sistem


# Veri setinin bölümündeki video sayısını döndürür (şeridi çıkarılamayan videolar dahil).
def tablodaki_video_sayisi(veri_seti, bolum):
    if veri_seti == VERI_SETI:
        return len(pd.read_csv(TABLO_KLASORU / (VERI_SETI + "_tablo.csv")))
    bolumler = pd.read_csv(BOLUM_KLASORU / "video_bolumleri.csv")
    return int(((bolumler["veri_seti"] == veri_seti) & (bolumler["bolum"] == bolum)).sum())


# Bir veri setinin videolarını sistemden geçirir: iki dalın skoru ve son skor (logit).
def skorlari_hesapla(sistem, veri_seti, bolum):
    birlestirici = None
    if sistem["birlestirici"]:
        birlestirici = joblib.load(MODEL_KLASORU / sistem["birlestirici"])
    tablo = dal_skorlari(baslik_yukle(sistem["yuz_basligi"]), baslik_yukle(sistem["kare_basligi"]),
                         [veri_seti], bolum, sistem["kare_yontemi"], sistem["en_yuksek_sayisi"])
    tablo["skor"] = son_skorlar(tablo, sistem["dal_yontemi"], birlestirici)
    tablo["sistem"] = sistem["ad"]
    return tablo


# Veri setinin skorlarını döndürür. Kayıtlı skorlar varsa onları okur (model çalışmaz); yoksa ya
# da --yeniden verildiyse hesaplayıp kaydeder. Kayıtlı skorlar başka bir sistemdense durur.
# Gerçek dünya kümesinde tablo kapanıştaki hâliyle aynı olmalı; raporun grupları da bu tablodan.
def skorlari_al(sistem, veri_seti, secenekler):
    if veri_seti == VERI_SETI:
        kapanisi_sart_kos()
    bolum = "val" if secenekler.deneme else "test"
    yol = METRIK_KLASORU / ("video_test_skorlari_" + veri_seti
                            + ("_deneme" if secenekler.deneme else "") + ".csv")
    if yol.exists() and not secenekler.yeniden:
        tablo = pd.read_csv(yol, dtype={"dosya_id": str})
        if set(tablo["sistem"]) != {sistem["ad"]}:
            raise ValueError(str(yol) + " başka bir sistemle hesaplanmış: "
                             + ", ".join(sorted(set(tablo["sistem"]))) + ".")
        print(veri_seti, "| kayıtlı skorlar okundu (model çalıştırılmadı):", yol.name)
        return tablo
    if yol.exists() and not secenekler.deneme:
        print("UYARI:", veri_seti, "test skorları yeniden hesaplanıyor (--yeniden). Raporda "
              "belirtilmeli.")
    if veri_seti == VERI_SETI:
        kare_yolu = CLIP_KLASORU / "kare" / (VERI_SETI + "_test_X.npy")
        if not kare_yolu.exists():
            raise FileNotFoundError(str(kare_yolu) + " yok; önce kare_cikar.py, yuz_cikar.py ve "
                                    "clip_oznitelik_cikar.py --veri-seti gercek_dunya "
                                    "--test-kumeleri çalıştırılmalı.")
    tablo = skorlari_hesapla(sistem, veri_seti, bolum)
    tablodaki = tablodaki_video_sayisi(veri_seti, bolum)
    print(veri_seti, "|", bolum, "| tabloda", tablodaki, "video, skorlanan", len(tablo))
    if len(tablo) < tablodaki:
        print("    UYARI:", tablodaki - len(tablo), "videonun kare şeridi yok, ölçüme girmedi.")
    tablo.to_csv(yol, index=False)
    return tablo


# Gruplamada kullanılan sütunları ekler: yüz var/yok; gerçek dünyada tablodaki içerik, platform,
# filigran ve üretici bilgileri.
def ozellikleri_ekle(tablo, veri_seti):
    tablo = tablo.assign(yuz_var=tablo["yuz"].notna().map({True: "var", False: "yok"}))
    if veri_seti != VERI_SETI:
        return tablo
    bilgiler = tablo_oku(TABLO_YOLU)[GERCEK_DUNYA_SUTUNLARI]
    bilgiler = bilgiler.assign(
        filigran_var=(bilgiler["filigran"] != "yok").map({True: "var", False: "yok"}),
        uretici=bilgiler["uretici"].replace("", "yok"))
    return tablo.merge(bilgiler.drop(columns="filigran"), on="dosya_id", how="left")


# Skorlarda EER ve AUC'yi döndürür; iki sınıf yoksa ikisi de NaN.
def eer_ve_auc(etiketler, skorlar):
    if len(np.unique(etiketler)) < 2:
        return float("nan"), float("nan")
    return eer_hesapla(etiketler, skorlar)[0], float(roc_auc_score(etiketler, skorlar))


# Veri setinin özet satırlarını döndürür: son sistem (eşikte oranlarla), yalnız kare ve yalnız
# yüz (yüzü olan videolarda).
def ozet_satirlari(tablo, veri_seti, esik):
    satirlar = []
    yuzlu = tablo[tablo["yuz"].notna()]
    for sistem, parca, skor_sutunu in [("son", tablo, "skor"), ("yalniz_kare", tablo, "kare"),
                                       ("yalniz_yuz", yuzlu, "yuz")]:
        etiketler = parca["etiket"].to_numpy()
        eer, auc = eer_ve_auc(etiketler, parca[skor_sutunu].to_numpy())
        satir = {"veri_seti": veri_seti, "sistem": sistem, "video": len(parca),
                 "gercek": int((etiketler == ETIKET_GERCEK).sum()),
                 "sahte": int((etiketler == ETIKET_SAHTE).sum()), "eer": eer, "auc": auc,
                 "yanlis_alarm": float("nan"), "yakalanan": float("nan"),
                 "dengeli_hata": float("nan")}
        if sistem == "son":
            yanlis_alarm, kacirilan = hata_oranlari(etiketler, parca["skor"], esik)
            satir.update({"yanlis_alarm": yanlis_alarm, "yakalanan": 1 - kacirilan,
                          "dengeli_hata": (yanlis_alarm + kacirilan) / 2})
        satirlar.append(satir)
    return satirlar


# Veri setinin alt gruplarındaki sonuçları döndürür: gerçek ve sahte sayısı, eşikte yanlış alarm
# ve yakalanan, EER ve AUC.
def grup_satirlari(tablo, veri_seti, esik):
    satirlar = []
    iki_sinif = tablo["etiket"].nunique() == 2
    for ozellik in GRUP_OZELLIKLERI[veri_seti]:
        metrikler = {}
        if iki_sinif:
            metrikler = {satir["grup"]: satir for satir in grup_metrikleri(
                tablo["etiket"], tablo["skor"], tablo[ozellik].astype(str))}
        for deger, parca in tablo.groupby(tablo[ozellik].astype(str)):
            yanlis_alarm, kacirilan = hata_oranlari(parca["etiket"], parca["skor"], esik)
            satirlar.append({
                "veri_seti": veri_seti, "ozellik": ozellik, "deger": deger,
                "gercek": int((parca["etiket"] == ETIKET_GERCEK).sum()),
                "sahte": int((parca["etiket"] == ETIKET_SAHTE).sum()),
                "yanlis_alarm": yanlis_alarm, "yakalanan": 1 - kacirilan,
                "eer": metrikler.get(deger, {}).get("eer", float("nan")),
                "auc": metrikler.get(deger, {}).get("auc", float("nan")),
            })
    return satirlar


# Eşikte yanlış karar verilen videolardan en emin olunanları döndürür: skoru en yüksek yanlış
# alarmlar ve skoru en düşük kaçırılan sahteler (her birinden en fazla sayi tane).
def en_emin_yanlislar(tablo, esik, sayi):
    gercekler = tablo[(tablo["etiket"] == ETIKET_GERCEK) & (tablo["skor"] > esik)]
    sahteler = tablo[(tablo["etiket"] == ETIKET_SAHTE) & (tablo["skor"] <= esik)]
    gercekler = gercekler.nlargest(sayi, "skor")
    sahteler = sahteler.nsmallest(sayi, "skor")
    sutunlar = [sutun for sutun in ["veri_seti", "dosya_id", "etiket", "alt_kume", "skor", "kare",
                                    "yuz", "icerik", "platform"] if sutun in tablo]
    return pd.concat([gercekler, sahteler])[sutunlar]


# Oran sütunlarını yüzdeye çevirip tabloyu yazdırır.
def yuzde_yazdir(tablo, oranlar):
    gosterilen = tablo.copy()
    for sutun in oranlar:
        gosterilen[sutun] = (100 * gosterilen[sutun]).round(2)
    gosterilen["auc"] = gosterilen["auc"].round(4)
    print(gosterilen.to_string(index=False))


# Skorları alır, raporları hesaplayıp kaydeder ve yazdırır.
def main():
    secenekler = secenekleri_oku()
    sistem = sistemi_oku()
    veri_setleri = list(secenekler.veri_setleri)
    if secenekler.deneme and VERI_SETI in veri_setleri:
        veri_setleri.remove(VERI_SETI)
        print("Deneme: gerçek dünya kümesinin val'i yok, atlanıyor.")
    ek = "_deneme" if secenekler.deneme else ""
    esik = sistem["esik"]
    print("Sistem:", sistem["tanim"], "| eşik (logit):", round(esik, 4), "| olasılık:",
          round(sistem["esik_olasilik"], 4), "| bölüm:", "val" if secenekler.deneme else "test")
    print()

    ozet, gruplar, yanlislar = [], [], []
    for veri_seti in veri_setleri:
        tablo = ozellikleri_ekle(skorlari_al(sistem, veri_seti, secenekler), veri_seti)
        ozet += ozet_satirlari(tablo, veri_seti, esik)
        gruplar += grup_satirlari(tablo, veri_seti, esik)
        yanlislar.append(en_emin_yanlislar(tablo, esik, YANLIS_SAYISI))
    ozet = pd.DataFrame(ozet)
    gruplar = pd.DataFrame(gruplar)
    yanlislar = pd.concat(yanlislar, ignore_index=True)
    ozet.to_csv(METRIK_KLASORU / ("video_test_ozet" + ek + ".csv"), index=False)
    gruplar.to_csv(METRIK_KLASORU / ("video_test_gruplar" + ek + ".csv"), index=False)
    yanlislar.to_csv(METRIK_KLASORU / ("video_test_en_emin_yanlislar" + ek + ".csv"), index=False)

    print()
    print("Özet (oranlar %):")
    yuzde_yazdir(ozet, ["eer", "yanlis_alarm", "yakalanan", "dengeli_hata"])
    print()
    print("Alt gruplar (oranlar %):")
    yuzde_yazdir(gruplar, ["yanlis_alarm", "yakalanan", "eer"])
    print()
    print("Kayıt:", METRIK_KLASORU, "| video_test_ozet" + ek + ".csv, video_test_gruplar" + ek
          + ".csv, video_test_en_emin_yanlislar" + ek + ".csv")


if __name__ == "__main__":
    main()
