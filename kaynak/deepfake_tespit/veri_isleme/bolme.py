"""Veri setlerini, aynı kişi iki tarafa düşmeyecek şekilde (sızıntısız) bölümlere ayırır."""

import numpy as np
import pandas as pd

from deepfake_tespit.ayar import BOLUM_KLASORU, ETIKET_GERCEK, TOHUM

TARAFLAR = ("gelistirme", "test")


# İki tarafın ne kadar dengesiz olduğunu tek sayıyla ölçer: kayıt payları arasındaki fark ile
# gerçek kayıt oranları arasındaki farkın toplamı. Küçük değer daha dengeli demek.
def dengesizlik(kayit_sayilari, gercek_sayilari, toplam_kayit):
    paylar = [sayi / toplam_kayit for sayi in kayit_sayilari]
    oranlar = [gercek / sayi if sayi else 0.0
               for gercek, sayi in zip(gercek_sayilari, kayit_sayilari)]
    return abs(paylar[0] - paylar[1]) + abs(oranlar[0] - oranlar[1])


# Konuşmacıları iki tarafa (geliştirme ve test) dağıtır. En kalabalık konuşmacıdan başlayarak her
# konuşmacı, dengesizliği en az artıracak tarafa eklenir. Aynı kişi iki tarafta olamaz.
# Döndürdüğü sözlük konuşmacı adını taraf adına eşler.
def konusmaci_bazli_bol(tablo, tohum=TOHUM):
    ozet = tablo.groupby("konusmaci").agg(
        kayit=("etiket", "size"),
        gercek=("etiket", lambda etiketler: int((etiketler == ETIKET_GERCEK).sum())),
    )
    # Eşit büyüklükteki konuşmacıların sırası tohuma göre karışsın, sonra büyükten küçüğe dizilsin.
    uretec = np.random.default_rng(tohum)
    ozet = ozet.iloc[uretec.permutation(len(ozet))].sort_values("kayit", ascending=False,
                                                                kind="stable")

    toplam_kayit = int(ozet["kayit"].sum())
    kayit_sayilari = [0, 0]
    gercek_sayilari = [0, 0]
    atamalar = {}
    for konusmaci, satir in ozet.iterrows():
        adaylar = []
        for taraf in (0, 1):
            deneme_kayit = list(kayit_sayilari)
            deneme_gercek = list(gercek_sayilari)
            deneme_kayit[taraf] += satir["kayit"]
            deneme_gercek[taraf] += satir["gercek"]
            adaylar.append(dengesizlik(deneme_kayit, deneme_gercek, toplam_kayit))
        secilen = int(np.argmin(adaylar))
        kayit_sayilari[secilen] += satir["kayit"]
        gercek_sayilari[secilen] += satir["gercek"]
        atamalar[konusmaci] = TARAFLAR[secilen]
    return atamalar


# In-the-Wild'ın bir yarısının listesinin (itw_bol.py'nin yazdığı) yolunu döndürür.
def itw_liste_yolu(taraf, bolum_klasoru=BOLUM_KLASORU):
    if taraf not in TARAFLAR:
        raise ValueError("Bilinmeyen taraf: " + str(taraf) + ". Seçenekler: " + str(TARAFLAR))
    return bolum_klasoru / ("in_the_wild_" + taraf + ".csv")


# In-the-Wild tablosundan yalnızca istenen yarının kayıtlarını seçer; satırların sırası korunur.
def itw_yarisi_sec(tablo, taraf, bolum_klasoru=BOLUM_KLASORU):
    liste_yolu = itw_liste_yolu(taraf, bolum_klasoru)
    if not liste_yolu.exists():
        raise FileNotFoundError("Bölme listesi bulunamadı: " + str(liste_yolu)
                                + ". Önce araclar/itw_bol.py çalıştırılmalı.")
    secilenler = set(pd.read_csv(liste_yolu)["dosya_id"])
    return tablo[tablo["dosya_id"].isin(secilenler)].reset_index(drop=True)
