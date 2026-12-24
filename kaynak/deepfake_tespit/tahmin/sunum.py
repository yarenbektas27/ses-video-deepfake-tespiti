"""Demoda gösterilecek metinleri, galerileri ve tabloları tahmincilerin sonuçlarından hazırlar
(Faz 7).

Arayüz (araclar/demo.py) yalnızca bu fonksiyonların çıktısını gösterir; böylece gösterilen her
şey arayüzden bağımsız test edilebilir. Sayılar Türkçe biçimde yazılır (ondalık virgül, yüzde
işareti başta).
"""

import pandas as pd

from deepfake_tespit.degerlendirme.isi_haritasi import haritayi_boya
from deepfake_tespit.tahmin.video_tahminci import en_supheli_kareler

# Olasılıkta eşiğe bu kadar yakın kararlar "eşiğe yakın" diye işaretlenir.
ESIGE_YAKINLIK = 0.1
UYARI = ("Bu bir analiz aracıdır; sistem hata yapabilir, özellikle eğitimde görmediği üretim "
         "yöntemlerinde. Sonuç tek başına bir videonun sahte ya da gerçek olduğunun kanıtı "
         "sayılmamalı.")
LOGIT_NOTU = ("Dal skorları logit: pozitif değer sahte yönünde, negatif değer gerçek yönünde. "
              "Dalların ayrı eşiği yok; karar iki dalın birleştirilmiş skorundan verilir.")


# Bir sayıyı Türkçe ondalık virgülle yazar.
def sayi_yaz(deger, basamak=2):
    return str(round(float(deger), basamak)).replace(".", ",")


# Bir olasılığı Türkçe yüzde biçiminde yazar (ör. %85,3).
def yuzde_yaz(olasilik):
    return "%" + sayi_yaz(100 * olasilik, 1)


# Kararı, sahte olasılığını ve eşiği tek satırda yazar; olasılık eşiğe yakınsa bunu belirtir.
def karar_metni(karar, olasilik, esik_olasilik):
    metin = ("**" + karar.capitalize() + "** (sahte olasılığı " + yuzde_yaz(olasilik)
             + ", eşik " + yuzde_yaz(esik_olasilik) + ")")
    if abs(olasilik - esik_olasilik) < ESIGE_YAKINLIK:
        metin += ". Olasılık eşiğe yakın; bu karara güvenilmemeli."
    return metin


# Video tahmincisinin sonucunu Markdown olarak özetler.
def video_ozeti(sonuc):
    bilgi = sonuc["video_bilgisi"]
    baslangic, bitis = sonuc["pencere"]
    kare_sayisi = len(sonuc["zamanlar"])
    satirlar = ["### Karar: " + karar_metni(sonuc["karar"], sonuc["olasilik"],
                                            sonuc["esik_olasilik"]),
                "",
                "- Değerlendirilen pencere: " + sayi_yaz(baslangic, 1) + "–" + sayi_yaz(bitis, 1)
                + " sn (" + str(kare_sayisi) + " kare)",
                "- Tam kare dalının skoru: " + sayi_yaz(sonuc["kare_skoru"])]
    if sonuc["yuz_skoru"] is None:
        satirlar.append("- Yüz dalı: yeterli yüz bulunamadı (" + str(sonuc["yuzlu_kare"]) + "/"
                        + str(kare_sayisi) + " karede yüz var); karar yalnızca tam kareden")
    else:
        satirlar.append("- Yüz dalının skoru: " + sayi_yaz(sonuc["yuz_skoru"]) + " ("
                        + str(sonuc["yuzlu_kare"]) + "/" + str(kare_sayisi)
                        + " karede yüz bulundu)")
    satirlar += ["- Video: " + str(bilgi["genislik"]) + "x" + str(bilgi["yukseklik"]) + ", "
                 + sayi_yaz(bilgi["kare_hizi"], 1) + " kare/sn, " + sayi_yaz(bilgi["sure_sn"], 1)
                 + " sn, " + str(bilgi["kodek"]),
                 "", LOGIT_NOTU, "", "*" + UYARI + "*"]
    return "\n".join(satirlar)


# Bir dalın en şüpheli karelerini ve ısı haritalarını galeri öğeleri (görüntü, açıklama) olarak
# döndürür; dalda kare yoksa boş liste. Açıklamalar kısa tutulur (galeri dalın adını
# gösteriyor). harita_ayarlari: demo.yaml'ın isi_haritasi bölümü.
def galeri_ogeleri(tahminci, sonuc, kaynak, harita_ayarlari, sayi):
    kareler = sonuc[kaynak + "_kareleri"]
    if kareler is None:
        return []
    ogeler = []
    for sira in en_supheli_kareler(sonuc[kaynak + "_kare_skorlari"], sayi):
        harita, skor = tahminci.isi_haritasi(kareler[sira], kaynak, harita_ayarlari["pencere"],
                                             harita_ayarlari["adim"], harita_ayarlari["batch"])
        etiket = (str(sira + 1) + ". kare, " + sayi_yaz(sonuc["zamanlar"][sira], 1)
                  + " sn, skor " + sayi_yaz(skor))
        ogeler.append((kareler[sira], etiket))
        ogeler.append((haritayi_boya(kareler[sira], harita),
                       "Harita, en büyük etki " + sayi_yaz(abs(harita).max())))
    return ogeler


# Ses tahmincisinin sonucunu Markdown olarak özetler; sonuc None ise (videoda ses yok) bunu yazar.
def ses_ozeti(sonuc, baslik="Ses"):
    if sonuc is None:
        return "### " + baslik + ": videoda ses yok"
    en_yuksek = int(sonuc["pencere_olasiliklari"].argmax())
    baslangic = sonuc["pencere_baslangiclari"][en_yuksek]
    return "\n".join([
        "### " + baslik + ": " + karar_metni(sonuc["karar"], sonuc["olasilik"], sonuc["esik"]),
        "",
        "- Süre (sessizlik kırpıldıktan sonra): " + sayi_yaz(sonuc["sure_sn"], 1) + " sn, "
        + str(len(sonuc["pencere_baslangiclari"])) + " pencere",
        "- En şüpheli pencere: " + sayi_yaz(baslangic, 1) + "–"
        + sayi_yaz(min(baslangic + sonuc["pencere_suresi_sn"], sonuc["sure_sn"]), 1)
        + " sn (sahte olasılığı "
        + yuzde_yaz(sonuc["pencere_olasiliklari"][en_yuksek]) + ")",
        "",
        "Karar, pencerelerin ortalama temsilinden verilir; pencere olasılıkları yalnızca hangi "
        "kısmın daha şüpheli olduğunu göstermek için.",
        "", "*" + UYARI + "*"])


# Ses sonucunun pencerelerini tablo olarak döndürür (başlangıç, bitiş, sahte olasılığı).
def pencere_tablosu(sonuc):
    if sonuc is None:
        return pd.DataFrame(columns=["Başlangıç (sn)", "Bitiş (sn)", "Sahte olasılığı (%)"])
    baslangiclar = sonuc["pencere_baslangiclari"]
    bitisler = [min(baslangic + sonuc["pencere_suresi_sn"], sonuc["sure_sn"])
                for baslangic in baslangiclar]
    return pd.DataFrame({"Başlangıç (sn)": [round(deger, 1) for deger in baslangiclar],
                         "Bitiş (sn)": [round(deger, 1) for deger in bitisler],
                         "Sahte olasılığı (%)": [round(100 * float(deger), 1)
                                                 for deger in sonuc["pencere_olasiliklari"]]})
