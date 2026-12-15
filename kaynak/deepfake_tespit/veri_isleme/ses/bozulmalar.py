"""Eğitim kayıtlarına gerçek dünya koşullarını taklit eden gürültü, yankı ve bant sınırı ekler."""

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from deepfake_tespit.veri_isleme.ses.on_isleme import tepe_normalize


# Kayda, sinyal gücünün gürültü gücüne oranı snr_db olacak şekilde beyaz gürültü ekler.
# Röportaj ve kalabalık ortam kayıtlarındaki arka plan gürültüsünü taklit eder.
def gurultu_ekle(y, snr_db, uretec):
    sinyal_gucu = np.mean(y ** 2)
    if sinyal_gucu == 0:
        return y
    gurultu_gucu = sinyal_gucu / (10 ** (snr_db / 10))
    gurultu = uretec.standard_normal(len(y)).astype(np.float32) * np.sqrt(gurultu_gucu)
    return y + gurultu


# Kesim frekansının üstünü süzen alçak geçiren filtre. Telefon, düşük kaliteli mikrofon ve
# sıkıştırılmış internet videolarında yüksek frekansların kaybolmasını taklit eder.
def bant_sinirla(y, kesim_hz, ornekleme_hizi):
    filtre = butter(8, kesim_hz, btype="low", fs=ornekleme_hizi, output="sos")
    return sosfilt(filtre, y).astype(np.float32)


# Üstel olarak sönen gürültüden yapay bir oda yanıtı üretip kayda uygular. Yankı süresi, sesin
# 60 dB azalması için geçen süredir; salon ve odalarda konuşmayı taklit eder.
def yanki_ekle(y, yanki_suresi_sn, ornekleme_hizi, uretec):
    uzunluk = int(yanki_suresi_sn * ornekleme_hizi)
    zaman = np.arange(uzunluk) / ornekleme_hizi
    # 60 dB sönüm = genliğin 1000'de birine inmesi; ln(1000) ≈ 6.9.
    zarf = np.exp(-6.9 * zaman / yanki_suresi_sn)
    oda_yaniti = uretec.standard_normal(uzunluk) * zarf
    oda_yaniti[0] = 1.0
    return fftconvolve(y, oda_yaniti)[:len(y)].astype(np.float32)


# Her bozulmayı ayar dosyasındaki olasılıkla, parametresini verilen aralıktan rastgele seçerek
# uygular ve sonunda yeniden normalize eder. Gerçek ve sahte kayıtlara aynı şekilde uygulanır;
# böylece bozulmanın kendisi sınıf hakkında ipucu vermez.
def rastgele_boz(y, ornekleme_hizi, ayarlar, uretec):
    if uretec.random() < ayarlar["olasilik"]:
        y = yanki_ekle(y, uretec.uniform(*ayarlar["yanki_suresi_araligi"]), ornekleme_hizi,
                       uretec)
    if uretec.random() < ayarlar["olasilik"]:
        y = bant_sinirla(y, uretec.uniform(*ayarlar["kesim_frekansi_araligi"]), ornekleme_hizi)
    if uretec.random() < ayarlar["olasilik"]:
        y = gurultu_ekle(y, uretec.uniform(*ayarlar["snr_araligi"]), uretec)
    return tepe_normalize(y).astype(np.float32)
