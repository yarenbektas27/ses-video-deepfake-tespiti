"""Model skorlarından ROC eğrisi gibi değerlendirme grafiklerini çizip dosyaya kaydeder."""

import matplotlib

# Grafikler ekrana açılmadan doğrudan dosyaya yazılsın diye pencere gerektirmeyen arka uç.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from deepfake_tespit.ayar import ETIKET_SAHTE  # noqa: E402
from deepfake_tespit.degerlendirme.metrikler import eer_hesapla  # noqa: E402


# Birden fazla modelin ROC eğrisini aynı grafiğe çizer ve her eğrinin EER noktasını işaretler.
# egriler: (ad, etiketler, skorlar) üçlülerinden oluşan liste. İyi modellerin eğrileri sol üst
# köşeye yapıştığı için yatay eksen logaritmik; böylece düşük yanlış alarm bölgesi okunabiliyor.
def roc_egrileri_ciz(egriler, baslik, kayit_yolu):
    sekil, eksen = plt.subplots(figsize=(6, 6))
    en_dusuk_tespit = 1.0

    for ad, etiketler, skorlar in egriler:
        yanlis_alarm, dogru_tespit, _ = roc_curve(etiketler, skorlar, pos_label=ETIKET_SAHTE)
        eer, _ = eer_hesapla(etiketler, skorlar)
        cizgi = eksen.plot(yanlis_alarm, dogru_tespit,
                           label=ad + " (EER %" + str(round(100 * eer, 2)) + ")")
        # EER noktasında yanlış alarm oranı EER'ye, doğru tespit oranı 1 - EER'ye eşittir.
        eksen.plot(eer, 1 - eer, "o", color=cizgi[0].get_color())
        # Grafiğin solundaki (yanlış alarm 0.001) en düşük doğru tespit oranı, dikey eksenin
        # alt sınırını belirlemek için tutulur.
        en_dusuk_tespit = min(en_dusuk_tespit, np.interp(1e-3, yanlis_alarm, dogru_tespit))

    # Bu kesikli çizginin eğrilerle kesiştiği yerler EER noktalarıdır.
    yanlis_alarm_noktalari = np.logspace(-3, 0, 200)
    eksen.plot(yanlis_alarm_noktalari, 1 - yanlis_alarm_noktalari, "--", color="gray",
               linewidth=0.8, label="EER çizgisi")
    eksen.set_xlabel("Yanlış alarm oranı (gerçeğe sahte deme)")
    eksen.set_ylabel("Doğru tespit oranı (sahteyi yakalama)")
    eksen.set_title(baslik)
    eksen.set_xscale("log")
    eksen.set_xlim(1e-3, 1)
    # Dikey eksen 0'dan değil, eğrilerin göründüğü en alt onluk değerden başlar.
    eksen.set_ylim(np.floor(10 * en_dusuk_tespit) / 10, 1.005)
    eksen.grid(alpha=0.3)
    eksen.legend(loc="lower right", fontsize=8)

    kayit_yolu.parent.mkdir(parents=True, exist_ok=True)
    sekil.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    plt.close(sekil)
