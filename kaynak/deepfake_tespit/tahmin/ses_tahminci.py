"""Bir ses kaydını son ses sistemiyle değerlendirir (Faz 7 demosu).

Son ses sistemi XLS-R'ın orta katmanları (9–16) ve SVM (KARARLAR.md 21; PLAN.md 3B.8). Kayıt,
In-the-Wild ölçümündeki gibi işlenir: 16 kHz'e çevrilir, baştaki ve sondaki sessizlik kırpılır,
tepe değerine göre normalize edilir ve 4 saniyelik pencerelere 2 saniye adımla bölünür. Her
pencerenin XLS-R temsili çıkarılır; temsillerin ortalaması SVM'ye verilir ve karar bu tek skordan
çıkar. Eşik 0,5 (KARARLAR.md 21: SVM'nin skorları dengeli, geliştirme yarısında EER eşiği 0,53).

Pencerelerin tek tek skorları da hesaplanır, ama yalnızca gösterim içindir (hangi saniyeler daha
şüpheli). Pencere başlangıçları sessizlik kırpıldıktan sonraki sinyale göredir.

Videonun sesi PyAV ile çıkarılıp (16 kHz, tek kanal) aynı yoldan değerlendirilebilir
(videonun_sesini_cikar). Ölçümdeki ses dosyaları WAV (In-the-Wild) ve FLAC (ASVspoof) idi ve
librosa ile okunuyordu; bu biçimler aynı yoldan okunur. Öteki biçimler (telefon kayıtlarının m4a'sı,
mp3 vb.) önce PyAV ile 16 kHz WAV'a çevrilir; ffmpeg kurulu olmasa da çalışır, yeniden örnekleme
farklı bir kütüphaneyle yapıldığı için sonuç ölçülen hesaptan çok az farklı olabilir. Bu bir analiz
aracıdır; verdiği sayılar test sonuçlarının yerine geçmez.
"""

import tempfile
from pathlib import Path

import av
import joblib
import numpy as np
import soundfile
import torch

from deepfake_tespit.ayar import MODEL_KLASORU, ayar_yukle
from deepfake_tespit.mimariler.klasik import skor_hesapla
from deepfake_tespit.oznitelikler.ssl_oznitelik import temsil_cikar, xlsr_yukle
from deepfake_tespit.veri_isleme.ses.on_isleme import (
    pencere_baslangiclari,
    pencere_ortalamasi,
    pencerelere_bol,
    yukle_kirp_normalize,
)

# Son ses modeli ve temsilinin katman grubu (degerlendir.py'deki xlsr_orta_svm)
MODEL_DOSYASI = "ses_xlsr_orta_svm.joblib"
GRUP = "orta"
ESIK = 0.5
KARAR_SAHTE = "sahte"
KARAR_GERCEK = "gerçek"
# Ölçümdeki gibi doğrudan librosa ile okunan biçimler
DOGRUDAN_BICIMLER = (".wav", ".flac")


# Videonun ses akışını tek kanallı, ornekleme_hizi'nda bir WAV dosyasına yazar. Videoda ses yoksa
# False, varsa True döndürür.
def videonun_sesini_cikar(video_yolu, hedef_yolu, ornekleme_hizi):
    with av.open(str(video_yolu)) as kap:
        if not kap.streams.audio:
            return False
        donusturucu = av.AudioResampler(format="flt", layout="mono", rate=ornekleme_hizi)
        parcalar = []
        for kare in kap.decode(kap.streams.audio[0]):
            for cikti in donusturucu.resample(kare):
                parcalar.append(cikti.to_ndarray().reshape(-1))
        for cikti in donusturucu.resample(None):
            parcalar.append(cikti.to_ndarray().reshape(-1))
    if not parcalar:
        return False
    soundfile.write(str(hedef_yolu), np.concatenate(parcalar), ornekleme_hizi)
    return True


# Son ses sistemini çalıştıran tahminci. Modeller bir kez yüklenir, her kayıt için tahmin_et
# çağrılır. Bileşenler dışarıdan verilir (testler için); dosyalardan kurmak için yukle.
class SesTahminci:

    # on_isleme_ayarlari: ses_veri.yaml'ın on_isleme bölümü; xlsr: (özellik çıkarıcı, model);
    # katmanlar: temsilin katman grubu [ilk, son]; model: SVM.
    def __init__(self, on_isleme_ayarlari, pencere_adimi_sn, xlsr, katmanlar, model, batch,
                 esik=ESIK):
        self.on_isleme_ayarlari = on_isleme_ayarlari
        self.pencere_adimi_sn = pencere_adimi_sn
        self.ozellik_cikarici, self.xlsr = xlsr
        self.gruplar = {GRUP: katmanlar}
        self.model = model
        self.batch = batch
        self.esik = esik

    # Ayar dosyalarından ve modeller/ klasöründen tahminciyi kurar. cihaz verilmezse GPU varsa
    # GPU kullanılır. XLS-R yerelde yoksa Hugging Face'ten indirilir (~1,2 GB).
    @classmethod
    def yukle(cls, cihaz=None):
        xlsr_ayarlari = ayar_yukle("ses_xlsr.yaml")
        temsil_ayarlari = xlsr_ayarlari["temsil"]
        cihaz = torch.device(cihaz or ("cuda" if torch.cuda.is_available() else "cpu"))
        return cls(ayar_yukle("ses_veri.yaml")["on_isleme"], temsil_ayarlari["pencere_adimi_sn"],
                   xlsr_yukle(xlsr_ayarlari["model"]["ad"], cihaz),
                   temsil_ayarlari["katman_gruplari"][GRUP], joblib.load(MODEL_KLASORU
                                                                         / MODEL_DOSYASI),
                   temsil_ayarlari["batch"])

    # Bir ses dosyasını değerlendirir. Sonuç sözlüğü: süre (sessizlik kırpıldıktan sonra, sn),
    # pencere süresi ve başlangıçları (sn), pencere olasılıkları (yalnızca gösterim için), sahte
    # olasılığı, eşik ve karar.
    def tahmin_et(self, yol):
        ayarlar = self.on_isleme_ayarlari
        ornekleme_hizi = ayarlar["ornekleme_hizi"]
        pencere_uzunlugu = int(ayarlar["kesit_suresi"] * ornekleme_hizi)
        adim_uzunlugu = int(self.pencere_adimi_sn * ornekleme_hizi)
        sinyal = yukle_kirp_normalize(yol, ayarlar)
        if len(sinyal) == 0:
            raise ValueError("Kayıtta ses yok.")
        pencereler = pencerelere_bol(sinyal, pencere_uzunlugu, adim_uzunlugu,
                                     ayarlar["uzatma_yontemi"]).astype(np.float32)
        temsiller = temsil_cikar(self.xlsr, self.ozellik_cikarici, pencereler, ornekleme_hizi,
                                 self.gruplar, self.batch)
        # Temsil dosyalarındaki gibi: pencere ortalaması float32'de alınıp float16 saklanıyor.
        kayit_temsili = pencere_ortalamasi(temsiller, [len(temsiller)]).astype(np.float16)
        olasilik = float(skor_hesapla(self.model, kayit_temsili[:, 0].astype(np.float32))[0])
        pencere_olasiliklari = skor_hesapla(self.model, temsiller[:, 0].astype(np.float32))
        baslangiclar = pencere_baslangiclari(len(sinyal), pencere_uzunlugu, adim_uzunlugu)
        return {"sure_sn": len(sinyal) / ornekleme_hizi,
                "pencere_suresi_sn": ayarlar["kesit_suresi"],
                "pencere_baslangiclari": [baslangic / ornekleme_hizi for baslangic in baslangiclar],
                "pencere_olasiliklari": np.asarray(pencere_olasiliklari, dtype=np.float64),
                "olasilik": olasilik, "esik": self.esik,
                "karar": KARAR_SAHTE if olasilik > self.esik else KARAR_GERCEK}

    # Bir ses dosyasını biçimine göre değerlendirir: WAV ve FLAC doğrudan, ötekiler PyAV ile WAV'a
    # çevrilerek. Dosyada ses yoksa None döndürür.
    def dosyayi_degerlendir(self, yol):
        if Path(yol).suffix.lower() in DOGRUDAN_BICIMLER:
            return self.tahmin_et(yol)
        return self.videoyu_degerlendir(yol)

    # Videonun (ya da başka bir kapsayıcıdaki) sesini çıkarıp değerlendirir; ses yoksa None
    # döndürür.
    def videoyu_degerlendir(self, video_yolu):
        with tempfile.TemporaryDirectory() as klasor:
            ses_yolu = Path(klasor) / "ses.wav"
            if not videonun_sesini_cikar(video_yolu, ses_yolu,
                                         self.on_isleme_ayarlari["ornekleme_hizi"]):
                return None
            return self.tahmin_et(ses_yolu)
