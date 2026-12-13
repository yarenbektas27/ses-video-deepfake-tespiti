"""Ham ses kayıtlarını modellere girmeden önce aynı biçime getiren ön işleme adımlarını içerir."""

import librosa
import numpy as np

# Varsayılan değerler; deneylerde kullanılan değerler ayarlar/ses_veri.yaml dosyasından gelir.
ORNEKLEME_HIZI = 16000
SESSIZLIK_ESIGI_DB = 40
UZATMA_YONTEMLERI = ("tekrar", "sifir")

# librosa'nın varsayılan penceresi (2048 örnek) 16 kHz'de 128 ms ediyor ve kırpma kenarlarını kaba
# bırakıyor. 512 örneklik pencere (32 ms) ve 128 örneklik adım (8 ms) konuşma için daha hassas.
KIRPMA_PENCERESI = 512
KIRPMA_ADIMI = 128


# Ses dosyasını verilen örnekleme hızında, tek kanal (mono) ve float32 olarak yükler.
def ses_yukle(ses_yolu, ornekleme_hizi=ORNEKLEME_HIZI):
    y, _ = librosa.load(ses_yolu, sr=ornekleme_hizi, mono=True)
    return y.astype(np.float32)


# Sinyali, mutlak değerce en yüksek örneği 1 olacak şekilde ölçekler.
# Tamamen sessiz bir kayıtta sıfıra bölmemek için sinyali olduğu gibi döndürür.
def tepe_normalize(y):
    tepe = np.max(np.abs(y)) if len(y) > 0 else 0.0
    if tepe == 0:
        return y.copy()
    return (y / tepe).astype(np.float32)


# Kaydın başındaki ve sonundaki sessizliği kırpar.
# Tamamen sessiz bir kayıtta kırpılacak konuşma olmadığı için kaydı olduğu gibi döndürür.
def sessizlik_kirp(y, esik_db=SESSIZLIK_ESIGI_DB):
    if len(y) == 0 or np.max(np.abs(y)) == 0:
        return y.copy()

    kirpilmis, _ = librosa.effects.trim(y, top_db=esik_db, frame_length=KIRPMA_PENCERESI,
                                        hop_length=KIRPMA_ADIMI)
    if len(kirpilmis) == 0:
        return y.copy()
    return kirpilmis


# Kaydı tam olarak ornek_sayisi uzunluğuna getirir.
# Kısa kayıt tekrar edilerek ya da sonuna sıfır eklenerek uzatılır; uzun kayıt eğitimde rastgele
# bir noktadan, testte baştan kesilir.
def uzunluk_sabitle(y, ornek_sayisi, uzatma_yontemi="tekrar", rastgele_kes=False, uretec=None):
    if uzatma_yontemi not in UZATMA_YONTEMLERI:
        raise ValueError("Bilinmeyen uzatma yöntemi: " + str(uzatma_yontemi)
                         + ". Geçerli değerler: " + str(UZATMA_YONTEMLERI))

    if len(y) == 0:
        return np.zeros(ornek_sayisi, dtype=np.float32)

    if len(y) >= ornek_sayisi:
        baslangic = 0
        if rastgele_kes:
            uretec = uretec if uretec is not None else np.random.default_rng()
            baslangic = int(uretec.integers(0, len(y) - ornek_sayisi + 1))
        return y[baslangic:baslangic + ornek_sayisi]

    if uzatma_yontemi == "tekrar":
        tekrar_sayisi = ornek_sayisi // len(y) + 1
        return np.tile(y, tekrar_sayisi)[:ornek_sayisi]
    return np.pad(y, (0, ornek_sayisi - len(y)))


# Bir ses dosyasına ayar dosyasındaki ön işleme adımlarını sırayla uygular:
# yükleme, sessizlik kırpma, normalizasyon ve sabit uzunluğa getirme.
def on_isle(ses_yolu, ayarlar, egitim_mi=False, uretec=None):
    ornekleme_hizi = ayarlar["ornekleme_hizi"]
    y = ses_yukle(ses_yolu, ornekleme_hizi)

    if ayarlar["sessizlik_kirp"]:
        y = sessizlik_kirp(y, ayarlar["sessizlik_esigi_db"])

    if ayarlar["tepe_normalize"]:
        y = tepe_normalize(y)

    ornek_sayisi = int(ayarlar["kesit_suresi"] * ornekleme_hizi)
    y = uzunluk_sabitle(y, ornek_sayisi, ayarlar["uzatma_yontemi"],
                        rastgele_kes=egitim_mi, uretec=uretec)
    return y.astype(np.float32)
