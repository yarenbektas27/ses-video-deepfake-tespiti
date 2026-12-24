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


# Kaydı yükler; ayarlara göre sessizliği kırpar ve normalize eder. Uzunluk henüz sabitlenmez.
def yukle_kirp_normalize(ses_yolu, ayarlar):
    y = ses_yukle(ses_yolu, ayarlar["ornekleme_hizi"])
    if ayarlar["sessizlik_kirp"]:
        y = sessizlik_kirp(y, ayarlar["sessizlik_esigi_db"])
    if ayarlar["tepe_normalize"]:
        y = tepe_normalize(y)
    return y


# Bir ses dosyasına ayar dosyasındaki ön işleme adımlarını sırayla uygular:
# yükleme, sessizlik kırpma, normalizasyon ve sabit uzunluğa getirme.
def on_isle(ses_yolu, ayarlar, egitim_mi=False, uretec=None):
    y = yukle_kirp_normalize(ses_yolu, ayarlar)
    ornek_sayisi = int(ayarlar["kesit_suresi"] * ayarlar["ornekleme_hizi"])
    y = uzunluk_sabitle(y, ornek_sayisi, ayarlar["uzatma_yontemi"],
                        rastgele_kes=egitim_mi, uretec=uretec)
    return y.astype(np.float32)


# pencerelere_bol'un pencerelerinin başlangıçlarını (örnek) döndürür. Kayıt bir pencereden
# kısaysa tek pencere (0); son pencere kaydın sonuna hizalanır.
def pencere_baslangiclari(ornek_sayisi, pencere_uzunlugu, adim_uzunlugu):
    if ornek_sayisi <= pencere_uzunlugu:
        return [0]
    baslangiclar = list(range(0, ornek_sayisi - pencere_uzunlugu + 1, adim_uzunlugu))
    if baslangiclar[-1] + pencere_uzunlugu < ornek_sayisi:
        baslangiclar.append(ornek_sayisi - pencere_uzunlugu)
    return baslangiclar


# Kaydı, aralarında adım kadar kayma olan sabit uzunluklu pencerelere böler. Kayıt bir pencereden
# kısaysa uzatılmış tek pencere döner. Son pencere kaydın sonuna hizalanır, böylece kaydın
# sonundaki konuşma dışarıda kalmaz.
def pencerelere_bol(y, pencere_uzunlugu, adim_uzunlugu, uzatma_yontemi="tekrar"):
    if len(y) <= pencere_uzunlugu:
        return uzunluk_sabitle(y, pencere_uzunlugu, uzatma_yontemi)[np.newaxis, :]
    return np.stack([y[baslangic:baslangic + pencere_uzunlugu]
                     for baslangic in pencere_baslangiclari(len(y), pencere_uzunlugu,
                                                            adim_uzunlugu)])


# on_isle ile aynı adımlar; ama tek bir kesit yerine kaydın tamamını kapsayan pencereleri
# (pencere sayısı, kesit uzunluğu) boyutunda döndürür. Uzun kayıtların testinde kullanılır.
def on_isle_pencereli(ses_yolu, ayarlar, pencere_adimi_sn):
    y = yukle_kirp_normalize(ses_yolu, ayarlar)
    ornekleme_hizi = ayarlar["ornekleme_hizi"]
    pencereler = pencerelere_bol(y, int(ayarlar["kesit_suresi"] * ornekleme_hizi),
                                 int(pencere_adimi_sn * ornekleme_hizi), ayarlar["uzatma_yontemi"])
    return pencereler.astype(np.float32)


# Pencere başına hesaplanan değerleri (skor ya da temsil) kayıtlara göre ortalar. degerler'in ilk
# boyutu pencereler, kayıtların pencereleri art arda; pencere_sayilari: her kaydın kaç penceresi
# olduğu. Dönen dizi (kayıt sayısı, ...) boyutunda; float64 girdi float64 kalır (skorlar),
# float16 ve float32 girdi float32 olur (temsiller). Skorları float32'de ortalamak, eşit skoru
# çok olan modellerde (Random Forest) EER'i yüzde birkaç yüzdelik değiştirdi (3B.8).
def pencere_ortalamasi(degerler, pencere_sayilari):
    degerler = np.asarray(degerler)
    veri_tipi = np.result_type(degerler.dtype, np.float32)
    # Bölen de aynı tipte; tam sayıya bölmek float32'yi float64'e çıkarıyor.
    pencere_sayilari = np.asarray(pencere_sayilari, dtype=veri_tipi)
    baslangiclar = np.concatenate([[0], np.cumsum(pencere_sayilari)[:-1]]).astype(int)
    toplamlar = np.add.reduceat(degerler.astype(veri_tipi), baslangiclar, axis=0)
    return toplamlar / pencere_sayilari.reshape(-1, *([1] * (toplamlar.ndim - 1)))
