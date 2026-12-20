"""Gerçek yüz kırpıntılarından Self-Blended Images (SBI) ile sahte örnek üretir (PLAN.md 5.3).

Shiohara ve Yamasaki (2022): yüz değiştirme yazılımları farklıdır, ama hepsi bir yüzü başka bir
görüntüye yapıştırır ve yapıştırılan bölgenin kenarında renk, keskinlik ve konum uyuşmazlıkları
bırakır. SBI bu izi yazılımdan bağımsız üretir: gerçek bir yüzün kopyası hafifçe bozulur (renk,
parlaklık, keskinlik, küçük ölçek ve kayma) ve yumuşak bir maskeyle yüzün kendisinin üzerine
harmanlanır. Model belirli bir yazılımın izini değil, "harmanlama sınırını" öğrensin diye.

Uyarlama: Asıl yöntem 81 yüz noktasından maske çıkarıyor. Bizde yalnızca yüz kırpıntıları var;
yüz kutusu kırpıntının ortasında ve kırpıntı kutunun 1,3 katı (video_veri.yaml, yuzler), bu
yüzden maske ortadaki bir elips: konumu, boyutu ve açısı rastgele. Bir videonun 16 karesine aynı
parametreler uygulanır; yüz değiştirme de bütün videoda aynı şekilde yapılır.
"""

import zlib

import cv2
import numpy as np

from deepfake_tespit.ayar import TOHUM

# SBI üreteçlerini bozulma üreteçlerinden ayırmak için akış numarası.
SBI_AKISI = 5
# Kaynağa uygulanan frekans değişikliği seçenekleri (asıl yöntemdeki küçültme ya da keskinleştirme).
FREKANS_SECENEKLERI = ("yok", "kucultme", "keskinlestirme")


# Videoya ve kopya numarasına özgü, her çalıştırmada aynı SBI üretecini döndürür.
def sbi_ureteci(dosya_id, kopya):
    return np.random.default_rng([TOHUM, SBI_AKISI, kopya, zlib.crc32(dosya_id.encode("utf-8"))])


# Bir videonun SBI parametrelerini seçer; konum ve boyutlar kare kenarının oranı olarak verilir.
def sbi_parametreleri(uretec, ayarlar):
    return {
        "renk_kaymasi": uretec.uniform(-1, 1, 3) * ayarlar["renk_kaymasi"],
        "parlaklik": float(uretec.uniform(-1, 1) * ayarlar["parlaklik"]),
        "kontrast": float(1 + uretec.uniform(-1, 1) * ayarlar["kontrast"]),
        "frekans": FREKANS_SECENEKLERI[int(uretec.integers(len(FREKANS_SECENEKLERI)))],
        "kucultme_orani": float(uretec.uniform(*ayarlar["kucultme_araligi"])),
        "keskinlik": float(uretec.uniform(*ayarlar["keskinlik_araligi"])),
        "olcek": float(1 + uretec.uniform(-1, 1) * ayarlar["olcek"]),
        "kayma": uretec.uniform(-1, 1, 2) * ayarlar["kayma"],
        "merkez_kaymasi": uretec.uniform(-1, 1, 2) * ayarlar["merkez_kaymasi"],
        "yari_eksenler": np.array([uretec.uniform(*ayarlar["yatay_yari_eksen"]),
                                   uretec.uniform(*ayarlar["dikey_yari_eksen"])]),
        "aci": float(uretec.uniform(-1, 1) * ayarlar["aci"]),
        "maske_bulanikligi": float(uretec.uniform(*ayarlar["maske_bulanikligi"])),
        "oran": float(uretec.choice(ayarlar["harmanlama_oranlari"])),
    }


# Harmanlama maskesini (boyut x boyut, 0–1 arası float32) çizer: dolu bir elips, kenarı Gauss
# bulanıklığıyla yumuşatılır ve harmanlama oranıyla çarpılır.
def harmanlama_maskesi(boyut, parametreler):
    maske = np.zeros((boyut, boyut), dtype=np.float32)
    merkez = (np.array([0.5, 0.5]) + parametreler["merkez_kaymasi"]) * boyut
    eksenler = parametreler["yari_eksenler"] * boyut
    cv2.ellipse(maske, (int(round(merkez[0])), int(round(merkez[1]))),
                (int(round(eksenler[0])), int(round(eksenler[1]))), parametreler["aci"], 0, 360,
                1.0, thickness=-1)
    maske = cv2.GaussianBlur(maske, (0, 0), parametreler["maske_bulanikligi"] * boyut)
    return np.clip(maske / max(float(maske.max()), 1e-6), 0, 1) * parametreler["oran"]


# Harmanlanacak kaynak kareyi üretir: renk ve parlaklık değişikliği, küçültme ya da
# keskinleştirme, küçük ölçek ve kayma.
def kaynagi_hazirla(kare, parametreler):
    boyut = kare.shape[0]
    kaynak = kare.astype(np.float32)
    kaynak = (kaynak - 128) * parametreler["kontrast"] + 128 + parametreler["parlaklik"] * 255
    kaynak = np.clip(kaynak + parametreler["renk_kaymasi"], 0, 255).astype(np.uint8)
    if parametreler["frekans"] == "kucultme":
        kucuk_kenar = max(1, round(boyut * parametreler["kucultme_orani"]))
        kucuk = cv2.resize(kaynak, (kucuk_kenar, kucuk_kenar), interpolation=cv2.INTER_AREA)
        kaynak = cv2.resize(kucuk, (boyut, boyut), interpolation=cv2.INTER_LINEAR)
    elif parametreler["frekans"] == "keskinlestirme":
        bulanik = cv2.GaussianBlur(kaynak, (0, 0), 1.0)
        kaynak = cv2.addWeighted(kaynak, 1 + parametreler["keskinlik"], bulanik,
                                 -parametreler["keskinlik"], 0)
    donusum = cv2.getRotationMatrix2D((boyut / 2, boyut / 2), 0, parametreler["olcek"])
    donusum[:, 2] += parametreler["kayma"] * boyut
    return cv2.warpAffine(kaynak, donusum, (boyut, boyut), borderMode=cv2.BORDER_REFLECT)


# (kare sayısı, boyut, boyut, 3) uint8 RGB yüz karelerinin her birini kendi bozulmuş kopyasıyla
# harmanlar; bütün karelerde aynı maske ve parametreler.
def kareleri_harmanla(kareler, parametreler):
    maske = harmanlama_maskesi(kareler.shape[1], parametreler)[:, :, None]
    sonuc = []
    for kare in kareler:
        kaynak = kaynagi_hazirla(kare, parametreler).astype(np.float32)
        sonuc.append(maske * kaynak + (1 - maske) * kare.astype(np.float32))
    return np.clip(np.rint(np.stack(sonuc)), 0, 255).astype(np.uint8)
