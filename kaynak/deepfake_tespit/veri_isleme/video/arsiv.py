"""GenVideo arşivlerinden (tar, tar.gz) videoları listeler, tohuma bağlı bir alt küme seçer ve
yalnızca seçilenleri çıkarır; arşivin tamamı diske açılmaz."""

import os
import random
import tarfile
from pathlib import Path

VIDEO_UZANTISI = ".mp4"
# Yazılmakta olan dosyanın geçici uzantısı; yarıda kalan bir çıkarma tam dosya gibi görünmesin.
GECICI_UZANTI = ".yarim"
# Çıkarırken bellekte tutulan parça (bayt).
KOPYALAMA_PARCASI = 8 * 1024 * 1024


# Açık bir arşivdeki videoların bilgilerini sırayla ve atlanan videonun adını döndürür. Kesik
# arşivde son okunan videonun verisi eksik olabileceği için o video atlanır; arşiv tamsa None.
def video_uyelerini_oku(arsiv):
    uyeler = []
    atlanan = None
    try:
        while True:
            uye = arsiv.next()
            if uye is None:
                break
            if uye.isfile() and uye.name.endswith(VIDEO_UZANTISI):
                uyeler.append(uye)
    # Sıkıştırılmamış kesik arşivde ReadError, kesik gzip'te EOFError çıkıyor.
    except (tarfile.ReadError, EOFError):
        if not uyeler:
            raise
        atlanan = uyeler.pop().name

    adlar = [Path(uye.name).name for uye in uyeler]
    if len(set(adlar)) != len(adlar):
        raise ValueError("Arşivde aynı adı taşıyan birden fazla video var; düz klasöre "
                         "çıkarılamaz.")
    return uyeler, atlanan


# Adlardan tohuma bağlı, tekrarlanabilir sayi tane ad seçer ve sıralı döndürür. Ad sayısı
# yetmezse hepsini döndürür. Arşivdeki sıra değil ada göre sıra esas alınır.
def ornek_sec(adlar, sayi, tohum):
    adlar = sorted(adlar)
    if sayi >= len(adlar):
        return adlar
    return sorted(random.Random(tohum).sample(adlar, sayi))


# Seçilen üyeleri hedef klasöre, arşivdeki alt klasörler olmadan dosya adıyla yazar. Hedefte aynı
# boyutta dosyası olan üye atlanır; böylece yarıda kalan bir çalıştırma kaldığı yerden sürer.
# (çıkarılan, atlanan) sayılarını döndürür.
def uyeleri_cikar(arsiv, uyeler, hedef_klasor):
    hedef_klasor = Path(hedef_klasor)
    hedef_klasor.mkdir(parents=True, exist_ok=True)
    cikarilan = 0
    atlanan = 0
    # Arşivdeki sırayla okunur; sıkıştırılmış arşivde geri sarmak baştan açmak demek.
    for uye in sorted(uyeler, key=lambda bilgi: bilgi.offset_data):
        # Yalnızca dosya adı kullanılır; arşivdeki yol ne olursa olsun hedefin dışına yazılmaz.
        hedef = hedef_klasor / Path(uye.name).name
        if hedef.exists() and hedef.stat().st_size == uye.size:
            atlanan += 1
            continue
        gecici = hedef.with_name(hedef.name + GECICI_UZANTI)
        with arsiv.extractfile(uye) as kaynak, open(gecici, "wb") as dosya:
            while True:
                parca = kaynak.read(KOPYALAMA_PARCASI)
                if not parca:
                    break
                dosya.write(parca)
        os.replace(gecici, hedef)
        cikarilan += 1
    return cikarilan, atlanan
