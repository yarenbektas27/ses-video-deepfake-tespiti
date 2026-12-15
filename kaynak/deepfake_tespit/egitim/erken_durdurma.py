"""Doğrulama metriği belirli sayıda epoch boyunca iyileşmezse eğitimi durdurma kararını verir."""


# Takip edilen metrik küçüldükçe iyileşiyor kabul edilir (EER gibi).
class ErkenDurdurma:

    # sabir: iyileşme olmadan beklenecek epoch sayısı.
    def __init__(self, sabir):
        self.sabir = sabir
        self.en_iyi_deger = None
        self.iyilesmeyen_epoch_sayisi = 0

    # Yeni epoch'un değerini alır; bu değer şimdiye kadarkilerin en iyisiyse True döndürür.
    def guncelle(self, deger):
        if self.en_iyi_deger is None or deger < self.en_iyi_deger:
            self.en_iyi_deger = deger
            self.iyilesmeyen_epoch_sayisi = 0
            return True
        self.iyilesmeyen_epoch_sayisi += 1
        return False

    # Art arda sabır kadar epoch iyileşme olmadıysa True döndürür.
    def durmali_mi(self):
        return self.iyilesmeyen_epoch_sayisi >= self.sabir
