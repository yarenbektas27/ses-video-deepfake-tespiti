# Karar Günlüğü

Projede verilen tasarım kararları, gerekçeleri ve dayandıkları kanıtlar. Yeni bir karar verildiğinde veya bir karar değiştiğinde bu dosya güncellenir.

---

## 1. Etiket sözleşmesi

- **Karar:** 0 = gerçek, 1 = sahte. Modellerin ürettiği skorlar kaydın sahte olma olasılığını gösterir.
- **Gerekçe:** Tespit etmek istediğimiz sınıf sahte olduğu için pozitif sınıf odur. EER ve AUC hesapları bu sözleşmeyle doğrudan uyumlu.
- **Uygulama:** Sabitler `kaynak/deepfake_tespit/ayar.py` içinde (`ETIKET_GERCEK`, `ETIKET_SAHTE`); kodda 0 ve 1 elle yazılmıyor.

## 2. Veri setleri

- **Karar:** Ses için ASVspoof 2019 LA (eğitim ve test) ile In-the-Wild (yalnızca genelleme testi); video için Celeb-DF v2.
- **Gerekçe:**
  - ASVspoof 2019 LA alanın standart benchmark'ı; serbestçe indirilebiliyor, resmi train/dev/eval bölünmesi var ve eval kümesinde eğitimde görülmemiş saldırılar (A07–A19) bulunuyor.
  - In-the-Wild internetten derlenmiş gerçek ünlü ve politikacı konuşmalarından oluşuyor; laboratuvarda eğitilen modelin gerçek dünyadaki başarısını ölçmek için hazırlanmış.
  - Celeb-DF v2 yüksek kaliteli yüz değiştirme videoları içeriyor ve boyutu tek bir bilgisayarda işlenebilecek düzeyde.
- **Alternatifler:** FaceForensics++ (çok büyük, sahtelerin bir kısmı eski yöntemlerle üretilmiş), DFDC (yüzlerce GB), FakeAVCeleb (ses ve görüntüyü birlikte manipüle ediyor, kapsam dışı), ASVspoof 2021 DF (ileride ikinci test kümesi olarak eklenebilir), PA bölümü (sentez değil tekrar çalma saldırısı içeriyor).

## 3. Eval kümesinin kullanımı

- **Karar:** ASVspoof eval kümesi ve In-the-Wild, hiperparametre seçimi dahil hiçbir kararda kullanılmıyor. Seçilen modeller projenin sonunda bir kez değerlendiriliyor.
- **Gerekçe:** ASVspoof kuralları eval kümesinin eğitim veya geliştirme amacıyla kullanılmasını yasaklıyor. Eval'e bakılarak verilen her karar sonuçları gerçekte olduğundan iyi gösterir.
- **Uygulama:** Bütün analizler ve ayarlar train ve dev kümeleriyle yapılıyor.

## 4. Verinin konumu ve yollar

- **Karar:** Ham veri projedeki `veri/ham/` klasöründe duruyor ve git'e girmiyor. Proje kökü ve veri klasörleri yalnızca `ayar.py` içinde, dosyanın kendi konumuna göre hesaplanıyor. Metadata tablolarındaki yollar veri köküne göre göreli tutuluyor.
- **Gerekçe:** Proje başka bir bilgisayara veya Google Colab'e taşındığında kodda değişiklik gerekmemesi. Hiçbir dosyada bilgisayara özel bir yol bulunmuyor.
- **Bilinen sınırlılık:** Proje OneDrive içinde olduğu için veri de OneDrive klasöründe; eşitleme sorun çıkarırsa veri OneDrive dışına taşınıp yerine bir bağlantı (junction) konulabilir.

## 5. Veri bütünlüğü

- **Karar:** Veri, klasördeki dosya sayıları (`araclar/veri_kontrol.py`) ve protokoldeki her dosyanın diskte bulunması (`araclar/ses_hazirla.py`) ile doğrulandı.
- **Kanıt:** Bütün kontroller başarılı; ASVspoof ve In-the-Wild tablolarında eksik dosya sayısı 0.
- **Not:** ASVspoof'un dev ve eval klasörlerinde, protokolde yer almayan konuşmacı doğrulama (ASV) kayıt dosyaları bulunuyor (dev'de 142, eval'de 696 fazla dosya). Bu dosyalar projede kullanılmıyor; tablolar yalnızca protokoldeki kayıtları içeriyor.

## 6. Değerlendirme metriği

- **Karar:** Ana metrik EER. Ek olarak AUC, dengeli doğruluk ve F1 raporlanıyor.
- **Gerekçe:** Sınıf oranları veri setleri arasında çok farklı ve doğruluğu anlamsız kılıyor. Her kayda "sahte" diyen bir model ASVspoof'ta %90, In-the-Wild'da %37 doğruluk alırdı. EER sınıf oranından etkilenmiyor ve ses deepfake literatüründe standart.
- **Kanıt:** `01_ses_kesif.ipynb`. ASVspoof'un üç bölümünde de kayıtların yaklaşık %10'u gerçek, %90'ı sahte; In-the-Wild'da %63 gerçek, %37 sahte.

## 7. Kesit uzunluğu

- **Karar:** Modellere 4 saniyelik ses kesitleri veriliyor (16 kHz'de 64.000 örnek).
- **Gerekçe:** Train kayıtlarının çoğu 4 saniyeden kısa ve %90'ı 5.2 saniyenin altında; uzun kayıtlarda kesilen kısım çoğunlukla bir saniyeyi geçmiyor. 4 saniye literatürde de yaygın kullanılan uzunluk.
- **Kanıt:** `01_ses_kesif.ipynb`, her sınıftan 2.000 train kaydı. Medyan süre gerçek kayıtlarda 3.24 sn, sahte kayıtlarda 3.20 sn; %90'lık dilim 4.64 ve 5.19 sn; %95'lik dilim 5.20 ve 5.83 sn.
- **Alternatifler:** Daha kısa kesitler daha fazla bilgi kaybına, daha uzun kesitler kısa kayıtların büyük kısmının yapay olarak uzatılmasına ve daha fazla bellek kullanımına yol açardı.

## 8. Kısa kayıtları uzatma yöntemi

- **Karar:** 4 saniyeden kısa kayıtlar sıfırla doldurulmuyor, tekrar edilerek uzatılıyor. Uzun kayıtlar eğitimde rastgele bir noktadan, testte baştan kesiliyor.
- **Gerekçe:** Sıfırla doldurmak kaydın sonuna yapay bir sessizlik ekler. Sessizlik analizi sessizliğin güçlü bir kısayol olduğunu gösterdiği için bu yöntem aynı sorunu yeniden yaratabilirdi. Ayrıca kısa kayıtların çoğu sahte olduğundan, eklenen sessizliğin uzunluğu da sınıf hakkında ipucu verebilirdi.
- **Kanıt:** `01_ses_kesif.ipynb`: 2 saniyeden kısa kayıtların çoğu sahte; en kısa gerçek kayıt 1.36 sn, en kısa sahte kayıt 0.79 sn.

## 9. Sessizlik kırpma

- **Karar:** Ön işlemede kayıtların başındaki ve sonundaki sessizlik varsayılan olarak kırpılıyor (`librosa.effects.trim`, eşik 40 dB). Ayar dosyasından açılıp kapatılabiliyor.
- **Gerekçe:** Baştaki sessizlik süresi sınıfla güçlü biçimde ilişkili. Konuşmayı hiç kullanmayan, yalnızca baştaki sessizliğe bakan bir model bile farklı konuşmacılarda 0.74 AUC'ye ulaşıyor. Sessizlik kırpılmazsa model konuşmanın kendisi yerine bu kısayolu öğrenebilir ve gerçek dünya verisinde başarısız olur.
- **Kanıt:** `02_ses_sessizlik_analizi.ipynb`, train'den her sınıftan 2.000, dev'den her sınıftan 1.000 kayıt.
  - Baştaki sessizlik: gerçek kayıtlarda ortalama 0.78 sn (medyan 0.77), sahte kayıtlarda ortalama 0.50 sn (medyan 0.32); sahte kayıtların dörtte biri 0.06 saniyeden kısa sessizlikle başlıyor.
  - Sondaki sessizlikte belirgin fark yok (medyan 0.19 ve 0.22 sn).
  - Saldırıya göre: A04 (0.03 sn), A01 (0.10 sn) ve A03 (0.33 sn) gerçek kayıtlardan (0.78 sn) çok daha kısa, A05 (0.83 sn) benzer, A02 (1.08 sn) daha uzun bir sessizlikle başlıyor.
  - Sadece sessizlik süreleriyle eğitilen lojistik regresyonun dev AUC'si: baştaki sessizlik 0.737, sondaki sessizlik 0.547, ikisi birlikte 0.740.
- **Takip:** Faz 2.6'da aynı model sessizlik kırpılmış ve kırpılmamış veriyle eğitilip karşılaştırılacak. Kırpılmış veride ASVspoof sonuçlarının bir miktar kötüleşmesi, In-the-Wild sonuçlarının ise iyileşmesi bekleniyor.
- **Sınırlılık:** Ölçüm tek bir eşikle (40 dB) yapıldı.

## 10. In-the-Wild'daki uzun kayıtlar

- **Karar:** Faz 3'te In-the-Wild değerlendirilirken uzun kayıtlar yalnızca ilk 4 saniyeleriyle değil, kayan pencerelere bölünüp pencerelerin skorları birleştirilerek de değerlendirilecek.
- **Gerekçe:** In-the-Wild kayıtları ASVspoof'tan daha uzun ve değişken; ayrıca sahte kayıtlar gerçek kayıtlardan daha uzun. Yalnızca ilk 4 saniyeye bakmak bilgi kaybına yol açar.
- **Kanıt:** `01_ses_kesif.ipynb`, 2.000 rastgele In-the-Wild kaydı. Medyan süre gerçek kayıtlarda 2.98 sn, sahte kayıtlarda 4.24 sn; %95'lik dilim 8.60 ve 12.61 sn; en uzun kayıt yaklaşık 25 sn.

## 11. In-the-Wild konuşmacı sayısı

- **Karar:** Raporlarda In-the-Wild'ın konuşmacı sayısı 54 olarak yazılıyor.
- **Gerekçe:** Veri setinin meta dosyasında yazım farkı bulunmayan 54 farklı konuşmacı var; tanıtım sayfasındaki 58 sayısı dağıtılan sürümle örtüşmüyor. Bu veri seti bölünmeden yalnızca test için kullanıldığından fark sonuçları etkilemiyor.
- **Not:** Kayıtlar konuşmacılara dengesiz dağılmış (en çok kayıt Barack Obama'da: 3.636); Faz 6'da konuşmacı bazında sonuçlara bakılabilir.
