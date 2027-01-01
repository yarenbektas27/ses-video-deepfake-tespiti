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

- **Karar:** Ön işlemede kayıtların başındaki ve sonundaki sessizlik varsayılan olarak kırpılıyor (`librosa.effects.trim`, eşik 40 dB, 512 örneklik pencere ve 128 örneklik adım). Ayar dosyasından açılıp kapatılabiliyor.
- **Gerekçe:** Baştaki sessizlik süresi sınıfla güçlü biçimde ilişkili. Konuşmayı hiç kullanmayan, yalnızca baştaki sessizliğe bakan bir model bile farklı konuşmacılarda 0.74 AUC'ye ulaşıyor. Sessizlik kırpılmazsa model konuşmanın kendisi yerine bu kısayolu öğrenebilir ve gerçek dünya verisinde başarısız olur.
- **Kanıt:** `02_ses_sessizlik_analizi.ipynb`, train'den her sınıftan 2.000, dev'den her sınıftan 1.000 kayıt.
  - Baştaki sessizlik: gerçek kayıtlarda ortalama 0.78 sn (medyan 0.77), sahte kayıtlarda ortalama 0.50 sn (medyan 0.32); sahte kayıtların dörtte biri 0.06 saniyeden kısa sessizlikle başlıyor.
  - Sondaki sessizlikte belirgin fark yok (medyan 0.19 ve 0.22 sn).
  - Saldırıya göre: A04 (0.03 sn), A01 (0.10 sn) ve A03 (0.33 sn) gerçek kayıtlardan (0.78 sn) çok daha kısa, A05 (0.83 sn) benzer, A02 (1.08 sn) daha uzun bir sessizlikle başlıyor.
  - Sadece sessizlik süreleriyle eğitilen lojistik regresyonun dev AUC'si: baştaki sessizlik 0.737, sondaki sessizlik 0.547, ikisi birlikte 0.740.
- **Takip (Faz 2.6):** LFCC + SVM, sessizlik kırpılmadan eğitildiğinde dev EER %3,14'ten %0,91'e düştü (AUC 0,9956 → 0,9996). Beklenen sonuç buydu: Kırpma kapalıyken model sessizlik kısayolunu da kullanabiliyor ve dev kümesi aynı kısayolu taşıdığı için orada daha iyi görünüyor. Bu iyileşme modelin sahteliği daha iyi anladığını göstermiyor. Karar değişmedi, kırpma açık kalıyor. İki modelin In-the-Wild karşılaştırması Faz 3'te yapılacak; kırpılmış modelin orada daha iyi olması bekleniyor.
- **Gerçek dünya sonucu (Faz 3.5):** In-the-Wild'da (kaydın tamamı, pencereli) kırpma SVM'de beklendiği gibi işe yaradı (EER %81,5 → %67,3), CNN'de ters etki yaptı (%87,7 → %93,4). ASVspoof eval'de ise SVM kırpmasız daha iyi (%11,8 → %23,4), çünkü eval de aynı stüdyodan geliyor ve sessizlik kısayolunu taşıyor. Karar değişmedi: kırpma açık kalıyor. Ama sessizlik, In-the-Wild'daki asıl sorunun yanında küçük kalıyor (karar 15).
- **Sınırlılık:** Ölçüm tek bir eşikle (40 dB) ve librosa'nın varsayılan penceresiyle (2048 örnek) yapıldı. Ön işlemede kırpma kenarlarının daha hassas olması için daha kısa bir pencere kullanılıyor.

## 10. In-the-Wild'daki uzun kayıtlar

- **Karar:** Faz 3'te In-the-Wild değerlendirilirken uzun kayıtlar yalnızca ilk 4 saniyeleriyle değil, kayan pencerelere bölünüp pencerelerin skorları birleştirilerek de değerlendirilecek.
- **Gerekçe:** In-the-Wild kayıtları ASVspoof'tan daha uzun ve değişken; ayrıca sahte kayıtlar gerçek kayıtlardan daha uzun. Yalnızca ilk 4 saniyeye bakmak bilgi kaybına yol açar.
- **Kanıt:** `01_ses_kesif.ipynb`, 2.000 rastgele In-the-Wild kaydı. Medyan süre gerçek kayıtlarda 2.98 sn, sahte kayıtlarda 4.24 sn; %95'lik dilim 8.60 ve 12.61 sn; en uzun kayıt yaklaşık 25 sn.

## 11. In-the-Wild konuşmacı sayısı

- **Karar:** Raporlarda In-the-Wild'ın konuşmacı sayısı 54 olarak yazılıyor.
- **Gerekçe:** Veri setinin meta dosyasında yazım farkı bulunmayan 54 farklı konuşmacı var; tanıtım sayfasındaki 58 sayısı dağıtılan sürümle örtüşmüyor. Bu veri seti bölünmeden yalnızca test için kullanıldığından fark sonuçları etkilemiyor.
- **Not:** Kayıtlar konuşmacılara dengesiz dağılmış (en çok kayıt Barack Obama'da: 3.636); Faz 6'da konuşmacı bazında sonuçlara bakılabilir.

## 12. Klasik modellerde öznitelik türü: LFCC

- **Karar:** Klasik modellerde öznitelik olarak LFCC kullanılıyor (20 katsayı, delta ve delta-delta, ortalama ve standart sapma ile 120 boyut).
- **Gerekçe:** LFCC dört modelin dördünde de MFCC'den çok daha iyi sonuç verdi. MFCC insan kulağını taklit ederek düşük frekanslara ağırlık veriyor ve yüksek frekansları sıkıştırıyor; sentez ve ses dönüştürme sistemlerinin izleri ise çoğu zaman yüksek frekanslarda kalıyor. LFCC bütün frekans aralığına eşit baktığı için bu izleri koruyor. Aradaki farkın model değiştiğinde aynı yönde ve benzer büyüklükte kalması, belirleyici olanın model değil öznitelik olduğunu gösteriyor.
- **Kanıt:** Faz 2.6, train'de eğitim, dev'de ölçüm (sessizlik kırpma açık). Dev EER:

  | Model | LFCC | MFCC |
  |---|---|---|
  | Lojistik regresyon | %5,92 | %23,93 |
  | SVM | %3,14 | %20,06 |
  | Random Forest | %5,31 | %18,74 |
  | XGBoost | %4,07 | %19,30 |

## 13. Klasik modellerde model seçimi: SVM

- **Karar:** Klasik modeller arasında Faz 3 ve sonrasında karşılaştırma için kullanılacak model LFCC + SVM (RBF çekirdek, C = 1, dengeli sınıf ağırlıkları).
- **Gerekçe:** En düşük dev EER'yi (%3,14) ve en yüksek AUC'yi (0,9956) verdi; eğitimi 6 saniye sürüyor. XGBoost (%4,07) yakın ikinci.
- **Gözlem:** Random Forest'ın AUC'si iyi (LFCC'de 0,989) ama 0,5 eşiğindeki dengeli doğruluğu düşük (LFCC'de 0,86, MFCC'de 0,58). Olasılıkları çoğunluk sınıfına (sahte) kaydığı için bu eşikte gerçek kayıtların bir kısmına da "sahte" diyor. Skorların sıralaması iyi olsa da eşik seçimi sonucu çok etkiliyor; ana metriğin eşikten bağımsız EER olmasının bir sebebi de bu (karar 6).
- **Sınırlılık:** Hiperparametreler ayar dosyasındaki varsayılanlarla bırakıldı, arama yapılmadı.

## 14. Klasik model ile CNN karşılaştırması

- **Karar:** Ses tarafının ana derin öğrenme modeli, log-spektrogram üzerinde 4 bloklu küçük bir CNN (~98 bin parametre). Faz 3.6'daki bozulmalı sürümü (karar 16) Faz 3'ün son modeliydi; Faz 3B'de ses tarafının son modeli XLS-R oldu (karar 21).
- **Kanıt (EER %):**

  | Model | Dev | ASVspoof eval | In-the-Wild |
  |---|---|---|---|
  | SVM (LFCC), kırpma açık | 3,14 | 23,44 | 67,28 |
  | CNN, kırpma açık | 0,00 | 17,18 | 93,41 |
  | CNN bozulmalı, kırpma açık | 1,03 | 15,08 | 76,60 |

- **Gözlem:** CNN dev'de hatasız; dev artık modelleri ayırt edemiyor. Eğitimde görülmemiş saldırılarda (eval) CNN SVM'den iyi, ama gerçek dünyada daha kötü. Daha güçlü model, eğitim verisinin kendine özgü özelliklerini de daha iyi öğreniyor.
- **Saldırı bazında:** GAN kullanan A07 bütün modellerde kolay (CNN'de %0,02). Zor olanlar A10, A12 (sinirsel vocoder: WaveRNN, WaveNet), A13 ve A17 (ses dönüştürme).

## 15. In-the-Wild'daki ters tahmin

- **Bulgu:** In-the-Wild'da bütün modeller şanstan kötü (EER %67–93, AUC 0,03–0,30); gerçek kayıtlara sistematik olarak "sahte", sahtelere "gerçek" diyorlar. Bu bir kod hatası değil: Müller vd. (2022), 4 saniyelik log-spektrogram LCNN için ASVspoof eval'de %22,3, In-the-Wild'da %91,1 EER bildiriyor; bizim CNN %17,2 ve %93,4.
- **Teşhis:** `03_ses_genelleme_teshisi.ipynb`, her gruptan 500 kayıt.
  - In-the-Wild gerçek kayıtlarının gürültü tabanı ASVspoof gerçeklerinden ~15 dB yüksek (ortanca −36 dB'ye karşı −51 dB).
  - Bant genişliği ve yüksek frekans payı, ASVspoof'ta sahte kayıtların gittiği yöne kaymış: bant genişliği ASVspoof gerçek 3,8 kHz, sahte 3,35 kHz, In-the-Wild gerçek 3,1 kHz; yüksek frekans payı −20,8, −22,3 ve −24 dB.
  - CNN, gürültü seviyesinden bağımsız olarak In-the-Wild gerçeklerinin neredeyse hepsine 1,0 veriyor.
  - In-the-Wild sahteleri içinde CNN'in skoru yüksek frekans payıyla artıyor (Spearman 0,45); model üretim izlerini de öğrenmiş, ama alan farkı bunu bastırıyor.
- **Yorum:** ASVspoof'un gerçek sınıfı çok dar: bütün gerçek kayıtlar aynı stüdyoda, 107 kişiden alınmış; sahte sınıfı ise çeşitli. Model "gerçek"i o stüdyonun sesi olarak öğrenmiş, ondan farklı her şeyi sahte sayıyor.
- **Yapılmayan:** Skorları ters çevirmek In-the-Wild'da AUC'yi 0,97'ye çıkarırdı, ama bu kararı test etiketlerine bakarak vermek olur.

## 16. Bozulmalı eğitim

- **Karar:** Ses CNN'i, eğitim kayıtlarına gürültü (SNR 10–40 dB), yankı (0,1–0,6 sn) ve bant sınırlaması (3–7,5 kHz) eklenerek eğitiliyor. Her biri %50 olasılıkla, gerçek ve sahte kayıtlara aynı şekilde uygulanıyor.
- **Gerekçe:** Teşhis (karar 15), gerçek dünyadaki gerçek kayıtların daha gürültülü ve dar bantlı olduğunu gösterdi. Bu koşullar eğitimde iki sınıfta da bulunursa, model onları sınıf ipucu olarak kullanamaz.
- **Kanıt:** In-the-Wild EER %93,4 → %76,6 (AUC 0,03 → 0,16), ASVspoof eval %17,2 → %15,1. Dev %0 → %1,03.
- **Sınırlılık:** İyileşme var, ama model gerçek dünyada hâlâ şanstan kötü. Bozulmalar gürültü ve bant farkını kapatıyor, gerçek sınıfının tek bir stüdyodan gelmesini kapatamıyor. Asıl çözüm, eğitime başka kaynaklardan gerçek konuşma eklemek; zaman kısıtı nedeniyle yapılmadı, rapora gelecek çalışma olarak yazılacak.
- **Dürüstlük notu:** Bu deney In-the-Wild sonuçları görüldükten sonra tasarlandı. Bozulma aralıkları literatürdeki tipik değerlerden seçildi ve In-the-Wild'a bakılarak ayarlanmadı; tek bir deney yapıldı.

## 17. Video biçim tuzağı (GenVideo)

- **Bulgu:** GenVideo'da gerçek ve sahte videolar biçim bakımından neredeyse tamamen ayrışıyor (`raporlar/metrikler/video_ozellik_ozeti.csv`, seçilen 22.000 videonun hepsi):
  - Süre: gerçeklerin hepsi ~10 sn (10,0–10,2), sahteler 2–3,6 sn (ZeroScope'ta birkaç uzun video hariç).
  - Kare hızı: gerçeklerde ortalama 29 (24–48,7, değişken kare hızlı); sahtelerin çoğunda 7–8, yalnızca pika'da 24.
  - Çözünürlük: gerçeklerin %67'si 640x360; sahteler 256x256, 512x512, 1024x576, 768x768 gibi.
  - Bit hızı: gerçeklerde ortanca 669 kbps, üreticilerde 604–1.497 kbps.
  - **Düzeltme:** İlk ölçüm OpenCV ile yapılmıştı ve gerçeklerin süresini (10–20 sn), kare hızını (24) ve bit hızını (529 kbps) yanlış vermişti: bu videolar değişken kare hızlı, OpenCV de kareleri 242. karede kesiyordu (PLAN.md 4.3). Yukarıdaki değerler PyAV ile yapılan ikinci ölçümden.
- **Celeb-DF'de durum farklı:** Sahteler gerçek Celeb videolarından üretildiği için biçimleri neredeyse aynı (ikisi de 30 kare/sn, ortanca 11,8 ve 11,4 sn, aynı çözünürlükler, 955 ve 904 kbps). Yalnızca YouTube-real biraz farklı (daha uzun, daha yüksek çözünürlük ve bit hızı).
- **Risk:** Model sahteliği değil bu farkları (kareler arası zaman aralığı, büyütme/küçültme izleri, sıkıştırma izleri) öğrenebilir. Test üreticileri (SEINE, ZeroScope) eğitim üreticilerine benzer biçimde olduğu için bu kısayol testte de işler ve sonuç olduğundan iyi görünür.
- **Önlemler (4.3 ve 5.2):**
  - Bütün karelerin kısa kenarı 224'e getirilir, ortadan kırpılır ve aynı JPEG kalitesiyle kaydedilir.
  - Kareler her videoda rastgele seçilen 2–4 saniyelik bir pencereden alınır; video daha kısaysa tamamından. Kural etikete bakmaz, bütün videolara aynı uygulanır; ön işlemenin kendisi sınıf hakkında ipucu bırakmasın diye. Pratikte GenVideo sahteleri tamamen, uzun videolar (GenVideo gerçekleri, Celeb-DF) bir kısmıyla temsil edilir.
  - Eğitimde iki sınıfa da aynı rastgele JPEG sıkıştırması ve bulanıklık uygulanır.
- **Ölçüm (Faz 6):** Yalnızca biçim bilgilerine (süre, kare hızı, çözünürlük, bit hızı) bakan basit bir model eğitilir; kısayolun ne kadar güçlü olduğu sayıyla gösterilir ve asıl modelle karşılaştırılır.
- **Güncelleme (5.8e, 25 Aralık):** Yeni eğitim üreticileri de biçimce gerçeklerden ayrışıyor: VideoCrafter 1024x576, 10 kare/sn, 1,6 sn, ortanca 7.840 kbps; DynamiCrafter 1024x576, 8 kare/sn, 2 sn, 6.486 kbps; SD 512x512, 4 kare/sn, 6 sn, 903 kbps. 1024x576 artık dört sahte üreticide (SVD, VideoCrafter, DynamiCrafter, test üreticisi SEINE), gerçeklerde hiç yok; bu videolar 224'e küçültülürken çok daha fazla küçülüyor. Model küçültmenin izini öğrenirse SEINE'deki test sonucu olduğundan iyi görünür; Faz 6'da çözünürlüğe göre ayrıca raporlanacak. Okunamayan yeni videolar: VideoCrafter 70, DynamiCrafter 36.
- **Not:** 137 sahte video (%0,6) okunamıyor: dosyanın sonu eksik ya da OpenCV'nin açamadığı bir kodek. Çıkarırken her dosyanın boyutu arşivdekiyle karşılaştırıldı; bu videolar veri setinde de böyle. Tablolara alınmıyorlar.
- **Ölçüm sonucu (27 Aralık, biçim modeli, PLAN.md 6.1b):** Yalnızca biçim bilgileriyle (çözünürlük, kare hızı, süre, bit hızı, siyah bantlar, tekrar eden kareler) eğitilen XGBoost GenVideo val'de EER %0 veriyor; görülmemiş Latte, OpenSora ve SVD'yi de kusursuz ayırıyor. pika'da (24 kare/sn, gerçeklere yakın) çöküyor: GenVideo gerçeklerine karşı %49,8, MSR-VTT'ye karşı %99,8 (ters). Celeb-DF'de %36,9: Celeb-real ile sahteler arasında biçim farkı yok (%47,6), YouTube-real biçimle ayrılıyor (%6,9). Sonuç: GenVideo tek başına biçimle çözülebilen bir veri seti; oradaki iyi sonuçlar sistemin "sahteliği" öğrendiğini göstermiyor. Test üreticileri (SEINE, ZeroScope) eğitimdekilerle aynı biçimde olduğu için GenVideo test sonucu da iyimser olacak. Kaynaktan bağımsız ölçümler (MSR-VTT ve Celeb-DF gerçekleri, gerçek dünya kümesi) bu yüzden asıl ölçüt. CLIP kare hızını ve süreyi doğrudan görmüyor; bu sonuç kısayolun üst sınırı, CLIP'in onu kullandığının kanıtı değil.

## 18. Video bölmesi ve yüz dalının verisi

- **Karar (bölme):** Celeb-DF'nin eğitim havuzu kişi bazlı train ve val'e ayrılıyor; resmi test listesi değişmiyor. Sahte bir video iki kişiye bağlı (`id0_id16_0000`: id0'ın videosuna id16'nın yüzü). Ünlülerin ve YouTube videolarının ayrı ayrı %20'si val'e ayrılıyor. Videonun bütün kişileri val'deyse val, hiçbiri değilse train; iki kişisi farklı taraflara düşen sahte dışarıda bırakılıyor. GenVideo'da kişi bilgisi yok; bölme video bazında rastgele, SEINE ve ZeroScope testte, gerçeklerin %15'i val ve %15'i test.
- **Gerekçe:** Aynı kişinin yüzü (ya da aynı gerçek videonun arka planı) hem train'de hem val'de olursa model kişiyi ya da videoyu ezberleyip val'de olduğundan iyi görünür. Gerçek video ile ondan üretilen sahte, yüz dışında her şeyiyle aynı; ikisi farklı taraflara düşmemeli.
- **Kanıt:** `araclar/video_bol.py` çıktısı; train ile val'in ortak kişisi 0. Celeb-DF: train 567 gerçek / 3.276 sahte, val 145 / 165, test 178 / 340.
- **Bedel:** Havuzdaki sahtelerin %35'i (1.858) dışarıda kaldı. Kabul edildi: kaybedilen yalnızca çoğunluktaki sınıf; SBI gerçek yüzlerden ek sahte üretecek. Val oranını düşürmek dışarıda kalanları azaltırdı ama val'deki sahte sayısını da düşürürdü.
- **Sınırlılıklar:** Celeb-DF'nin resmi testi kişi bazlı ayrılmamış; test kümesindeki 56 ünlünün 45'i train'de de var (karşılaştırılabilirlik için listeye dokunulmadı). GenVideo'da gerçek videoların hangi kaynak klipten kesildiği bilinmiyor; aynı klipten iki parça farklı bölümlere düşebilir.
- **Karar (yüz dalı):** Yüz dalı yalnızca Celeb-DF (ve SBI) ile eğitiliyor; GenVideo tam kare dalının verisi.
- **Gerekçe:** Celeb-DF'nin neredeyse bütün videolarında yüz bulundu (6.528'de 6.527) ve yüzün boyutu gerçek ile sahtede aynı (karenin kısa kenarının ~%38'i). GenVideo'da yüz bulunma oranı sınıfla ilişkili (gerçeklerde %29, sahtelerde %11–23); yüz dalı GenVideo ile eğitilseydi "yüz var mı" bir ipucuna dönüşebilirdi.

## 19. In-the-Wild'ın bölünmesi ve değerlendirme düzeni (Faz 3B)

- **Karar:** In-the-Wild konuşmacıya göre ikiye bölündü: geliştirme yarısı (28 konuşmacı, 15.885 kayıt, gerçek oranı %62,6) ve test yarısı (26 konuşmacı, 15.894 kayıt, %63,0). Ortak konuşmacı yok. Faz 3B'deki bütün seçimler geliştirme yarısında yapıldı; test yarısı ve ASVspoof eval yalnızca son modellerde, bir kez kullanıldı.
- **Gerekçe:** Faz 3'te ASVspoof eval ve In-the-Wild'ın tamamının sonuçlarını gördük. Bundan sonraki iyileştirmeleri aynı verilere bakarak seçseydik sonuçlar olduğundan iyi görünürdü. Dev artık modelleri ayırt edemiyor (bütün XLS-R modellerinde %0,4–1), seçim için gerçek dünyadan bir küme gerekiyordu. Aynı kişi iki yarıda olsaydı model konuşmacıyı tanıyıp geliştirme yarısında iyi görünebilirdi.
- **Sınır:** Geliştirme yarısında en fazla 8 karşılaştırma; 6'sı kullanıldı (katman grubu 4, model 2). İnce ayarda epoch seçimi ve iki kolun karşılaştırması da geliştirme yarısında.
- **Kanıt:** `veri/bolumler/in_the_wild_*.csv`, `araclar/itw_bol.py`. Eski modellerin test yarısındaki sonuçları tüm kümedekilere yakın (LFCC + SVM %66,8'e karşı %67,3).
- **Sınırlılık:** Her yarıda 26–28 konuşmacı var ve kayıtlar konuşmacılara dengesiz dağılmış (karar 11); 1–2 puanlık farklar anlamlı olmayabilir. Seçilen modelin geliştirme yarısındaki üstünlüğü (2,3 puan) test yarısında görülmedi (karar 21).

## 20. Ses özniteliği: XLS-R temsili, orta katmanlar

- **Karar:** Ses tarafında LFCC ve log-spektrogram yerine önceden eğitilmiş XLS-R'ın (`facebook/wav2vec2-xls-r-300m`, 300 milyon parametre, 128 dil) temsilleri kullanılıyor. Klasik kolda 9–16. katmanların ortalaması (1.024 boyut) seçildi.
- **Gerekçe:** Karar 15'teki teşhis, sorunun modelde değil öznitelikte olduğunu gösterdi: LFCC ve log-spektrogram, ASVspoof'un tek stüdyodan gelen gerçek kayıtlarının özelliklerini (gürültü tabanı, bant genişliği) kolayca sunuyor. XLS-R çok çeşitli konuşmayla eğitildiği için bu tür kayıt koşullarına daha az bağlı bir temsil veriyor.
- **Kanıt (Faz 3B.5, In-the-Wild geliştirme yarısı, EER %):** lojistik regresyon alt 25,97, orta 15,71, üst 16,65, hepsi 17,09. Orta grupta SVM 15,14, XGBoost 17,63. Yalnızca öznitelik değişince aynı lojistik regresyonun AUC'si 0,92 oldu. LFCC'de gerçek dünyada ters çalışan SVM, XLS-R temsiliyle en iyi model oldu.
- **Gözlem:** Dev bütün gruplarda %0,6–0,9; dev'e bakılsaydı "hepsi" seçilirdi. Alt katmanlar ses dalgasına yakın bilgi taşıdığı için LFCC'nin sorununu kısmen paylaşıyor olabilir; bunu doğrudan ölçmedik.
- **Sınırlılık:** SVM, süre nedeniyle 76.140 kaydın sınıf oranı korunarak seçilen 20.000'iyle eğitildi. Lojistik regresyonla farkı 0,6 puan; kural gereği SVM seçildi.

## 21. Ses tarafının son modeli: XLS-R (orta katmanlar) + SVM

- **Karar:** Ses tarafının son modeli XLS-R orta katman temsili + SVM. İnce ayarlı XLS-R ikinci model olarak raporlanıyor.
- **Gerekçe:** Kural önceden konmuştu: In-the-Wild geliştirme yarısında en düşük EER. SVM %15,14, ince ayar %17,46 (en iyi epoch 5).
- **Kanıt (Faz 3B.8, tek ölçüm, EER %, AUC parantez içinde):**

  | Model | ASVspoof eval | In-the-Wild test (pencereli) |
  |---|---|---|
  | LFCC + lojistik regresyon | 24,42 | 27,58 (0,784) |
  | LFCC + SVM | 23,44 | 66,83 (0,281) |
  | CNN bozulmalı | 15,08 | 81,45 (0,116) |
  | **XLS-R + SVM** | **5,20** (0,988) | **12,55** (0,944) |
  | XLS-R ince ayar | 10,83 (0,963) | 12,79 (0,945) |

- **Gözlemler:**
  - Gerçek dünyadaki hata, önceki en iyi sonucun (%27,6) yarısından az. Literatürde yalnızca ASVspoof 2019 LA ile eğitilen XLS-R sistemleri In-the-Wild'da %7–11 bildiriyor; bizimki onlara yakın ama daha basit.
  - Test yarısında iki XLS-R modeli neredeyse aynı. Asıl fark ASVspoof eval'de: ince ayar A11'de %25,4, A10'da %30,9 (SVM'de %11,2 ve %19,0). 24 katmanın hepsini ASVspoof'a uydurmak, görülmemiş bazı saldırılarda genellemeyi azaltmış olabilir.
  - Eski modellerin zorlandığı A12, A13 ve A17'de XLS-R + SVM %0,1–2,9. A10 (WaveRNN) iki XLS-R modelinde de en zor saldırı.
  - İnce ayarda katman ağırlıkları neredeyse eşit kaldı (0,038–0,041; gruplar alt 0,320, orta 0,323, üst 0,317). 24 katmanın hepsi eğitildiği için katmanlar göreve uyum sağlıyor ve ağırlıklara gerek kalmıyor olabilir; bu sonuç karar 20'deki "orta katmanlar en iyi" bulgusunu ne doğruluyor ne çürütüyor.
- **Teşhis tekrarı (`03_ses_genelleme_teshisi.ipynb`, Faz 3B bölümü):** Karar 15'teki ters tahmin XLS-R ile kalktı. 0,5 eşiğinde "sahte" denilen In-the-Wild gerçekleri: CNN %97,5, XLS-R + SVM %17, ince ayar %1. LFCC + lojistik regresyonun %27,6'lık EER'ı yalnızca sıralamadan geliyor; o da gerçeklerin %91'ine "sahte" diyor. Kısayolun izi kalmış: gerçek kayıtlar içinde XLS-R + SVM'nin skoru gürültü tabanıyla artıyor (Spearman 0,43).
- **Eşik:** SVM'nin skorları eşiğin iki yanında dengeli (geliştirme yarısında EER eşiği 0,53); demoda 0,5 kullanılabilir. İnce ayarlı modelin skorları uçlarda ve sahtelerin üçte biri kadarına emin biçimde "gerçek" diyor; 0,5'te sahtelerin %42'sini kaçırıyor. Bu da SVM'yi son model olarak tutmak için ek bir neden.
- **Sınırlılıklar:** XLS-R + SVM'nin In-the-Wild temsilleri yalnızca pencereli çıkarıldı, "ilk 4 sn" ölçümü yok. SVM 20.000 kayıtla eğitildi. İnce ayar tek tohumla, 6 epoch eğitildi.
- **Not:** Aynı ölçümde Random Forest'ın In-the-Wild EER'ı %76,67 yerine %76,63 çıktı. Pencere ortalaması float32'de alınıyordu; Random Forest'ın çok sayıdaki eşit skorunun bir kısmının sırası değişti. Test kümesi ikinci kez kullanılmasın diye ölçüm tekrarlanmadı; fonksiyon düzeltildi (PLAN.md 3B.8).

## 22. GenVideo'da filigran ve siyah bantlar

- **Bulgu (`04_video_kesif.ipynb`):** Her grubun 300 videosunun ortalama karesine bakıldı; her videoda aynı yerde duran bir şey ortalamada keskin kalıyor. Bakılan kareler kırpılmış kareler, yani modelin gördüğü hâli.
  - **pika filigranı:** 768x768 videolarının sağ altında "PIKA LABS" yazısı var. 1.963 pika videosunun 325'inde (%16,6) bulundu (köşenin filigranla korelasyonu 0,5'ten büyük). Öteki çözünürlüklerde ortadan kırpma logoyu kesip atıyor. Öteki üreticilerde ve gerçeklerde filigran yok.
  - **Siyah bantlar** (üstte ya da altta en az 4 koyu satır): Celeb-DF'de %10–15 (gerçek ve sahtede benzer), GenVideo gerçeklerinde %11, üreticilerde %0–22. En sık Latte'de (%22); bantları da en kalın (üstte ve altta ~27 satır).
- **Karar (filigran):** Bütün videoların bütün tam karelerinde sağ alt 40x40 piksel siyaha boyanıyor (`video_veri.yaml` → `kareler.filigran_maskesi`, `kose_maskele`). Şeritler yeniden çıkarılmıyor; maske okunurken uygulanıyor. Yüz kırpıntılarına uygulanmıyor (yüz dalı yalnızca Celeb-DF ile eğitiliyor).
- **Gerekçe:** pika bir eğitim üreticisi. Filigran kalırsa model "sağ altta yazı varsa sahte" diye öğrenebilir; val'deki pika sonucu da olduğundan iyi görünür. Maske sınıfa bakmadığı için yeni bir ipucu yaratmıyor ve görüntünün yalnızca %3'ünü kapatıyor. Filigranın kapladığı alan defterde ölçüldü: 768x768 pika'ların ortalamasında satır 194–223, sütun 186–223 (harflerin çevresindeki bulanık geçişle); gereken kenar 38 piksel, maske 40 piksel.
- **Alternatifler:** Filigranlı pika videolarını çıkarmak (eşiğin altında kalan birkaç video gözden kaçabilirdi) ya da pika'yı tamamen çıkarmak (24 kare/sn olan tek üretici kaybolurdu). Yalnızca filigranlı videolara maske uygulamak ise siyah köşeyi yeni bir ipucuna çevirirdi.
- **Karar (bantlar):** Siyah bantlar maskelenmiyor. Gerçeklerde de var, yani "bant = sahte" diye basit bir ipucu yok. Yükseklikleri videodan videoya değiştiği için maskelemek de zor. Faz 6'daki biçim modeline (karar 17) "bant var mı, kaç satır" bilgisi eklenecek; Latte'nin kalın bantlarının bir ipucu olup olmadığı orada ölçülecek.

## 23. ZeroScope'taki bozuk videolar

- **Bulgu:** ZeroScope'un 1.991 videosunun 372'si 16x576 çözünürlükte, 320 kare, 40 sn ve ~23 kbps. Normal ZeroScope videoları 576x320 ya da 256x256. Eksenler geri çevrilince (kare, yükseklik, genişlik → genişlik, kare, yükseklik) doğal bir görüntü çıkıyor: 16 kare, 320x576. Ama görüntü gri (üç kanal aynı) ve renkleri ters çevrilmiş gibi. Videolar veri setinde bu hâliyle kaydedilmiş.
- **Karar:** Bu videolar kullanılmıyor. Kare çıkarmada zaten kısa kenarı 128'den küçük olduğu için atlanıyorlardı (`en_kucuk_kenar`).
- **Gerekçe:** Düzeltilseler de renk bilgisi kayıp ve sıkıştırma çok ağır. Teste, öteki videolarda olmayan bir görüntü türü girerdi. ZeroScope'ta 1.619 test videosu kalıyor; görülmemiş üretici testi için yeterli.

## 24. Frekans spektrumu ve çözünürlük

- **Bulgu (`06_video_frekans_analizi.ipynb`, yalnızca train ve val, grup başına 300 video):**
  - Ortalama spektrumlarda GAN'lardan ve yukarı örneklemeden beklenen ızgara biçiminde tepeler yok; farklar spektrumun geneline yayılmış. Kareler 224'e küçültülüp JPEG ile kaydedildiği için ince izler (varsa) silinmiş olabilir.
  - Celeb-DF'de sahteler yüksek frekanslarda biraz daha az enerji taşıyor (~−0,17 log güç). YouTube-real, Celeb-real'den bütün frekanslarda ~+0,3 daha keskin; yalnızca gerçek sınıfta olduğu için küçük bir biçim ipucu.
  - GenVideo'da aynı üreticinin farklı çözünürlükteki videoları birbirinden, gerçeklerle sahteler kadar farklı (pika: −0,85 ile +1,5). Yani spektrum farklarının önemli bir kısmı orijinal çözünürlükten ve boyutlandırmadan geliyor. Latte, tek çözünürlükte olmasına rağmen yüksek frekansta çok düşük enerjiyle (~−2) açık ara en farklı üretici.
- **Karar:** Spektrum öznitelikleri ve FFT baseline (5.1) olduğu gibi kullanılıyor; ama GenVideo'daki sonuçları biçim modeliyle (karar 17) birlikte yorumlanacak ve çözünürlüğe göre ayrı raporlanacak. Celeb-DF sonuçları Celeb-real ve YouTube-real için ayrı raporlanacak.
- **Gerekçe:** Bir FFT modelinin GenVideo'daki başarısı sahteliği değil çözünürlük farkını ölçüyor olabilir. Bunu ayırmanın yolu, yalnızca biçim bilgisiyle eğitilen modelle karşılaştırmak ve aynı çözünürlükteki videolarda ayrıca ölçmek.
- **Beklenti:** FFT baseline Celeb-DF'de zayıf olacak (tek öznitelikle AUC 0,56); GenVideo'da Latte ve biçim farkları yüzünden daha iyi görünecek.
- **Sonuç (Faz 5.1, val):** Beklenti tuttu. Celeb-DF'de en iyi model SVM, EER %41,7 (AUC 0,59), yani neredeyse şans. GenVideo'da en iyi model XGBoost, EER %25,0 (AUC 0,84); dört model arasındaki fark 2 puandan az, sınırı öznitelik çiziyor. En zor üretici pika (%34). GenVideo'da gerçek ve sahte videoların çözünürlükleri hiç örtüşmüyor; bu yüzden val'deki çözünürlük tablosu modelin çözünürlüğü mü üretimi mi öğrendiğini ayıramıyor. Celeb-DF'de (biçim aynı) neredeyse şans çıkması, GenVideo'daki başarının bir kısmının biçimden gelebileceğine işaret ediyor; Faz 6'daki biçim modeliyle karşılaştırılacak.

## 25. Video modelinin omurgası: CLIP + başlık

- **Karar:** Video tarafında öznitelik olarak dondurulmuş CLIP ViT-B/16'nın (OpenAI ağırlıkları, `ViT-B-16-quickgelu`) kare başına 512 boyutlu çıktısı kullanılıyor. Üstünde her çift için val'de seçilen başlık: yüz × Celeb-DF ve kare × Celeb-DF'de lojistik regresyon, kare × GenVideo'da tek gizli katmanlı MLP. Video skoru şimdilik kare skorlarının ortalaması (birleştirme 5.5'te).
- **Gerekçe:** Ses tarafındaki XLS-R kararıyla aynı fikir (karar 20): çok çeşitli veriyle önceden eğitilmiş bir temsil, elle tasarlanmış özniteliklerin (FFT) yakalayamadığını yakalıyor. Literatürde de dondurulmuş CLIP + doğrusal başlık, görülmemiş üreticilere iyi genelleyen bir yöntem (Ojha vd., 2023).
- **Kanıt (val EER, video düzeyinde):** Celeb-DF'de FFT %41,7 → CLIP %20,4 (yüz) ve %20,7 (kare). GenVideo'da FFT %25,0 → CLIP %1,1 (MLP) ve %2,1 (lojistik regresyon).
- **Dikkat:** GenVideo'daki %1–2 eğitimdeki üreticilerde ölçüldü. CLIP içeriği (çizgi film ya da grafik görüntü) ve biçimi (çözünürlük, siyah bant) de kodluyor; bu kadar düşük hata bunlardan da geliyor olabilir.
- **Görülmemiş üretici tahmini (PLAN.md 5.4b, test kümesine dokunmadan):** Eğitim üreticilerinden biri sırayla dışarıda bırakıldığında, dışarıdakinde EER ortalama %9 (lojistik regresyon 9,2, MLP 8,7); görülmüşlerde ~%1,4. SVD'de fark yok (%1,2–1,5), Latte'de büyük (%19). AUC yüksek kalıyor (0,89–0,998) ama 0,5 eşiğinde görülmemiş Latte videolarının yalnızca %23–30'u yakalanıyor: sıralama korunuyor, eşik kayıyor. SEINE ve ZeroScope için gerçekçi beklenti %5–20.
- **Sınırlılık:** Celeb-DF val kümesi küçük (309 video); iki başlık arasındaki 1–2 puanlık farklar anlamlı değil. YouTube-real en kolay grup; daha keskin olduğu ve yalnızca gerçek sınıfta bulunduğu için (karar 24) model bunu kullanıyor olabilir.

## 26. Video birleştirme ve kare dalının verisi

- **Karar:** Video skoru 16 kare skorunun medyanı. Son sistemde yüz dalı Celeb-DF ile eğitilen lojistik regresyon, kare dalı Celeb-DF ve GenVideo'yla birlikte eğitilen MLP; son skor iki dalın ortalaması. Yüz bulunamayan videoda yalnızca kare dalı kullanılıyor. Val'de Celeb-DF %20,37, GenVideo %1,85 EER (PLAN.md 5.5 ve 5.5b).
- **Gerekçe:** İlk denemede kare dalı yalnızca GenVideo ile eğitilmişti. Bu dal Celeb-DF'de neredeyse şans seviyesindeydi (EER %40,8) ve 0,5 eşiğinde Celeb-DF gerçeklerinin %68'ine "sahte" diyordu. GenVideo'nun gerçek videoları biçim olarak çok tek düze (karar 17); model "gerçek"i bu tür videoların görüntüsü olarak öğrenmiş görünüyor. Ses tarafında ASVspoof'un tek stüdyolu gerçekleriyle yaşanan sorunun aynısı (karar 15). İki veri setiyle birlikte eğitilen kare dalında gerçek sınıfı iki kaynaktan geliyor.
- **Kanıt (val EER, medyan):** Kare dalı tek başına Celeb-DF'de %40,8 → %22,7, GenVideo'da %1,1 → %1,2. İki dalın ortalamasıyla iki veri setinin ortalama EER'ı %12,1 → %11,1. Seçim, önceden yazılan kurala göre 3 kare başlığı × 4 birleştirme yöntemi arasından yapıldı. Doğrusal başlık iki veri setini birlikte ayıramadı (Celeb-DF %32,0).
- **Dikkat:** Birleşik eğitim deneyi, ilk birleştirmenin val sonucu görüldükten sonra tasarlandı. Test kümelerine dokunulmadı, ama val'de yapılan seçimlerin sayısı arttı (kare birleştirme yöntemi, 3 × 4 dal seçeneği); val sonuçları bu yüzden biraz iyimser. Son sistem Celeb-DF'de yüz dalının tek başına sonucundan hâlâ biraz kötü (%20,4 ve %19,1); fark 309 videoda anlamlı değil.
- **Açık sorun: eşik.** 0,5 eşiğinde Celeb-DF gerçeklerinin %48,6'sına yanlış alarm veriliyor, GenVideo'da %0,8. Tek bir eşik iki veri setine birden uymuyor. Muhtemel neden: birleşik eğitimde gerçek sınıfın yalnızca %7,5'i Celeb-DF'den, sahtelerin %33'ü. Demo için eşik ayrı bir adımda, kuralı önceden yazılarak seçilecek.
- **Güncelleme:** Yüz dalı ve dal birleştirmesi karar 27 ile değişti; kare dalı (iki veri setiyle eğitilen MLP) ve medyan geçerli.

## 27. Son video sistemi: iki dal da iki veri setiyle, logit skorlar, öğrenilen birleştirme ve eşik

- **Karar:**
  - İki dal da CLIP üzerinde MLP ve ikisi de Celeb-DF ile GenVideo'yla birlikte eğitiliyor: yüz dalı yüz kırpıntılarında, kare dalı tam karelerde.
  - Başlıkların skoru olasılık değil logit (float64).
  - Video skoru 16 kare logit'inin medyanı.
  - Son skor, val'de eğitilen küçük bir lojistik regresyon. Girdileri kare logit'i, yüz logit'i (yüz yoksa kare logit'i) ve yüzün olup olmadığı.
  - Karar eşiği logit 1,09 (olasılık 0,75).
  - Karar 26'daki yüz dalı ve ortalama bununla değişti (PLAN.md 5.5c, 5.5d, 5.5e).
- **Gerekçe:**
  - Celeb-DF ile eğitilen yüz dalı yalnızca yüz değiştirmeyi tanıyordu ve üretilmiş yüzlere "gerçek" diyordu. Ortalamayla birleşince yüzlü üretilmiş videoların skoru 0,5 civarına iniyordu. O sistem için seçilen eşikte (0,73) bu videoların yalnızca %6–11'i yakalanıyordu; yüzü olmayanların %96–100'ü.
  - EER eşikten bağımsız olduğu için bu sorunu göstermedi. Seçim ölçütü, tek bir eşikteki dengeli hataya çevrildi; eşik her video için çapraz doğrulamayla, o videoyu görmeden seçiliyor.
  - MLP olasılıkları float32'de tam 1,0'a yuvarlanıyordu: val'de GenVideo sahtelerinin 1.082 / 1.188'i, Celeb-DF sahtelerinin 121 / 165'i, Celeb-DF gerçeklerinin 14 / 144'ü. Bu videolar sıralanamadığı için eşik 0,9999995 çıkmıştı. Logit sıralamayı koruyor.
- **Kanıt (val):**
  - Eşikli dengeli hata (iki veri setinin ortalaması): karar 26'daki sistemde %16,32 (olasılıkla), son sistemde %11,05.
  - Seçilen eşikte, çapraz doğrulamayla: Celeb-DF'de yanlış alarm %11,8, yakalanan %71,5; GenVideo'da %0,8 ve %96,9.
  - Yüzlü üretilmiş videoların %94–97'si yakalanıyor (üreticiye göre).
  - Katların eşikleri 0,98–1,15 (logit); seçim kararlı.
- **Dikkat:**
  - Bu iki düzeltme val sonuçları görüldükten sonra yapıldı. Val'de yapılan seçimlerin sayısı arttı: kare yöntemi, 3 kare dalı, 3 yüz dalı × 4 birleştirme yöntemi ve eşik. Bu yüzden val sonuçları iyimser.
  - En iyi üç seçenek (öğrenilen, ortalaması, büyüğü) 0,25 puan içinde; kural öğreneni seçti.
  - Test kümelerine dokunulmadı. Sistem ve eşik Faz 6'da değiştirilmeden kullanılacak.
- **Sınırlılık:**
  - Eşik yanlış alarmı düşük tutuyor, ama Celeb-DF sahtelerinin ~%28'i kaçıyor.
  - MLP'ler Celeb-DF biçimindeki videolarda aşırı emin (val'deki Celeb-DF gerçeklerinin ortanca olasılığı 0,995); logit yalnızca sıralamayı koruyor.
  - Val'deki üreticiler eğitimdekilerle aynı; görülmemiş üreticilerde yakalama daha düşük olabilir (karar 25).
- **Güncelleme:** Başlıklar ve eşik karar 28 ile değişti (bozulmalı eğitim); yapı (iki dal, logit, medyan, öğrenilen birleştirme, eşik kuralı) aynı.

## 28. Video başlıklarının bozulmalı kopyalarla eğitilmesi

- **Karar:**
  - İki dal (yüz ve kare, ikisi de iki veri setiyle MLP) temiz train'e ek olarak train'in bir bozulmalı kopyasıyla eğitiliyor.
  - Bozulmalar: küçültüp yeniden büyütme (oran 0,4–0,8), Gauss bulanıklığı (σ 0,5–3), JPEG (kalite 30–100); her biri %50 olasılıkla.
  - Sistemin geri kalanı karar 27'deki gibi. Eşik yeniden seçildi: logit 0,68 (olasılık 0,66) (PLAN.md 5.2).
- **Gerekçe:**
  - Sosyal medyaya yüklenen videolar küçültülüyor, yeniden sıkıştırılıyor ve bulanıklaşıyor. Bunları görmeyen model, üretimin silinmiş izlerine güveniyor.
  - Ses tarafında aynı fikir işe yaramıştı (karar 16).
- **Kanıt (val, dengeli hata; eşik temiz val'de seçildi):**
  - Bozulmasız sistem bozulmuş videolarda belirgin kötüleşiyor: GenVideo'da %2,0'dan %12,1'e (EER %1,2 → %11,9), Celeb-DF'de %20,2'den %27,5'e.
  - Bozulmalı eğitimle bozulmuş videolarda GenVideo %4,7, Celeb-DF %22,4.
  - Temiz videolardaki bedel küçük: 11,05 → 11,36 (iki veri setinin ortalaması, çapraz doğrulama).
  - Seçim ölçütü (temiz ve bozulmuş val'in ortalaması) 15,41 → 12,46; kural önceden yazılmıştı.
- **Dikkat:**
  - Bozulma aralıkları literatürden alındı (Wang vd., 2020); val sonuçlarına bakılarak ayarlanmadı.
  - Bozulmalı val, temiz val'in aynı videolarının bozulmuş kopyası; öğrenilen birleştirici temiz val'de eğitildiği için küçük bir sızıntı var (birleştiricinin 4 parametresi var).
  - Eşik yalnızca temiz videolarla seçiliyor; gerçek dünyada da bozulmayı bilmeden uygulanacak.
- **Sınırlılık:**
  - Bozulmalar 224x224'lük kırpılmış karelere uygulanıyor; asıl videonun H.264 ile yeniden sıkıştırılmasının yaklaşık bir taklidi.
  - Çapraz doğrulamada katların eşikleri 0,43–0,93 arasında; seçim karar 27'dekinden daha az kararlı.
  - Celeb-DF'de yanlış alarm yükseldi (çapraz doğrulamada %11,8 → %20,8; Celeb-real'de %25,5), yakalanan da yükseldi (%71,5 → %79,4).
  - Yüzlü üretilmiş videolarda bozulmuş val'de yakalama biraz düştü (%92,5 → %89,1).

## 29. SBI denendi, kullanılmıyor

- **Karar:** Self-Blended Images (Shiohara ve Yamasaki, 2022) ile üretilen sahte yüzler son sisteme eklenmedi; yüz dalı karar 28'deki gibi kalıyor (PLAN.md 5.3).
- **Ne denendi:**
  - Celeb-DF train'indeki her gerçek video için iki SBI kopyası (biri ayrıca bozulmuş): yüz kareleri, hafifçe bozulmuş kendi kopyalarıyla ortadaki bulanık kenarlı bir elips içinde harmanlandı.
  - Kopyaya uygulananlar: renk, parlaklık, küçültme ya da keskinleştirme, küçük ölçek ve kayma. Değerler asıl yöntemdekilere yakın.
  - Yüz dalı bunlar da eklenerek yeniden eğitildi.
- **Kanıt (val):**
  - Seçim ölçütü (temiz ve bozulmuş val'in ortalaması, 5.2'nin kuralı) 12,46 → 13,27.
  - Celeb-DF EER 19,4 → 22,0; yüz dalı tek başına 21,7 → 24,9.
  - Örnekler gözle kontrol edildi; uygulama beklendiği gibi çalışıyor (`raporlar/grafikler/sbi_ornekleri.png`).
- **Yorum:**
  - Val'deki sahteler eğitimdekilerle aynı yöntemle yapılmış. Gerçek sahteleri gören bir modele yapay sahte eklemek, bu yöntemin kendi izlerine olan odağı dağıtmış olabilir.
  - SBI'ın asıl iddiası görülmemiş yüz değiştirme yöntemlerinde genelleme; val bunu ölçemiyor.
- **Sınırlılık:** Maske, yüz noktaları yerine ortadaki bir elips; gerçek yüz değiştirmenin sınırı yüz hatlarını izler. Asıl yöntemle birebir aynı değil.

## 30. EfficientNet karşılaştırması: kendi veri setinde çok iyi, son sisteme eklenmedi

- **Karar:** EfficientNet-B0 son sisteme eklenmedi; dondurulmuş CLIP'le karşılaştırma olarak raporlanıyor (PLAN.md 5.7). Üçüncü dal olarak eklenmesi "zaman kalırsa" listesinin başında.
- **Ne yapıldı:** ImageNet ağırlıklı EfficientNet-B0'ın bütün katmanları Celeb-DF train'in yüz kırpıntılarıyla eğitildi (15 epoch, en iyisi 12. epoch, Celeb-DF val'e göre). Aynı veriyle eğitilen CLIP yüz başlıklarıyla Celeb-DF val ve GenVideo val'de, aynı videolarda karşılaştırıldı.
- **Kanıt (video EER, val):**
  - Celeb-DF: EfficientNet %2,25 (AUC 0,996); CLIP + lojistik regresyon %19,1, CLIP + MLP %19,4.
  - GenVideo (eğitimde görülmedi): EfficientNet %49,7; CLIP başlıkları %46,5 ve %47,3. Hepsi şans düzeyinde.
- **Yorum:**
  - Celeb-DF'teki zayıflığın nedeni dondurulmuş temsil. Yüz değiştirmenin ince izlerini baştan sona eğitilen ağ yakalıyor, CLIP yakalamıyor.
  - Bu deneyde CLIP'in genelleme üstünlüğü görünmedi: başka bir sahte türüne (tamamen üretilmiş videoya) geçince ikisi de şansa düşüyor. Ojha vd.'nin (2023) bulgusu aynı türün farklı üreticileri arasında; buradaki geçiş daha zor.
  - Son sistemi iki veri setiyle eğitme kararını (26, 27) destekliyor: tek veri setiyle eğitilen her yüz modeli öteki türde çöküyor.
- **Neden eklenmedi (şimdilik):**
  - Celeb-DF test kümesi aynı veri setinden; kazanç orada büyük görünür ama veri setine özgü izlerden de gelebilir. Literatürde Celeb-DF ya da FF++ ile eğitilen CNN'ler başka yüz değiştirme veri setlerinde sert düşüyor.
  - Eklemek birleştiriciyi ve eşiği yeniden seçmeyi, tahminciyi ve demoyu değiştirmeyi gerektiriyor (3–4 saat); zorunlu işlerden (gerçek dünya kümesi, Faz 6) sonra.
- **Sınırlılık:** Seçim Celeb-DF val'de yapıldı (%2,25 biraz iyimser); Celeb-DF val küçük (144 gerçek). Aynı türdeki veri setleri arası genelleme ölçülmedi.


## 31. GenVideo'da hedef: görülmemiş üreticiler

- **Karar:** GenVideo tarafındaki iyileştirmeler val'deki (görülmüş üreticili) sonuçla değil, son sistemin bütün parçalarıyla yapılan "üretici dışarıda" ölçümüyle seçiliyor (PLAN.md 5.8). Sıra: başlangıç ölçümü, eşik ve kalibrasyon, CLIP ara katmanları, zamansal başlık, daha fazla üretici, ViT-L/14. Bu işler Faz 6'dan önce yapılıyor; artık "zaman kalırsa" değil.
- **Bulgu (sorunun yeri):**
  - Son sistem GenVideo val'de iyi (yüz dalı EER %0,64; sistemde yanlış alarm %0,9, yakalanan %96,9). 5.7'deki %46–50 yalnızca Celeb-DF ile eğitilen yüz modellerine ait.
  - Ama val'deki üreticiler eğitimdekilerle aynı. Bir üretici dışarıda bırakılınca EER ortalama ~%9, Latte'de %19 (PLAN.md 5.4b). AUC yüksek kalıyor (0,89–0,998), eşikte yakalanan pay düşüyor (görülmemiş Latte'de 0,5'te %23–30).
  - Gerçek dünyadaki üretilmiş videolar görülmemiş üreticilerden geliyor. Asıl iyileştirilmesi gereken sayı bu.
- **Kök nedenler (tahmin, deneylerle sınanacak):** eğitimde yalnızca 4 üretici; dondurulmuş CLIP'in yalnızca son katmanı (anlamı kodluyor, düşük düzeyli izleri değil); kareler arası ilişkinin hiç kullanılmaması; eşiğin görülmüş üreticilere göre seçilmesi.
- **Kurallar (ölçümden önce):**
  - Birincil ölçüt: dört katın ortalama görülmemiş EER'ı. Değişiklik ancak bunu en az 1 puan düşürürse alınır.
  - Koruma: Celeb-DF val dengeli hatası (çapraz doğrulama) 2 puandan, GenVideo görülmüş val dengeli hatası 1 puandan fazla kötüleşirse değişiklik alınmaz.
  - Yeni üreticiler eklenince karşılaştırma eski dört katta yapılır (yeni üreticiler her katta eğitimde).
  - SEINE ve ZeroScope Faz 6'ya kadar açılmaz.
- **Gerekçe:**
  - %1–2'lik val sonucu ezberin de payını taşıyor; onu iyileştirmeye çalışmak gerçek dünyaya bir şey katmaz.
  - 5.4b eski kurguyla (yalnızca GenVideo, bozulmasız kare başlığı) yapıldı. Son sistemin görülmemiş üreticideki başarısı bilinmiyor; önce o ölçülmeli.
- **Yapılmayanlar:** Kareleri kendi çözünürlüğünde kırpmak (çözünürlük sınıfla örtüşüyor, karar 17 ve 24), FFT özniteliklerini eklemek (GenVideo'daki başarısı büyük ölçüde çözünürlükten), daha fazla gerçek video (görülmemiş sahteleri yakalamayı değil, yanlış alarmı etkiler).
- **Dikkat:**
  - Zamansal başlıkta biçim tuzağı var: GenVideo sahtelerinin çoğu 7–8 kare/sn; kaynak kare 16'dan azsa şeritte aynı kare tekrar ediyor, gerçeklerde etmiyor. Tekrarlar sayılmadan zamansal başlık eğitilmez.
  - Test üreticileriyle aynı temel modelden türeyen bir üretici eğitime girerse test görülmemiş olmaktan çıkar (ZeroScope ve I2VGen-XL aynı ekipten). Bu yüzden I2VGen-XL en sonda; eklenirse raporda yazılır.
  - Val'de yapılan seçim sayısı artıyor; raporda belirtilecek.
- **Başlangıç ölçümü (5.8a, 24 Aralık):** Son sistemle görülmemiş üretici ortalaması %7,54 (Latte 16,40, pika 6,61, OpenSora 5,87, SVD 1,26); AUC ortalama 0,970. Son sistemin eşiğinde görülmemiş sahtelerin ortalama %61'i yakalanıyor, Latte'nin %11,8'i. Sıralama iyi, eşik değil; bu yüzden 5.8b (eşik ve kalibrasyon) önemli.
- **Skorların incelenmesi ve plan değişikliği (25 Aralık):**
  - Model "gerçek" sınıfını büyük ölçüde "GenVideo'nun gerçek videosu" olarak öğrenmiş: val'de kare dalı logit'inin ortancası GenVideo gerçeklerinde −90,6, Celeb-DF gerçeklerinde +1,5. Görülmemiş sahteler Celeb-DF gerçeklerine karşı ortalama EER %32,2, AUC 0,712 (GenVideo gerçeklerine karşı %7,5 ve 0,970); Latte'de AUC 0,324. Yalnızca yüzlü videolarla da aynı. %7,54 iyimser.
  - **5.8b iptal:** Eşik kuralı görülmemiş skorlarla da ~0,95'i seçiyor (Celeb-DF belirliyor); eşiği düşürmek Celeb-DF'te yanlış alarmı hızla artırıyor (eşik 0'da %39). Dal başına Platt ölçeklemesi doğrusal birleştiricinin önünde etkisiz; önerim yanlıştı.
  - **Kural eki (hiçbir aday ölçülmeden):** Görülmemiş sahtelerin Celeb-DF gerçeklerine karşı EER'ı ikinci koruma ölçütü; 2 puandan fazla kötüleştiren değişiklik alınmaz.
  - **Düzeltme:** "Daha fazla gerçek video görülmemiş sahteleri yakalamayı etkilemez" demiştim. Aynı kaynaktan videolar için doğru; farklı kaynaklardan gerçek videolar büyük ihtimalle çok işe yarar (PLAN.md 5.8g).
  - **Sıra:** 5.8e (yeni üreticiler), sonra 5.8c, 5.8d. Yeni üreticiler eklenirken eski videoların bölümleri korunuyor (eski bölme kodu 2.020 eski videonun yerini değiştirecekti).
- **26 Aralık:**
  - **Yeni başlangıç sayısı:** Yeni üreticiler (VideoCrafter, DynamiCrafter, SD) eklendikten sonra öznitelik dosyaları baştan çıkarıldı. Yeni üreticiler hariç tutularak ölçülen görülmemiş üretici ortalaması %7,98 (5.8a'da %7,54). pika katı birebir aynı çıktı, öteki katlar 0,1–1,3 puan oynadı; MLP'nin sonucu öznitelikteki çok küçük farklara bile duyarlı. Ortalamadaki oynama (0,44 puan) 1 puanlık seçim kuralının altında.
  - **Kare tekrarı:** SD videolarının %97'sinde şeritte aynı kare art arda geliyor (saniyede 4 kare), gerçeklerde %5,3. VideoCrafter ve DynamiCrafter'da tekrar yok. Bugünkü sistem kareleri tek tek skorladığı için etkilenmiyor.
  - **5.8d ertelendi:** Kareler arasındaki süre de sınıfla ilişkili (pencere gerçeklerde 2–4 sn, sahtelerde çoğunlukla videonun tamamı, ~2 sn). Zamansal başlık bunu ve kare tekrarını kısayol olarak öğrenebilir; karıştırma kontrolü bunu yakalamaz. Şeritler sabit zaman aralığıyla yeniden çıkarılmadan yapılmayacak.
  - **5.8g öne alındı:** Asıl darboğaz gerçek videoların kaynağı olduğu için önce teşhis: eğitimde hiç kullanılmayan MSR-VTT'nin (YouTube'dan 10.000 klip) gerçeklerine karşı ölçüm. Görülmemiş sahteler MSR-VTT'ye karşı GenVideo gerçeklerine karşı olduğundan en az 5 puan kötüyse ya da MSR-VTT'de eşikte yanlış alarm %10'dan fazlaysa Kinetics-400'den gerçek videolar eğitime eklenir. O adımda birincil ölçüt MSR-VTT'ye karşı EER; değişiklik en az 2 puan iyileştirmeli, 5.8'in korumaları ve 5.8a'nın birincil ölçütü (2 puan) geçerli. Kurallar ölçümden önce PLAN.md 5.8g'ye yazıldı.
  - **Sınırlılık:** MSR-VTT ve Kinetics ikisi de YouTube'dan. MSR-VTT seçimde kullanıldığı için val sayılır.
  - **MSR-VTT sonucu:** Görülmemiş sahteler MSR-VTT gerçeklerine karşı ortalama %23,82 EER ile ayrılıyor (AUC 0,817); GenVideo gerçeklerine karşı %7,98. Latte'de AUC 0,565, neredeyse rastgele. Görülmüş sahteler bile MSR-VTT'ye karşı %5,55 (GenVideo'ya karşı %1,48). Eşikte MSR-VTT gerçeklerinin %11,5'i sahte sayılıyor (GenVideo %0,8, Celeb-DF %27,1). İki kural da tetiklendi; Kinetics-400 adımına geçildi. Bu, modelin "gerçek" sınıfını GenVideo gerçeklerinin kaynağı olarak öğrendiğini ve sorunun yalnızca Celeb-DF'ye özgü olmadığını gösteriyor.
  - **Kinetics'in verisi ölçümden önce sabitlendi:** train arşivlerinden part_0–part_6'daki okunabilen bütün klipler. Alınması için MSR-VTT'ye karşı EER en az 2 puan iyileşmeli (%21,82 ya da daha iyi); korumalar PLAN.md 5.8g'de sayılarla yazılı.
  - **Kinetics alınmadı.** 6.957 klip (train 5.913, val 1.044) eğitime eklendi. MSR-VTT'ye karşı EER %23,82'den %23,18'e indi; bu gürültü düzeyinde ve kural 2 puan istiyordu. İki koruma da aşıldı: görülmemiş sahteler GenVideo gerçeklerine karşı %7,98 → %10,87, Celeb-DF gerçeklerine karşı %33,67 → %41,57. MSR-VTT'de eşikteki yanlış alarm yarıya indi (%11,5 → %5,5), ama görülmemiş sahteler de gerçek tarafına kaydı (en çok Latte: %17,7 → %26,3). Yani yeni kaynak gerçekleri daha gerçek gösterdi, ama ayrımı iyileştirmedi. Son sistem değişmedi. Sınırlılık: model gerçek videoların kaynağını tanıyor ve tek bir ek kaynak bunu düzeltmiyor; bunu gerçek dünya kümesi ölçecek.
- **27 Aralık, yeni üreticiler alındı (plandan sapma):**
  - VideoCrafter, DynamiCrafter ve SD eğitime girince görülmemiş üretici ortalaması %7,98'den %7,24'e indi. 5.8'in kuralı en az 1 puan istiyordu; bu 0,74 puan.
  - Kaynaktan bağımsız ölçümler çok daha fazla iyileşti: görülmemiş sahteler Celeb-DF gerçeklerine karşı %33,67 → %25,57, MSR-VTT gerçeklerine karşı %23,82 → %19,07. İkisi de dört katın dördünde iyileşti. Eşikte Celeb-DF gerçeklerinde yanlış alarm %27,1'den %13,9'a, eşikte yakalanan görülmemiş sahte %59,6'dan %66,7'ye.
  - Karar sonuçlar görüldükten sonra verildi: birincil ölçüt GenVideo gerçeklerinin kaynağını tanımayı da ödüllendiriyor (5.8a, 5.8g), kaynaktan bağımsız ölçümler ise gürültünün çok üstünde iyileşti. Val'de bir seçim daha yapılmış oldu; raporda böyle yazılır. Test kümelerine dokunulmadı.
  - Yorum: Daha çok üretici görmek modelin "sahte" kavramını genişletti; bu da gerçek videoları kaynağından tanımaya daha az dayanmasını sağladı. Kinetics'in (yeni bir gerçek kaynak) yapamadığını yeni sahte kaynaklar yaptı.
- **27 Aralık, yeni seçim kuralı (5.8c'den önce):** Birincil ölçüt artık görülmemiş sahtelerin üç gerçek kaynağa (GenVideo, Celeb-DF ve MSR-VTT gerçekleri) karşı EER ortalaması. Bir değişiklik bunu en az 1 puan iyileştirmeli ve üç ölçümden hiçbirini 2 puandan fazla kötüleştirmemeli; Celeb-DF ve görülmüş korumaları sürüyor. Gerekçe: eski birincil ölçüt GenVideo gerçeklerinin kaynağını tanımayı da ödüllendiriyordu (5.8a, 5.8g, 5.8e). Kural ölçümden önce PLAN.md 5.8c'ye yazıldı.
- **28 Aralık, CLIP'in orta blokları alındı (5.8c):**
  - Bellek yüzünden bloklar yan yana değil, gruplar hâlinde alındı: her bloğun CLS çıktısı normalize edilip grubun ortalaması (768 boyut). Üç grup ölçüldü: alt (1–4), orta (5–8), üst (9–12); iki dal da aynı grubu kullanıyor.
  - Birincil ölçüt (başlangıç 17,29): alt 16,67 (geçmedi; Celeb-DF koruması da aşıldı), orta 12,47, üst 14,54. Kurala göre orta alındı.
  - Orta grupla: görülmemiş sahteler GenVideo gerçeklerine karşı %7,24 → %5,55, Celeb-DF gerçeklerine karşı %25,57 → %21,22, MSR-VTT'ye karşı %19,07 → %10,65. Celeb-DF EER %18,84 → %12,92 (şimdiye kadarki en büyük Celeb-DF iyileşmesi). Eşikte Celeb-DF gerçeklerinde yanlış alarm %13,9 → %5,6.
  - Ses tarafındaki bulguyla aynı: orta katmanlar en iyi (karar 20). Son katman daha çok içeriği, alt bloklar fazla düşük düzeyli bilgiyi taşıyor olabilir. Ara katmanların kaynağı daha iyi tanıyacağı kaygısı (PLAN.md 5.8c) gerçekleşmedi: kaynaktan bağımsız ölçümler de iyileşti.
  - Sınırlılık: Latte hâlâ Celeb-DF gerçeklerine karşı ayrılmıyor (%60). Seçim val'de; MSR-VTT de seçimde kullanıldığı için val sayılıyor.
- **28 Aralık, son sistem yeniden kuruldu:** iki dal CLIP'in orta bloklarıyla (5–8) ve yedi eğitim üreticisiyle yeniden eğitildi; kurgu aynı (medyan, öğrenilen birleştirici), eşik 5.5c'nin kuralıyla yeniden seçildi: logit 0,185 (eskisi 0,685). Val'de çapraz doğrulamalı eşikle ortalama dengeli hata %11,4'ten %6,7'ye indi (Celeb-DF yanlış alarm %20,8 → %13,2, yakalanan %79,4 → %87,3; GenVideo yakalanan %96,9 → %99,6); bozulmalı val'de %13,6 → %11,4. Sistemin özniteliği `video_clip.yaml`'da (`birlestirme.oznitelik`) ve eşik kaydında; demo ölçülen sistemle birebir aynı (`tahmin_kontrol.py`, fark 0). Eski başlıklar ve eşik kaydı silinmedi, yeni başlıkların adı `_clip_ara_orta` ile bitiyor.
- **Sınırlılık:** Üretici dışarıda ölçümü yalnızca 2023–2024 üreticileri arasında. Bugünkü üreticilerde ne olduğunu yalnızca gerçek dünya kümesi söyleyebilir (Deepfake-Eval'e erişim reddedildi, karar 32). Sonuç karar 33'te.

## 32. Deepfake-Eval-2024 çıkarıldı

- **Karar:** Deepfake-Eval-2024 test kümelerinden çıkarıldı. Gerçek dünya testi yalnızca kendi topladığımız kümeyle yapılıyor.
- **Neden:** Erişim başvurusu (13 Aralık) 29 Aralık'ta reddedildi; neden bildirilmedi. Veri setinin sayfasına göre yanıtlar sonradan düzenlenemiyor, yeniden başvuru yolu yok. Dosyaları erişimi olan birinden almak yazarların kararının etrafından dolanmak olurdu; bu yol kullanılmadı.
- **Sonuç:** Gerçek dünya kümesinin önemi arttı; küme kapatılmadan önce en az 40 videoya tamamlanıyor. Ses tarafında In-the-Wild dışında ikinci bir gerçek dünya testi yok. Raporda sınırlılık olarak yazılıyor (PLAN.md 4.1).

## 33. Video test sonuçları: kendi veri setlerinde iyi, gerçek dünyada şansa yakın

- **Ölçüm (2 Ocak, bir kez; PLAN.md 6.1):** Son sistem ve eşik değiştirilmeden. Celeb-DF test EER %17,4 (AUC 0,91); GenVideo testi (görülmemiş SEINE ve ZeroScope) %2,4 (AUC 0,996); kendi gerçek dünya kümemiz (40 video) %40,0 (AUC 0,58; bootstrap %95 aralığı 0,39–0,76). Eşikte gerçek dünyada yanlış alarm %15, yakalanan %25.
- **GenVideo sonucu çekinceli:** yalnızca biçim bilgisiyle çalışan model GenVideo testini de %0 EER ile ayırıyor (karar 17). Bu sonuç sistemin üretimi tanıdığını göstermiyor.
- **Gerçek dünyada ne oldu:** Üreticilerin resmi sayfalarından gelen 5 sahtenin 5'i yakalandı; YouTube'dan gelen 15 sahtenin hiçbiri. Sora'nın 5 videosu ve 5 yüz manipülasyonu kaçtı. Yüzü olan videolarda yüz dalı tek başına daha iyi (AUC 0,74).
- **Yorum (tahmin, kontrol edilmedi):** Model platform sıkıştırmasından geçmiş videoyu "gerçek" sayıyor. Eğitimdeki gerçekler video platformlarından, sahteler üreticilerin ham çıktılarından geliyor. Val'deki "gerçek videoları kaynağından tanıma" bulgusu (karar 31) gerçek dünyada da görüldü. Kümede platform ile resmi/sosyal ayrımı örtüştüğü için etki kesin olarak ayrılamıyor.
- **Sonuç:** Rapor bu sonucu olduğu gibi verir. Sistem değiştirilmedi. Sonraki iş için en umut verici yol, eğitimde sahte videoları da platform sıkıştırmasından geçirmek ya da sosyal medyadan toplanmış sahtelerle eğitmek (gerçek dünya kümesi test için ayrıldığı için eğitimde kullanılmaz).
- **Sınırlılık:** 40 video az; alt gruplardaki sayılar (ör. Sora 5, yüz 5) tek tek örnek düzeyinde. Küme 1 Ocak'ta kapatıldı, sonuçlar görüldükten sonra değiştirilmedi.
