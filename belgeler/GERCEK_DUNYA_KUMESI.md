# Gerçek Dünya Test Kümesi: Toplama Yönergesi

Bu küme, video modellerinin internette dolaşan videolarda nasıl çalıştığını ölçmek için toplanıyor (`PLAN.md` Bölüm 3). **Yalnızca test için kullanılır; eğitimde, model seçiminde ya da eşik ayarında asla kullanılmaz.** Faz 6'da bir kez ölçülür.

---

## 1. Hedef

- **Sayı:** En az 40, hedef 60–100 video. Yaklaşık yarısı gerçek, yarısı sahte.
- **Sahtelerin türü:** İkisi de olsun, mümkünse yarı yarıya:
  - **Tamamen üretilmiş:** metinden ya da fotoğraftan yapay zekâyla üretilmiş videolar (Sora, Veo, Kling, Runway, Pika, Hailuo vb.).
  - **Yüz manipülasyonu:** yüz değiştirme ya da dudak senkronu (ör. bir siyasetçiye ya da ünlüye söylemediği bir şeyi söyletmek).
- **Gerçeklerin seçimi:** Sahtelerle **aynı tür içerikten** seçilir. Sahtelerde konuşan bir insan varsa gerçeklerde de konuşan insanlar olsun; sahtelerde doğa ya da hayvan varsa gerçeklerde de. Böylece model içerikten (ör. "çizgi film = sahte") değil sahtelikten ölçülür (`04_video_kesif.ipynb`). Gerçekler de sahteler gibi sosyal medyadan alınır; ikisi de aynı platform sıkıştırmasından geçmiş olur.
- **Süre:** 3 saniye ile birkaç dakika arası. Model videodan 2–4 saniyelik bir pencere alıyor; çok uzun videolar sorun değil, ama sahte kısmı videonun yalnızca bir anıysa o kısım ayrıca kesilip kaydedilir.

## 2. Nereden bulunur

**Sahte videolar:**
- **Üreticilerin tanıtım sayfaları ve resmi hesapları:** OpenAI Sora, Google Veo, Kling, Runway, Pika, Hailuo (MiniMax). Etiketi kesin olan en kolay kaynak; ama bunlar en iyi örneklerden seçilmiş "vitrin" videoları. Sahtelerin en fazla üçte biri buradan alınır.
- **Doğrulama siteleri:** Teyit.org ve Doğruluk Payı ("yapay zekâ", "deepfake" aramaları), AFP Doğrulama (Türkçe bölümü var), Reuters Fact Check, Snopes. Yazıda sahte videonun kendisi ya da paylaşıldığı adres oluyor. Yüz değiştirme ve dudak senkronu örnekleri için en iyi kaynak.
- **YouTube, TikTok, Instagram:** Platformun "yapay zekâ ile üretildi / değiştirildi" etiketi olan ya da yapımcısının açıklamada yapay zekâyla yaptığını yazdığı videolar. Gerçek dünyadaki sıkıştırmayı en iyi bunlar temsil ediyor.

**Gerçek videolar:**
- **Haber ajanslarının ve kurumların resmi kanalları:** AA, TRT Haber, BBC, Reuters, bakanlıkların ve belediyelerin hesapları. Konuşan insan videoları için.
- **2022 öncesi videolar:** Herhangi bir güvenilir kanaldan; tarih kendisi kanıt.
- **Wikimedia Commons:** Kaynağı ve lisansı belli gerçek videolar; sokak, doğa ve hayvan sahneleri için. Sahtelerdeki doğa ve hayvan videolarının karşılığını bulmayı kolaylaştırır.

## 3. Etiket kuralları

Etiketin **kesin** olması, sayıdan önemli. Emin olunmayan video alınmaz.

**Sahte sayılır, eğer:**
- Yapımcısı yapay zekâyla üretildiğini açıkça söylemişse (video açıklaması, kanal adı, "#AI", platformun "yapay zekâ ile üretildi" etiketi), ya da
- Bir doğrulama kuruluşu (Teyit.org, Doğruluk Payı, AFP Doğrulama, Snopes, Reuters Fact Check vb.) sahte olduğunu yazmışsa.

**Gerçek sayılır, eğer:**
- Güvenilir bir haber kuruluşunun ya da kişinin/kurumun kendi resmi hesabının yayınıysa, ya da
- Bir doğrulama kuruluşu gerçek olduğunu yazmışsa, ya da
- Video, gerçekçi yapay zekâ videolarının yaygınlaşmasından önce (2022'den önce) yayınlanmışsa.

Kanıt sayfasının adresi tabloya yazılır. Etiketi yalnızca "bana sahte gibi geldi" diye vermek **yasak**: bu, kümeyi kendi gözümüzün yanılgılarıyla doldurur.

## 4. Dikkat edilecekler

- **Özel kişiler yok.** Yalnızca kamuya açık hesaplardan, kamuya mal olmuş kişilerin ya da kimliği belirsiz sahnelerin videoları. Özel bir kişiyi hedef alan sahte videolar alınmaz.
- **Videolar repoya girmez.** Dosyalar yalnızca bilgisayarda, `veri/ham/gercek_dunya/` altında durur (`.gitignore` bunu zaten dışarıda bırakıyor). Repoya yalnızca tablo girer; tabloda video değil, adresi var.
- **Orijinal dosya tercih edilir.** Ekran kaydı videoyu bir kez daha sıkıştırır ve kenarlara arayüz öğeleri ekler. Mümkünse videonun kendisi indirilir (platformun indirme düğmesi ya da yt-dlp gibi bir araç; platformun kullanım koşullarına dikkat).
- **Filigranlar not edilir, kesilmez.** Gerçek dünyada sahte videoların bir kısmında üretici logosu (Sora, Veo vb.) var; bu da gerçek dünyanın bir parçası. Tabloya filigranın olup olmadığı ve nerede olduğu yazılır; Faz 6'da filigranlı ve filigransız videolar ayrı raporlanır.
- **Kümeye modelin sonucuna bakarak video eklenmez ya da çıkarılmaz.** Küme Faz 5 bitmeden kapatılır ve sonra değiştirilmez. Model "kolay" videolarda iyi, "zor"larda kötü diye seçim yapılırsa ölçüm anlamını yitirir.

## 5. Kayıt

1. Video `veri/ham/gercek_dunya/` klasörüne `gd_001.mp4`, `gd_002.mp4`, ... adıyla kaydedilir (numara sırayla; uzantı neyse o kalır).
2. `veri/bolumler/gercek_dunya.csv` tablosuna bir satır eklenir. Tablo Excel'de açılıp doldurulabilir; kaydederken biçim olarak **CSV UTF-8** seçilir. Türkçe ayarlı Excel sütunları noktalı virgülle ayırabilir; sorun değil, tabloyu okuyacak script ikisini de tanıyacak. Excel açılışta bütün başlıkları tek sütunda gösterirse: Veri → Metni Sütunlara Dönüştür → ayırıcı olarak virgül.

| Sütun | Ne yazılır | Örnek |
|---|---|---|
| `dosya_id` | Dosya adı, uzantısız | `gd_001` |
| `etiket` | 0 = gerçek, 1 = sahte | `1` |
| `sahte_turu` | `gercek`, `uretilmis` ya da `yuz` | `uretilmis` |
| `uretici` | Biliniyorsa üretici (Sora, Veo, Kling...), yoksa `bilinmiyor`; gerçeklerde boş | `Veo` |
| `icerik` | Kısa içerik türü: `konusan_kisi`, `sokak`, `doga`, `hayvan`, `cizgi`, `diger` | `konusan_kisi` |
| `platform` | Alındığı yer | `YouTube` |
| `kaynak_adresi` | Videonun adresi | `https://...` |
| `yayin_tarihi` | Yayın tarihi (YYYY-AA-GG; bilinmiyorsa boş) | `2026-03-14` |
| `etiket_gerekcesi` | Etiketin neye dayandığı, tek cümle | `Yapımcı açıklamada Veo ile üretildiğini yazmış` |
| `kanit_adresi` | Gerekçeyi gösteren sayfa (doğrulama yazısı, açıklama vb.) | `https://...` |
| `filigran` | `yok`, ya da varsa yeri ve ne olduğu | `sag_alt: Veo` |
| `not` | İsteğe bağlı (ör. "videonun 0:12–0:20 arası kesildi") | |
| `eklenme_tarihi` | Satırın eklendiği gün | `2026-12-19` |

## 6. Kontrol listesi (küme kapatılmadan önce)

- [ ] En az 40 video; gerçek ve sahte sayıları birbirine yakın
- [ ] Sahtelerde iki tür de var (üretilmiş ve yüz)
- [ ] Gerçekler ve sahteler içerik türü bakımından dengeli (`icerik` sütunu)
- [ ] Her satırda etiket gerekçesi ve kanıt adresi dolu
- [ ] `veri/ham/gercek_dunya/`'daki dosya sayısı tablodaki satır sayısına eşit
- [ ] Tablo commit'lendi; bundan sonra değiştirilmiyor
