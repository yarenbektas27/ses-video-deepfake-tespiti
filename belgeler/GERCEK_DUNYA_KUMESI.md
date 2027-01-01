# Gerçek Dünya Test Kümesi: Toplama Yönergesi

Bu küme, video modellerinin internette dolaşan videolarda nasıl çalıştığını ölçmek için toplanıyor (`PLAN.md` Bölüm 3). **Yalnızca test için kullanılır; eğitimde, model seçiminde ya da eşik ayarında asla kullanılmaz.** Faz 6'da bir kez ölçülür.

---

## 1. Hedef

- **Sayı:** En az 40, hedef 60–100 video. Yaklaşık yarısı gerçek, yarısı sahte.
- **Sahtelerin türü:** İkisi de olsun, mümkünse yarı yarıya:
  - **Tamamen üretilmiş:** metinden ya da fotoğraftan yapay zekâyla üretilmiş videolar (Sora, Veo, Kling, Runway, Pika, Hailuo vb.).
  - **Yüz manipülasyonu:** yüz değiştirme ya da dudak senkronu (ör. bir siyasetçiye ya da ünlüye söylemediği bir şeyi söyletmek).
- **Gerçeklerin seçimi:** Sahtelerle **aynı tür içerikten** seçilir. Sahtelerde konuşan bir insan varsa gerçeklerde de konuşan insanlar olsun; sahtelerde doğa ya da hayvan varsa gerçeklerde de. Böylece model içerikten (ör. "çizgi film = sahte") değil sahtelikten ölçülür (`04_video_kesif.ipynb`). Gerçekler de sahteler gibi sosyal medyadan alınır; ikisi de aynı platform sıkıştırmasından geçmiş olur.
- **Platform ve kodek dengesi:** İki sınıf da birden fazla platformdan toplanır. Platformlar videoları farklı kodeklerle ve farklı sıkıştırmayla veriyor (üreticilerin sayfaları çoğunlukla WebM/VP9; TikTok'un indirme düğmesiyle alınan videolar H.264 çıktı; YouTube'un mp4 sürümleri de çoğunlukla H.264). Kodek aynı olsa bile platformun sıkıştırması ve filigranı videoda iz bırakır. Sahteler bir platformdan, gerçekler başka bir platformdan gelirse kodek sınıfla örtüşür ve model sahteliği değil kodeği ölçebilir; GenVideo'daki biçim tuzağının aynısı (`KARARLAR.md` 17). `araclar/gercek_dunya_kontrol.py` platform ve kodek dağılımını sınıflara göre gösterir.
- **Süre:** 3 saniye ile birkaç dakika arası. Model videodan 2–4 saniyelik bir pencere alıyor; çok uzun videolar sorun değil. Sahte kısım videonun yalnızca bir anıysa video kesilmez; o kısmın saniyeleri `aralik` sütununa yazılır (5. bölüm, Tablo).

## 2. Nereden bulunur

**Sahte videolar:**
- **Üreticilerin tanıtım sayfaları ve resmi hesapları:** Google Veo, Kling, Runway, Hailuo (MiniMax), Luma; OpenAI'ın Sora tanıtım sayfası (Sora 26 Nisan 2026'da kapatıldı, sayfadaki videolar duruyor). Etiketi kesin olan en kolay kaynak; ama bunlar en iyi örneklerden seçilmiş "vitrin" videoları. **En fazla 5 video** buradan alınır ve en az üç farklı üreticiden olur. Pika alınmaz ya da en fazla bir tane alınır: pika eğitim verisinde (GenVideo) var, bu küme ise görülmemiş üreticileri ölçmeli. Hazır şablonlarla (bir fotoğraf yükleyip video üreten) yapılmış örnekler ve çoğu hareketsiz fotoğraflardan oluşan videolar az tutulur.
- **Doğrulama siteleri:** Teyit.org ve Doğruluk Payı ("yapay zekâ", "deepfake" aramaları), AFP Doğrulama (Türkçe bölümü var), Reuters Fact Check, Snopes. Yazıda sahte videonun kendisi ya da paylaşıldığı adres oluyor. Yüz değiştirme ve dudak senkronu örnekleri için en iyi kaynak.
- **YouTube, TikTok, Instagram:** Platformun "yapay zekâ ile üretildi / değiştirildi" etiketi olan ya da yapımcısının açıklamada yapay zekâyla yaptığını yazdığı videolar. Gerçek dünyadaki sıkıştırmayı en iyi bunlar temsil ediyor.
- **Reddit:** Yalnızca paylaşanın videoyu kendisinin yaptığını ve kullandığı aracı yazdığı gönderiler (ör. r/aivideo). Başkasının videosunu yeniden paylaşan gönderiler alınmaz; yalnızca "AI" konulu bir topluluğa konmuş olmak kanıt sayılmaz. Gerçek videolar Reddit'ten alınmaz (kaynağı ve tarihi doğrulamak zor).

**Gerçek videolar:**
- **Haber ajanslarının ve kurumların resmi kanalları:** AA, TRT Haber, BBC, Reuters, bakanlıkların ve belediyelerin hesapları. Konuşan insan videoları için.
- **2022 öncesi videolar:** Herhangi bir güvenilir kanaldan; tarih kendisi kanıt.
- **Wikimedia Commons:** Kaynağı ve lisansı belli gerçek videolar; sokak, doğa ve hayvan sahneleri için. Sahtelerdeki doğa ve hayvan videolarının karşılığını bulmayı kolaylaştırır.

## 3. Etiket kuralları

Etiketin **kesin** olması, sayıdan önemli. Emin olunmayan video alınmaz.

**Sahte sayılır, eğer:**
- Yapımcısı yapay zekâyla üretildiğini açıkça söylemişse (video açıklaması, kanal adı, "#AI", platformun "yapay zekâ ile üretildi" etiketi), ya da
- Bir doğrulama kuruluşu (Teyit.org, Doğruluk Payı, AFP Doğrulama, Snopes, Reuters Fact Check vb.) sahte olduğunu yazmışsa.
- **Yeniden yüklemeler:** Video başka birinin yüklemesiyse (kanal yapımcının kendisi değilse) yükleyenin başlığı ya da etiketi kanıt sayılmaz; kanıt yapımcının kendi açıklaması ya da bir haber veya doğrulama yazısıdır (ör. gd_011: yapımcının bir gazeteye doğrulaması). Platformun kendi etiketi ("Yapay zekayla oluşturuldu") yeniden yüklemede de kanıt sayılır.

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
- **Kümeye modelin sonucuna bakarak video eklenmez ya da çıkarılmaz.** Küme, model bu videolarda çalıştırılmadan önce kapatılır (Faz 6) ve sonra değiştirilmez. Model "kolay" videolarda iyi, "zor"larda kötü diye seçim yapılırsa ölçüm anlamını yitirir.

## 5. Kayıt

### İndirme

1. Video `veri/ham/gercek_dunya/` klasörüne `gd_001`, `gd_002`, ... adıyla kaydedilir. Numara üç basamaklı, başta sıfırlarla; sahte ve gerçek aynı sırayı paylaşır; numara atlanmaz (silinen videonun numarası bir sonrakine verilir).
2. **YouTube, TikTok, Instagram, X, Reddit:** yt-dlp ile (sanal ortamda kurulu; `requirements.txt`). Numarayı ve adresi değiştirerek, adres tırnak içinde:
   ```
   yt-dlp -f "b[ext=mp4]/b" -o "veri/ham/gercek_dunya/gd_001.%(ext)s" "ADRES"
   ```
   **TikTok'ta** videonun üstüne sağ tıklanıp **"Video indir"** de seçilebilir. Dosya İndirilenler'e `Download.mp4` adıyla iner; bir sonraki indirmeden önce taşınır:
   ```
   Move-Item "$HOME\Downloads\Download.mp4" "veri\ham\gercek_dunya\gd_006.mp4"
   ```
   Bu yolla inen dosyada TikTok logosu ve hesap adı bulunur ve video boyunca yer değiştirir; yt-dlp ise bazen filigransız sürümü indirir. `filigran` sütununa sayfada görülen değil, **indirilen dosyada** görülen yazılır. Telifli müzik kullanılan videolar sessiz inebilir; video sistemi sesi kullanmadığı için sorun değil, `not` sütununa "ses yok" yazılır. **Not (1 Ocak):** TikTok'un "Video indir" seçeneği iki farklı videoda video yerine boş bir JSON dosyası verdi; o gün TikTok'tan video alınamadı.

   **YouTube'da yt-dlp bir JavaScript çalıştırıcısı (Deno) istiyor;** yoksa "Requested format is not available" hatası verir. Bir kez kurulur:
   ```
   winget install DenoLand.Deno
   pip install -U "yt-dlp[default]"
   ```
   Kurulumdan sonra terminal (VS Code içindeyse VS Code) yeniden açılır; `deno --version` sürümü yazmalı. YouTube'dan bu yolla inen dosyalar biçim 18'de gelir (H.264, kısa kenar 360); bütün YouTube videoları aynı yoldan indiği için aynı biçimde olur. Tarih, kanal ve biçim tablo için şu ekle yazdırılabilir:
   ```
   yt-dlp -f "b[ext=mp4]/b" -o "veri/ham/gercek_dunya/gd_013.%(ext)s" --no-simulate --print "%(upload_date)s | %(channel)s | %(duration)s sn | %(format_id)s %(vcodec)s %(height)sp" "ADRES"
   ```
   **Y2mate gibi indirme siteleri kullanılmaz.** Videoyu kendi ayarlarıyla verebiliyorlar; bazı videoların bir siteden, bazılarının yt-dlp'den inmesi sınıflar arasında bir fark daha yaratır (gd_011 ve gd_012 önce Y2mate'le inmişti, yt-dlp ile yeniden indirildi).

   Reddit'te görüntü ve ses ayrı tutulduğu için `-f "b/bv"` kullanılır; video sessiz inerse `not` sütununa "ses yok" yazılır. "Sign in" ya da "login required" hatasında `--cookies-from-browser chrome` eklenebilir; çalışmazsa o video atlanır. Bir site birden hata vermeye başlarsa `pip install -U yt-dlp`.
3. **Üreticilerin sayfaları:** videonun tam üstüne sağ tıklanıp **"Videoyu farklı kaydet"** seçilir. "Farklı kaydet" ya da Ctrl + S sayfanın kendisini kaydeder (HTML dosyası ve bir `_files` klasörü); bu durumda ikisi de silinir. Seçenek çıkmıyorsa video üreticinin YouTube ya da TikTok hesabından yt-dlp ile alınır.
4. **Uzantı dosyanın gerçek biçimine uymalı.** Üreticilerin sayfaları videoları çoğunlukla WebM olarak veriyor; kaydetme penceresindeki "Kayıt türü"ne bakılır. Emin olunamazsa `araclar/gercek_dunya_kontrol.py` dosyanın ilk baytlarına bakıp yanlış uzantıyı ya da kaydedilmiş sayfayı bildirir. Uzantı `Rename-Item` ile düzeltilir.
5. Video yalnızca bir anında sahteyse bütün video indirilir; sahte kısmın saniyeleri `aralik` sütununa yazılır (ör. `0:12-0:20`). Video kesilmez; model kareleri yalnızca bu aralıktan alır.

### Tablo

1. `veri/bolumler/gercek_dunya.csv` tablosuna her video için bir satır eklenir. En kolayı VS Code'da düz metin olarak düzenlemek: değerler başlıktaki sırayla, aralarında virgülle; boş sütun da yer tutar (`,,`), yani her satırda tam 12 virgül olur (`aralik` sütunu eklendiyse 13; aşağıya bakın). Bir değer virgül içeriyorsa çift tırnağa alınır. Excel de kullanılabilir; kaydederken biçim olarak **CSV UTF-8** seçilir. Türkçe ayarlı Excel sütunları noktalı virgülle ayırabilir; kontrol script'i ikisini de tanıyor. Excel açılışta bütün başlıkları tek sütunda gösterirse: Veri → Metni Sütunlara Dönüştür → ayırıcı olarak virgül.
2. Her oturumun sonunda kontrol script'i çalıştırılır:
   ```
   python araclar/gercek_dunya_kontrol.py
   ```
   Tablodaki ve dosyalardaki hataları, sınıflara göre içerik, platform, filigran ve kodek dağılımını ve kapatma listesinin durumunu gösterir. Hata yoksa ön işleme tablosunu da yazar (`veri/ara/video/gercek_dunya_tablo.csv`). Modeli çalıştırmaz.
3. **Videonun yalnızca bir kısmı sahteyse** (ör. gerçek bir haberin içine eklenmiş birkaç saniyelik sahte görüntü) bu kısım isteğe bağlı `aralik` sütununa yazılır. Sütun yoksa başlık satırının sonuna `,aralik` eklenir; eski satırlara dokunmak gerekmez, boş sayılırlar. Aralık saniye (`12-20`) ya da dakika:saniye (`0:12-0:20`) olarak yazılır. Boşsa videonun tamamı kullanılır. Model, karelerini yalnızca bu aralığın içinden alır. Kontrol script'i biçimi ve aralığın videonun içinde başladığını denetler.

| Sütun | Ne yazılır | Örnek |
|---|---|---|
| `dosya_id` | Dosya adı, uzantısız | `gd_001` |
| `etiket` | 0 = gerçek, 1 = sahte | `1` |
| `sahte_turu` | `gercek`, `uretilmis` ya da `yuz` | `uretilmis` |
| `uretici` | Biliniyorsa üretici (Sora, Veo, Kling...), yoksa `bilinmiyor`; gerçeklerde boş | `Veo` |
| `icerik` | Kısa içerik türü: `konusan_kisi` (konuşan biri), `insan` (insan var ama konuşmuyor: yürüyen, müzik çalan, dans eden), `sokak`, `doga`, `hayvan`, `cizgi`, `diger` | `konusan_kisi` |
| `platform` | Alındığı yer | `YouTube` |
| `kaynak_adresi` | Videonun adresi | `https://...` |
| `yayin_tarihi` | Yayın tarihi (YYYY-AA-GG; bilinmiyorsa boş) | `2026-03-14` |
| `etiket_gerekcesi` | Etiketin neye dayandığı, tek cümle | `Yapımcı açıklamada Veo ile üretildiğini yazmış` |
| `kanit_adresi` | Gerekçeyi gösteren sayfa (doğrulama yazısı, açıklama vb.) | `https://...` |
| `filigran` | `yok`, ya da varsa yeri ve ne olduğu | `sag_alt: Veo` |
| `not` | İsteğe bağlı açıklama | |
| `eklenme_tarihi` | Satırın eklendiği gün | `2026-12-19` |
| `aralik` | İsteğe bağlı: videonun kullanılacak kısmı; boşsa tamamı | `0:12-0:20` |

## 6. Kontrol listesi (küme kapatılmadan önce)

Maddelerin çoğunu `araclar/gercek_dunya_kontrol.py` kendisi değerlendiriyor ("Kapatma listesi").

- [ ] En az 40 video; gerçek ve sahte sayıları birbirine yakın
- [ ] Sahtelerde iki tür de var (üretilmiş ve yüz)
- [ ] Gerçekler ve sahteler içerik türü bakımından dengeli (`icerik` sütunu)
- [ ] Her satırda etiket gerekçesi ve kanıt adresi dolu
- [ ] `veri/ham/gercek_dunya/`'daki dosya sayısı tablodaki satır sayısına eşit
- [ ] Küme kapatıldı ve tablo commit'lendi; bundan sonra değiştirilmiyor

Bütün maddeler sağlandığında küme kapatılır:
```
python araclar/gercek_dunya_kontrol.py --kapat
```
Script maddelerden biri sağlanmıyorsa kapatmaz. Kapatınca tarih, satır sayısı ve tablonun özeti (SHA-256) `veri/bolumler/gercek_dunya_kapanis.yaml`'a yazılır; bu dosya tabloyla birlikte commit'lenir. Kapanıştan sonra tablo değişirse kontrol script'i uyarır, öznitelik çıkarma ve test değerlendirmesi çalışmaz.

## 7. Kapattıktan sonra: ön işleme ve ölçüm

Kare ve yüz şeritleri öteki veri setlerinden ayrı çıkarılır; durumlar `kare_bilgileri_gercek_dunya.csv` ve `yuz_bilgileri_gercek_dunya.csv`'ye yazılır, Celeb-DF ve GenVideo'nun durum tablolarına dokunulmaz:
```
python araclar/kare_cikar.py --veri-seti gercek_dunya
python araclar/yuz_cikar.py --veri-seti gercek_dunya
python araclar/clip_oznitelik_cikar.py --ara-katmanlar --test-kumeleri --veri-seti gercek_dunya
python araclar/video_test_degerlendir.py --veri-setleri gercek_dunya
```
Şerit çıkarma modeli çalıştırmaz; istenirse kapanıştan önce de yapılabilir (ör. hangi videolarda yüz bulunduğunu görmek için). CLIP öznitelikleri ve ölçüm yalnızca kapanıştan sonra çalışır. `--ara-katmanlar` şart: son sistem CLIP'in orta bloklarını kullanıyor (PLAN.md 5.8c); seçenek unutulursa öznitelikler son çıktının klasörüne yazılır ve ölçüm onları bulamaz. `kare_cikar.py` ve `yuz_cikar.py` `--veri-seti` olmadan çalıştırılmaz: o zaman Celeb-DF ve GenVideo'nun bütün videoları baştan taranır.
