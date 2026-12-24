"""Video ve ses deepfake tespitinin demosu: tarayıcıda açılan bir Gradio arayüzü (Faz 7).

Video sekmesi: yüklenen video son video sistemiyle değerlendirilir (tahmin/video_tahminci.py;
test edilen sistemin aynısı, tahmin_kontrol.py ile doğrulandı). Karar ve sahte olasılığı, iki
dalın skorları, en şüpheli tam kareler ve yüzler kapatma ısı haritalarıyla gösterilir. İsteğe
bağlı olarak yalnızca videonun bir aralığı değerlendirilir; videoda ses varsa ses sistemiyle
ayrıca değerlendirilir.

Ses sekmesi: yüklenen ses kaydı son ses sistemiyle değerlendirilir (tahmin/ses_tahminci.py;
ses_tahmin_kontrol.py ile doğrulandı); pencerelerin olasılıkları tabloda.

Dosyalar oynatıcı yerine dosya kutusuyla yüklenir: tarayıcının videoyu oynatabilmesi ya da ffmpeg
kurulu olması gerekmez (videolar ve sesler PyAV ile okunuyor).

Arayüz yalnızca bu bilgisayarda açılır (http://127.0.0.1:7860); internete açılmaz. Gradio'nun
kullanım istatistiği gönderme özelliği kapalı.

Kullanım (proje kökünden):
    python araclar/demo.py
    python araclar/demo.py --ses-yok      (yalnızca video; XLS-R yüklenmez)
"""

import argparse

import av
import gradio as gr

from deepfake_tespit.ayar import ayar_yukle
from deepfake_tespit.tahmin.ses_tahminci import SesTahminci
from deepfake_tespit.tahmin.sunum import (
    galeri_ogeleri,
    pencere_tablosu,
    ses_ozeti,
    video_ozeti,
)
from deepfake_tespit.tahmin.video_tahminci import VideoTahminci
from deepfake_tespit.veri_isleme.video.gercek_dunya import aralik_coz

ADRES = "127.0.0.1"
VIDEO_BICIMLERI = [".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"]
SES_BICIMLERI = [".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".mp4", ".webm", ".mkv"]
# Galerinin bir satırındaki görsel: üç kare ve üç ısı haritası
GALERI_SUTUNLARI = 6
# Galerinin yüksekliği (piksel): varsayılan yükseklik tek satırın altında boşluk bırakıyor.
GALERI_YUKSEKLIGI = 340
ARALIK_ACIKLAMASI = ("İsteğe bağlı: yalnızca bu aralık değerlendirilir, ör. 12-20 ya da "
                     "0:12-0:20. Boşsa pencere videonun tamamından seçilir.")


# Komut satırı seçeneklerini okur.
def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(description="Deepfake tespiti demosu.")
    ayristirici.add_argument("--ses-yok", action="store_true",
                             help="Ses sistemini yükleme (yalnızca video sekmesi).")
    ayristirici.add_argument("--port", type=int, default=7860)
    return ayristirici.parse_args()


# Video sekmesinin işlevini döndürür: videoyu değerlendirir, özet, iki galeri ve ses özeti verir.
def video_islevi(video_tahminci, ses_tahminci, ayarlar):

    # Arayüzden gelen video yolunu, aralık metnini ve ses seçimini işler.
    def degerlendir(video_yolu, aralik_metni, sesi_degerlendir):
        if not video_yolu:
            raise gr.Error("Önce bir video yükleyin.")
        try:
            aralik = aralik_coz((aralik_metni or "").strip())
            sonuc = video_tahminci.tahmin_et(video_yolu, aralik=aralik)
        except ValueError as hata:
            raise gr.Error(str(hata))
        harita_ayarlari = ayarlar["isi_haritasi"]
        sayi = ayarlar["en_supheli_sayisi"]
        kareler = galeri_ogeleri(video_tahminci, sonuc, "kare", harita_ayarlari, sayi)
        yuzler = galeri_ogeleri(video_tahminci, sonuc, "yuz", harita_ayarlari, sayi)
        ses_metni = ""
        if ses_tahminci is not None and sesi_degerlendir:
            try:
                ses_metni = ses_ozeti(ses_tahminci.videoyu_degerlendir(video_yolu),
                                      baslik="Videonun sesi")
            except (ValueError, RuntimeError, av.error.FFmpegError) as hata:
                ses_metni = "### Videonun sesi değerlendirilemedi: " + str(hata)
        return video_ozeti(sonuc), kareler, yuzler, ses_metni

    return degerlendir


# Ses sekmesinin işlevini döndürür: kaydı değerlendirir, özet ve pencere tablosu verir.
def ses_islevi(ses_tahminci):

    # Arayüzden gelen ses dosyası yolunu işler.
    def degerlendir(ses_yolu):
        if not ses_yolu:
            raise gr.Error("Önce bir ses kaydı yükleyin.")
        try:
            sonuc = ses_tahminci.dosyayi_degerlendir(ses_yolu)
        except (ValueError, RuntimeError, av.error.FFmpegError) as hata:
            raise gr.Error("Kayıt değerlendirilemedi: " + str(hata))
        if sonuc is None:
            raise gr.Error("Dosyada ses bulunamadı.")
        return ses_ozeti(sonuc), pencere_tablosu(sonuc)

    return degerlendir


# Arayüzü kurar: video sekmesi ve (ses sistemi yüklendiyse) ses sekmesi.
def arayuz(video_tahminci, ses_tahminci, ayarlar):
    with gr.Blocks(title="Deepfake tespiti", analytics_enabled=False) as demo:
        gr.Markdown("# Video ve ses deepfake tespiti\nSonuçlar bu bilgisayarda hesaplanır; "
                    "dosyalar hiçbir yere gönderilmez.")
        with gr.Tab("Video"):
            with gr.Row():
                with gr.Column(scale=1):
                    # Video bileşeni yerine dosya: tarayıcının videoyu oynatabilmesi ve ffmpeg
                    # gerekmiyor; video PyAV ile okunuyor.
                    video = gr.File(label="Video", file_types=VIDEO_BICIMLERI, type="filepath")
                    aralik = gr.Textbox(label="Aralık (saniye)", info=ARALIK_ACIKLAMASI)
                    sesli = gr.Checkbox(label="Videonun sesini de değerlendir",
                                        value=ses_tahminci is not None,
                                        interactive=ses_tahminci is not None)
                    video_dugmesi = gr.Button("Değerlendir", variant="primary")
                with gr.Column(scale=2):
                    video_metni = gr.Markdown()
                    ses_metni = gr.Markdown()
            # Her kare yanında ısı haritasıyla; üç çift tek satırda, görseller kesilmeden.
            kare_galerisi = gr.Gallery(label="En şüpheli tam kareler ve ısı haritaları "
                                       "(kırmızı: sahte yönüne, mavi: gerçek yönüne itiyor)",
                                       columns=GALERI_SUTUNLARI, rows=1, height=GALERI_YUKSEKLIGI,
                                       object_fit="contain")
            yuz_galerisi = gr.Gallery(label="En şüpheli yüzler ve ısı haritaları",
                                      columns=GALERI_SUTUNLARI, rows=1, height=GALERI_YUKSEKLIGI,
                                      object_fit="contain")
            video_dugmesi.click(video_islevi(video_tahminci, ses_tahminci, ayarlar),
                                inputs=[video, aralik, sesli],
                                outputs=[video_metni, kare_galerisi, yuz_galerisi, ses_metni])
        if ses_tahminci is not None:
            with gr.Tab("Ses"):
                with gr.Row():
                    with gr.Column(scale=1):
                        ses = gr.File(label="Ses kaydı", file_types=SES_BICIMLERI,
                                      type="filepath")
                        ses_dugmesi = gr.Button("Değerlendir", variant="primary")
                    with gr.Column(scale=2):
                        ses_sonucu = gr.Markdown()
                        pencereler = gr.Dataframe(label="Pencereler")
                ses_dugmesi.click(ses_islevi(ses_tahminci), inputs=[ses],
                                  outputs=[ses_sonucu, pencereler])
    return demo


# Modelleri yükler ve arayüzü bu bilgisayarda açar.
def main():
    secenekler = secenekleri_oku()
    ayarlar = ayar_yukle("demo.yaml")
    print("Video sistemi yükleniyor...")
    video_tahminci = VideoTahminci.yukle()
    print("Sistem:", video_tahminci.sistem["tanim"])
    ses_tahminci = None
    if not secenekler.ses_yok:
        print("Ses sistemi yükleniyor...")
        ses_tahminci = SesTahminci.yukle()
    print("Arayüz: http://" + ADRES + ":" + str(secenekler.port))
    arayuz(video_tahminci, ses_tahminci, ayarlar).launch(server_name=ADRES,
                                                         server_port=secenekler.port)


if __name__ == "__main__":
    main()
