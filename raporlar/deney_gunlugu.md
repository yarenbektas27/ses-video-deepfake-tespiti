# Deney günlüğü

| Tarih | Öznitelik | Model | Dev EER | Dev AUC | Eğitim süresi (sn) |
|---|---|---|---|---|---|
| 2026-12-15 01:12 | lfcc | lojistik_regresyon | 5.92% | 0.9848 | 0.1 |
| 2026-12-15 01:17 | lfcc | lojistik_regresyon | 5.92% | 0.9848 | 0.2 |
| 2026-12-15 01:17 | lfcc | svm | 3.14% | 0.9956 | 5.8 |
| 2026-12-15 01:17 | lfcc | random_forest | 5.31% | 0.989 | 3.6 |
| 2026-12-15 01:17 | lfcc | xgboost | 4.07% | 0.9935 | 5.3 |
| 2026-12-15 01:17 | mfcc | lojistik_regresyon | 23.93% | 0.8467 | 0.2 |
| 2026-12-15 01:19 | mfcc | svm | 20.06% | 0.881 | 39.2 |
| 2026-12-15 01:19 | mfcc | random_forest | 18.74% | 0.8917 | 3.7 |
| 2026-12-15 01:19 | mfcc | xgboost | 19.3% | 0.8918 | 3.7 |
| 2026-12-15 01:30 | lfcc_sessizlik_kapali | svm | 0.91% | 0.9996 | 3.7 |
| 2026-12-15 15:53 | log_spektrogram | cnn | 0.0% | 1.0 | 1009.5 |
| 2026-12-15 16:05 | log_spektrogram_sessizlik_kapali | cnn | 0.0% | 1.0 | 744.1 |
| 2026-12-15 21:44 | log_spektrogram_bozulmali | cnn | 1.03% | 0.9994 | 1062.0 |
| 2026-12-17 01:25 | xlsr_alt | lojistik_regresyon (In-the-Wild geliştirme EER %25.97) | 0.94% | 0.9992 | 9.3 |
| 2026-12-17 01:25 | xlsr_orta | lojistik_regresyon (In-the-Wild geliştirme EER %15.71) | 0.9% | 0.9994 | 7.0 |
| 2026-12-17 01:25 | xlsr_ust | lojistik_regresyon (In-the-Wild geliştirme EER %16.65) | 0.8% | 0.9996 | 7.3 |
| 2026-12-17 01:25 | xlsr_hepsi | lojistik_regresyon (In-the-Wild geliştirme EER %17.09) | 0.64% | 0.9997 | 5.3 |
| 2026-12-17 01:28 | xlsr_orta | svm (In-the-Wild geliştirme EER %15.14) | 0.49% | 0.9998 | 31.6 |
| 2026-12-17 01:30 | xlsr_orta | xgboost (In-the-Wild geliştirme EER %17.63) | 1.02% | 0.9992 | 89.5 |
| 2026-12-17 20:21 | xlsr_ince_ayar | xlsr (In-the-Wild geliştirme EER %17.46, en iyi epoch 5) | 0.43% | 0.9997 | 6249.8 |
| 2026-12-19 01:33 | video_fft_celebdf_v2 | lojistik_regresyon (val) | 45.95% | 0.5391 | 0.4 |
| 2026-12-19 01:34 | video_fft_genvideo | lojistik_regresyon (val) | 26.9% | 0.7983 | 1.0 |
| 2026-12-19 01:34 | video_fft_celebdf_v2 | svm (val) | 41.74% | 0.5945 | 0.5 |
| 2026-12-19 01:34 | video_fft_genvideo | svm (val) | 25.52% | 0.8235 | 13.1 |
| 2026-12-19 01:34 | video_fft_celebdf_v2 | random_forest (val) | 43.35% | 0.5955 | 0.9 |
| 2026-12-19 01:34 | video_fft_genvideo | random_forest (val) | 25.54% | 0.8273 | 4.0 |
| 2026-12-19 01:34 | video_fft_celebdf_v2 | xgboost (val) | 46.29% | 0.55 | 3.9 |
| 2026-12-19 01:34 | video_fft_genvideo | xgboost (val) | 24.97% | 0.8397 | 3.0 |
| 2026-12-19 20:57 | video_clip_yuz_celebdf_v2 | lojistik_regresyon (val, video) | 20.42% | 0.8835 | 6.1 |
| 2026-12-19 20:57 | video_clip_kare_celebdf_v2 | lojistik_regresyon (val, video) | 20.72% | 0.8401 | 5.7 |
| 2026-12-19 20:57 | video_clip_kare_genvideo | lojistik_regresyon (val, video) | 2.09% | 0.9974 | 4.1 |
| 2026-12-19 20:58 | video_clip_yuz_celebdf_v2 | mlp (val, video) | 22.02% | 0.8708 | 49.2 |
| 2026-12-19 20:59 | video_clip_kare_celebdf_v2 | mlp (val, video) | 22.63% | 0.8257 | 32.7 |
| 2026-12-19 21:00 | video_clip_kare_genvideo | mlp (val, video) | 1.05% | 0.9982 | 68.6 |
| 2026-12-19 21:42 | video_clip_kare_birlesik | lojistik_regresyon (val, video) | 6.47% | 0.9852 | 9.8 |
| 2026-12-19 21:44 | video_clip_kare_birlesik | mlp (val, video) | 4.3% | 0.9916 | 157.5 |
| 2026-12-19 22:08 | video_clip_yuz_birlesik | lojistik_regresyon (val, video) | 9.59% | 0.9691 | 7.9 |
| 2026-12-19 22:10 | video_clip_yuz_birlesik | mlp (val, video) | 8.64% | 0.9751 | 95.9 |
| 2026-12-20 01:23 | video_clip_kare_birlesik_bozulmali | mlp (val, video) | 4.74% | 0.9886 | 326.7 |
| 2026-12-20 01:25 | video_clip_yuz_birlesik_bozulmali | mlp (val, video) | 8.35% | 0.9755 | 113.9 |
| 2026-12-20 17:06 | video_clip_yuz_birlesik_bozulmali_sbi | mlp (val, video) | 8.93% | 0.9732 | 111.6 |
| 2026-12-28 12:57 | video_clip_yuz_birlesik_bozulmali | mlp_clip_ara_orta (val, video) | 3.17% | 0.9957 | 151.6 |
| 2026-12-28 13:22 | video_clip_kare_birlesik_bozulmali | mlp_clip_ara_orta (val, video) | 2.37% | 0.998 | 1399.9 |
