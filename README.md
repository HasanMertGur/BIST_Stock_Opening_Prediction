# BIST Stock Opening Prediction — Borsa İstanbul Açılış Yönü Tahmini

Borsa İstanbul (`KCHOL.IS` vb.) hisselerinin bir sonraki işlem günü açılış fiyatının, belirlenen dinamik getiriyi yakalayıp yakalayamayacağını **XGBoost** ve **zaman serisi çapraz doğrulaması (`TimeSeriesSplit`)** ile tahmin eden makine öğrenmesi projesi.

## Temel Özellikler

- **Çoklu Piyasa Veri Entegrasyonu:** `yfinance` üzerinden BIST hissesi, `XU100.IS` (BIST 100), S&P 500 (`^GSPC`), USD/TRY (`TRY=X`) ve Altın (`GC=F`) verilerinin saat dilimi (tz-naive) ve işlem günü hizalaması.
- **Veri Sızıntısı (Data Leakage) Önleme:**
  - ABD/küresel piyasa getirileri `shift(1)` ile bir önceki kapanıştan alınır.
  - Hedef eşik (`dinamik_esik`, 75. yüzdelik dilim) yalnızca eğitim (`train`) kümesinden hesaplanır.
  - Rastgele karıştırma yerine kronolojik `%80 / %20` ayrım ve 7 katlı `TimeSeriesSplit` kullanılır.
- **Finansal Özellik Mühendisliği (Feature Engineering):**
  - 5 günlük hareketli ortalama (`SMA_5`) ve fiyattan sapma oranı
  - Gün içi oynaklık, üst/alt fitil oranları ve sabah açılış boşluğu (`Sabah_Gap`)
  - 14 günlük RSI (`RSI_14`), MACD (12/26/9) ve Bollinger Bantları (pozisyon & genişlik)
  - Hacim şoku (`Hacim_Soku`) ve BIST 100'e göre göreceli güç (`Endekse_Gore_Guc`)
  - Uç değer baskılama (alt/üst %1 `winsorize`) ve sınıf dengesizliği için `scale_pos_weight`
- **Model Seçimi & Overfit Denetimi:** `GridSearchCV` (`roc_auc` metriği) ile L1/L2 cezalı (`reg_alpha`, `reg_lambda`, `max_depth=2`) sığ ağaç araması ve Train/Test ROC-AUC makası raporu.

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python borsa_ai.py
```

## Yasal Uyarı

Bu proje eğitim ve veri bilimi araştırma amacıyla geliştirilmiştir; yatırım tavsiyesi niteliği taşımaz.
