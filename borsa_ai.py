# -*- coding: utf-8 -*-
"""BIST hisse senedi ertesi gün açılış yönü tahmin modeli (XGBoost + TimeSeriesSplit)."""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.stats.mstats import winsorize
from sklearn.ensemble import RandomForestClassifier

hisse_kodu = "KCHOL.IS"
endeks_kodu = "XU100.IS"

hisse = yf.Ticker(hisse_kodu)
veri = hisse.history(period="5y", interval="1d")
endeks_veri = yf.Ticker(endeks_kodu).history(period="5y", interval="1d")

temiz_veri = veri[['Open', 'High', 'Low', 'Close', 'Volume']]
endeks_temiz = endeks_veri[['Close']].copy()

# Hisse ve endeks işlem günlerini ortak tarih ekseninde hizala
temiz_veri = temiz_veri.join(endeks_clean := endeks_temiz.rename(columns={'Close': 'Index_Close'}), how='inner')

# Küresel piyasa verileri (S&P 500, USD/TRY, Altın)
spx = yf.Ticker("^GSPC").history(period="5y")
usd = yf.Ticker("TRY=X").history(period="5y")
altin = yf.Ticker("GC=F").history(period="5y")

# BIST ve küresel piyasalar arasındaki saat dilimi farkını gidermek için tz-naive'e çevir
spx.index = spx.index.tz_localize(None)
usd.index = usd.index.tz_localize(None)
altin.index = altin.index.tz_localize(None)
temiz_veri.index = temiz_veri.index.tz_localize(None)

spx_getiri = spx['Close'].pct_change() * 100
usd_getiri = usd['Close'].pct_change() * 100
altin_getiri = altin['Close'].pct_change() * 100

spx_getiri.name = 'SPX_Getiri'
usd_getiri.name = 'USD_Getiri'
altin_getiri.name = 'Altin_Getiri'

temiz_veri = temiz_veri.join(spx_getiri, how='left')
temiz_veri = temiz_veri.join(usd_getiri, how='left')
temiz_veri = temiz_veri.join(altin_getiri, how='left')

# Look-ahead bias (gelecek verisi sızıntısı) önlemi: ABD piyasaları BIST'ten sonra kapandığı için
# ertesi güne yansıyan bir önceki gün kapanış getirisi kullanılır
temiz_veri['SPX_Getiri'] = temiz_veri['SPX_Getiri'].shift(1)
temiz_veri['USD_Getiri'] = temiz_veri['USD_Getiri'].shift(1)
temiz_veri['Altin_Getiri'] = temiz_veri['Altin_Getiri'].shift(1)

temiz_veri['SPX_Getiri'] = winsorize(temiz_veri['SPX_Getiri'], limits=[0.01, 0.01])
temiz_veri['USD_Getiri'] = winsorize(temiz_veri['USD_Getiri'], limits=[0.01, 0.01])
temiz_veri['Altin_Getiri'] = winsorize(temiz_veri['Altin_Getiri'], limits=[0.01, 0.01])

# İşlem görmeyen tatil/sıfır hacimli satırları çıkar
temiz_veri = temiz_veri[temiz_veri['Volume'] > 0]

# --- Özellik Mühendisliği (Feature Engineering) ---
temiz_veri['SMA_5'] = temiz_veri['Close'].rolling(window=5).mean()
temiz_veri["Gun_Ici_Oynaklik"] = ((temiz_veri["High"] - temiz_veri["Low"])/temiz_veri['Low']) * 100
temiz_veri['Ust_Fitil_Orani'] = ((temiz_veri['High'] - temiz_veri['Close']) / temiz_veri['Close']) * 100
temiz_veri['Alt_Fitil_Orani'] = ((temiz_veri['Close'] - temiz_veri['Low']) / temiz_veri['Close']) * 100

# Wilder yöntemiyle 14 günlük RSI
fark = temiz_veri['Close'].diff()
kazanc = fark.clip(lower=0)
kayip = -1 * fark.clip(upper=0)
ortalama_kazanc = kazanc.ewm(com=13, adjust=False).mean()
ortalama_kayip = kayip.ewm(com=13, adjust=False).mean()
rs = ortalama_kazanc / ortalama_kayip
temiz_veri['RSI_14'] = 100 - (100 / (1 + rs))

# Hedef değişken (ertesi gün açılış fiyatı)
temiz_veri['Yarin_Acilis'] = temiz_veri['Open'].shift(-1)

temiz_veri['Hacim_Soku'] = temiz_veri['Volume'] / temiz_veri['Volume'].rolling(window=5).mean()

temiz_veri['Hisse_Gunluk_Getiri'] = temiz_veri['Close'].pct_change() * 100
temiz_veri['Endeks_Gunluk_Getiri'] = temiz_veri['Index_Close'].pct_change() * 100
temiz_veri['Endekse_Gore_Guc'] = temiz_veri['Hisse_Gunluk_Getiri'] - temiz_veri['Endeks_Gunluk_Getiri']

# Uç değerlerin modeli bozmasını engellemek için alt/üst %1 winsorization
temiz_veri['Gun_Ici_Oynaklik'] = winsorize(temiz_veri['Gun_Ici_Oynaklik'], limits=[0.01, 0.01])
temiz_veri['Ust_Fitil_Orani'] = winsorize(temiz_veri['Ust_Fitil_Orani'], limits=[0.01, 0.01])
temiz_veri['Alt_Fitil_Orani'] = winsorize(temiz_veri['Alt_Fitil_Orani'], limits=[0.01, 0.01])
temiz_veri['Hacim_Soku'] = winsorize(temiz_veri['Hacim_Soku'], limits=[0.01, 0.01])

temiz_veri['Fiyat_SMA5_Farki'] = ((temiz_veri['Close'] - temiz_veri['SMA_5']) / temiz_veri['SMA_5']) * 100

govde = (temiz_veri['Close'] - temiz_veri['Open']).abs()
toplam_boyut = temiz_veri['High'] - temiz_veri['Low']
toplam_boyut = np.where(toplam_boyut == 0, 0.00001, toplam_boyut)

ust_fitil = temiz_veri['High'] - np.maximum(temiz_veri['Close'], temiz_veri['Open'])
alt_fitil = np.minimum(temiz_veri['Close'], temiz_veri['Open']) - temiz_veri['Low']

# MACD (12, 26, 9)
ema_12 = temiz_veri['Close'].ewm(span=12, adjust=False).mean()
ema_26 = temiz_veri['Close'].ewm(span=26, adjust=False).mean()
temiz_veri['MACD'] = ema_12 - ema_26
temiz_veri['MACD_Sinyal'] = temiz_veri['MACD'].ewm(span=9, adjust=False).mean()
temiz_veri['MACD_Histogram'] = temiz_veri['MACD'] - temiz_veri['MACD_Sinyal']

# Bollinger Bantları (20 günlük pencere, ±2 standart sapma)
pencere = 20
ort = temiz_veri['Close'].rolling(window=pencere).mean()
std = temiz_veri['Close'].rolling(window=pencere).std()
ust_bant = ort + (2 * std)
alt_bant = ort - (2 * std)

temiz_veri['BB_Pozisyon'] = (temiz_veri['Close'] - alt_bant) / (ust_bant - alt_bant)
temiz_veri['BB_Genislik'] = (ust_bant - alt_bant) / ort * 100
temiz_veri['BB_Pozisyon'] = winsorize(temiz_veri['BB_Pozisyon'], limits=[0.01, 0.01])

for gun in [1, 2, 3]:
    temiz_veri[f'Getiri_t{gun}'] = temiz_veri['Hisse_Gunluk_Getiri'].shift(gun)

temiz_veri['Sabah_Gap'] = ((temiz_veri['Open'] - temiz_veri['Close'].shift(1)) / temiz_veri['Close'].shift(1)) * 100
temiz_veri['Sabah_Gap'] = winsorize(temiz_veri['Sabah_Gap'], limits=[0.01, 0.01])

# Haftanın günü one-hot encoding
gunler_encoded = pd.get_dummies(temiz_veri.index.dayofweek, prefix='Gun', drop_first=False).astype(int)
gunler_encoded.index = temiz_veri.index
temiz_veri = pd.concat([temiz_veri, gunler_encoded], axis=1)

temiz_veri['Yarin_Acilis_Degisim'] = ((temiz_veri['Yarin_Acilis'] - temiz_veri['Close']) / temiz_veri['Close']) * 100

ozellikler = ['BB_Genislik',
    'MACD_Sinyal',
    'Fiyat_SMA5_Farki',
    'Endekse_Gore_Guc',
    'MACD',
    'Hacim_Soku',
    'Sabah_Gap',
    'Gun_Ici_Oynaklik',
    'RSI_14',
    'Getiri_t1', 'SPX_Getiri', 'USD_Getiri', 'Altin_Getiri']

gecmis_veriler = temiz_veri.iloc[:-1].dropna(subset=ozellikler + ['Yarin_Acilis_Degisim'])

# Kronolojik %80 eğitim / %20 test ayrımı
split_noktasi = int(len(gecmis_veriler)*0.80)

# Data leakage önlemek için hedef eşiği yalnızca eğitim kümesinden hesaplanır
egitim_degisimleri = gecmis_veriler.iloc[:split_noktasi]['Yarin_Acilis_Degisim']
dinamik_esik = np.percentile(egitim_degisimleri, 75)
print(f"Dinamik Target Eşiği (sadece train'den): %{dinamik_esik:.2f}")
print(f"Bu Hisse İçin Hesaplanan Dinamik Target Eşiği: %{dinamik_esik:.2f}")

temiz_veri['Yarin_Pozitif_Mi'] = np.where(
    temiz_veri['Yarin_Acilis'].isna(),
    np.nan,
    (temiz_veri['Yarin_Acilis_Degisim'] >= dinamik_esik).astype(int)
)

gecmis_veriler = temiz_veri.iloc[:-1].dropna(subset=ozellikler + ['Yarin_Pozitif_Mi'])

# --- Model Eğitimi ve Doğrulama ---
canli_tahmin_verisi = temiz_veri.iloc[[-1]]
X_canli = canli_tahmin_verisi[ozellikler]

X_egitim = gecmis_veriler.iloc[:split_noktasi][ozellikler]
y_egitim = gecmis_veriler.iloc[:split_noktasi]['Yarin_Pozitif_Mi']

X_tahmin = gecmis_veriler.iloc[split_noktasi:][ozellikler]
y_tahmin = gecmis_veriler.iloc[split_noktasi:]['Yarin_Pozitif_Mi']

# Gürültülü finansal serilerde overfit'i baskılamak için sığ ağaç (max_depth=2) ve yüksek L1/L2 cezaları
parametre_havuzu = {
    'n_estimators': [50, 100],
    'max_depth': [2],
    'learning_rate': [0.01, 0.03],
    'reg_alpha': [10, 20],
    'reg_lambda': [30, 50],
    'subsample': [0.6],
    'colsample_bytree': [0.5, 0.6]
}
tscv = TimeSeriesSplit(n_splits=7)

scale_pos_weight = (y_egitim == 0).sum() / (y_egitim == 1).sum()
print(f"Sınıf Ağırlığı: {scale_pos_weight:.2f} (0'lar / 1'ler oranı)")

grid_search = GridSearchCV(
    estimator=XGBClassifier(random_state=42, scale_pos_weight=scale_pos_weight, min_child_weight=8,gamma=0.3),
    param_grid=parametre_havuzu,
    cv=tscv,
    scoring='roc_auc',
    verbose=2,
    n_jobs=-1
)

grid_search.fit(X_egitim,y_egitim)

best_model = grid_search.best_estimator_

test_tahminleri = best_model.predict_proba(X_tahmin)[:, 1]
basari_orani = roc_auc_score(y_tahmin, test_tahminleri) * 100

ihtimaller = best_model.predict_proba(X_canli)
pozitif_olma_ihtimali = ihtimaller[0][1] * 100

print(f"{hisse_kodu} için bugünkü indikatör şartları analiz edildi.")
print(f"Modelin Gerçek Test Başarı Oranı (Accuracy): %{basari_orani:.2f}")
print(f"Bu Hisse İçin Aşılması Gereken Baraj: %{dinamik_esik:.2f}")
print(f"Hissenin YARIN SABAH pozitif açılma ihtimali: %{pozitif_olma_ihtimali:.2f}")

# --- Overfit ve Teşhis Raporu ---
egitim_tahminleri = best_model.predict_proba(X_egitim)[:, 1]
egitim_basari_orani = roc_auc_score(y_egitim, egitim_tahminleri) * 100
print("\n=============================================")
print("           OVERFIT DENEY RAPORU              ")
print("=============================================")
print(f"Modelin Eğitim Başarı Oranı (Train Accuracy): %{egitim_basari_orani:.2f}")
print(f"Modelin Test Başarı Oranı (Test Accuracy): %{basari_orani:.2f}")
print("=============================================")

makas = egitim_basari_orani - basari_orani
print(f"İki Veri Arasındaki Makas: {makas:.2f} puan.")
if makas > 15:
    print("SONUÇ: Ağır overfit (ezber) var! Model geçmişi ezberlemiş.")
else:
    print("SONUÇ: Model kararlı. Ezber yok, mantığı öğrenmiş.")
print("=============================================")

print(y_egitim.value_counts())
print(grid_search.best_params_)
print(f"CV skoru: {grid_search.best_score_:.3f}")

importances = pd.Series(
    best_model.feature_importances_,
    index=ozellikler
).sort_values(ascending=False)
print(importances.head(10))

print(temiz_veri.tail())
print(f"Toplam satır: {len(temiz_veri)}")
print(f"Eğitim satırı: {len(X_egitim)}")
print(f"Test satırı: {len(X_tahmin)}")

ortalama_hacim = temiz_veri['Volume'].mean()
print(f"Ortalama günlük hacim: {ortalama_hacim:,.0f}")

volatilite = temiz_veri['Hisse_Gunluk_Getiri'].std()
print(f"Günlük volatilite: %{volatilite:.2f}")

ihtimaller_df = pd.DataFrame({
    'ihtimal': test_tahminleri,
    'gercek': y_tahmin.values
})

print(ihtimaller_df['ihtimal'].describe())
