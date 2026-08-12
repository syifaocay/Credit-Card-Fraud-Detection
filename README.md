# Credit Card Fraud Detection
 
Klasifikasi transaksi kartu kredit untuk mendeteksi transaksi fraud pada dataset yang sangat imbalanced.
 
## Business Problem
 
Institusi finansial (bank, e-commerce, payment processor) merugi cukup besar akibat transaksi fraud. Tantangannya, fraud sangat jarang terjadi (~0.17% dari seluruh transaksi pada dataset ini), sehingga deteksi menjadi masalah *imbalanced classification* yang sulit. Model naif yang selalu memprediksi "bukan fraud" saja sudah bisa mencapai akurasi 99.8% — tapi sama sekali tidak berguna.
 
**Tujuan:** membangun classifier yang mampu menandai transaksi yang kemungkinan fraud, sambil menyeimbangkan dua biaya bisnis yang saling bertentangan:
- **False Negative** (fraud yang lolos) → kerugian finansial langsung bagi bank/nasabah
- **False Positive** (transaksi sah yang diblokir) → friksi nasabah, komplain, churn
## Dataset
 
[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/code/rehamh/credit-card-fraud-detection) — 284,807 transaksi kartu kredit nasabah Eropa selama 2 hari, dengan fitur `V1`–`V28` hasil transformasi PCA (untuk menjaga privasi), ditambah `Time`, `Amount`, dan `Class` (0 = normal, 1 = fraud).
 
## Alur Project
 
### 1. Exploratory Data Analysis
- Data dicek untuk missing value (tidak ada) dan duplikat.
- Baris duplikat eksak dihapus karena tidak memberikan informasi baru dan berisiko menyebabkan overfitting pada kelas fraud yang sudah sangat sedikit. Setelah dibersihkan, dataset tersisa 283,726 baris dengan 473 kasus fraud (0.1667%).
- Distribusi `Amount` dan pola transaksi per jam dibandingkan antara transaksi normal dan fraud.
- Korelasi tiap fitur terhadap `Class` dianalisis — fitur `V17`, `V14`, `V12`, `V10` menunjukkan korelasi terkuat dengan fraud (meski makna bisnis aslinya tidak diketahui karena sudah melalui transformasi PCA).
### 2. Preprocessing
- Data displit train/test (80/20) dengan `stratify=y` agar proporsi fraud tetap sama di kedua set.
- `Amount` dan `Time` di-scale dengan `StandardScaler` (fitur V1–V28 sudah otomatis scaled hasil PCA).
### 3. Modeling
Dua model dilatih dengan `class_weight='balanced'` untuk menangani imbalance (bukan SMOTE, agar tidak membuat data sintetis yang mendistorsi struktur data asli):
- **Logistic Regression**
- **Random Forest** (`n_estimators=200`, `max_depth=12`)
### 4. Evaluasi Model
 
| Model | ROC-AUC | PR-AUC | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) |
|---|---|---|---|---|---|
| Logistic Regression | 0.9658 | 0.6719 | 0.0562 | 0.8737 | 0.1057 |
| **Random Forest** | 0.9644 | **0.7921** | **0.8861** | 0.7368 | **0.8046** |
 
Model terbaik dipilih berdasarkan **PR-AUC**, bukan ROC-AUC. Pada data yang sangat imbalanced, ROC-AUC cenderung terlihat tinggi untuk semua model (didominasi True Negative dari kelas mayoritas), sehingga kurang sensitif dalam membedakan performa model. PR-AUC lebih fokus pada performa terhadap kelas minoritas (fraud) yang justru menjadi target utama.
 
**Random Forest** terpilih sebagai model terbaik.
 
### 5. Business Trade-off
 
| Model | Precision (Fraud) | Recall (Fraud) | Interpretasi Bisnis |
|---|---|---|---|
| Logistic Regression | ~6% | ~87% | Menangkap hampir semua fraud, tapi 94% transaksi yang diblokir sebenarnya sah → komplain masal nasabah, buruk untuk customer experience |
| Random Forest | ~89% | ~73% | Lebih seimbang — sebagian besar transaksi yang diblokir memang fraud, dan tetap menangkap >73% kasus fraud |
 
**Rekomendasi:** Random Forest lebih realistis untuk deployment karena precision yang jauh lebih baik mengurangi false positive yang merugikan pengalaman nasabah, tanpa mengorbankan recall secara signifikan. Threshold klasifikasi (default 0.5) sebaiknya di-tuning lebih lanjut sesuai cost-benefit aktual perusahaan.
 
## Tech Stack
 
- Python, pandas, numpy
- scikit-learn (Logistic Regression, Random Forest, preprocessing, metrics)
- matplotlib, seaborn (visualisasi)
- joblib (model persistence)

 
## Cara Menjalankan
 
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
jupyter notebook fraud_detection_project.ipynb
```
 
Dataset (`creditcard.csv`) perlu diunduh terlebih dahulu dari [Kaggle](https://www.kaggle.com/code/rehamh/credit-card-fraud-detection) dan diletakkan di root folder project.
