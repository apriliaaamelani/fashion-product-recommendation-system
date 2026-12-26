# 👗 Sistem Rekomendasi Produk Fashion

Sistem Rekomendasi Produk Fashion **end-to-end** dengan demonstrasi toko interaktif berbasis **Streamlit** yang menggabungkan **Content-Based Filtering dengan TF-IDF**, **Collaborative Filtering dengan SVD yang Dioptimasi Menggunakan GridSearchCV**, serta **Weighted Hybrid Scoring** untuk meningkatkan penemuan produk dan personalisasi dalam e-commerce.

![Demo Rekomendasi Streamlit](assets/streamlit_demo.png)

---

## 📖 Gambaran Umum

Katalog e-commerce fashion modern menyediakan ribuan SKU kepada pelanggan dari berbagai merek, gaya, dan segmen demografis yang saling berkaitan. Proyek ini bertujuan meningkatkan penemuan produk dan personalisasi melalui tiga mesin rekomendasi yang terintegrasi:

1. **Content-Based Filtering (TF-IDF + Cosine Similarity):** Mengubah metadata produk (`Product Name`, `Brand`, `Category`, `Color`, `Size`) menjadi vektor TF-IDF dan mengurutkan produk serupa menggunakan pairwise cosine similarity. Sistem dilengkapi dengan **Category Segment Guardrail** untuk mencegah ketidaksesuaian antarsegmen, seperti merekomendasikan produk kategori anak-anak atau wanita ketika pengguna mencari produk pria.

2. **Collaborative Filtering (SVD dengan Optimasi GridSearchCV):** Mempelajari vektor preferensi laten antara pengguna dan produk berdasarkan riwayat rating menggunakan **Singular Value Decomposition (SVD)** melalui library `scikit-surprise`. Optimasi dilakukan menggunakan `GridSearchCV` dengan 3-fold cross-validation untuk meminimalkan kesalahan prediksi pada data yang belum pernah dilihat model.

3. **Weighted Hybrid Recommender:** Menggabungkan hasil prediksi rating SVD yang telah dinormalisasi dengan kemiripan konten produk untuk menyeimbangkan preferensi personal dan kemiripan produk berdasarkan konteks, sekaligus mengurangi keterbatasan masalah *item cold-start*.

   **Rumus Hybrid Score:**

   ```text
   Hybrid Score = α × Rating SVD Ternormalisasi + (1 − α) × Cosine Similarity
   ```

---

## 🏗️ Arsitektur Sistem

```text
Dataset Produk Fashion (1.000 data, 9 atribut)
                        │
                        ▼
       Pembersihan Data & Rekayasa Fitur
                        │
        ┌───────────────┴───────────────┐
        │                               │
        ▼                               ▼
Pipeline Content-Based        Pipeline Collaborative Filtering
  • Penggabungan Fitur Teks       • Matriks Interaksi User-Item
  • Vektorisasi TF-IDF            • Pembagian Data Train-Test 80/20
  • Matriks Cosine Similarity     • GridSearchCV 3-Fold (SVD)
  • Category Segment Guardrail           │
        │                               │
        └───────────────┬───────────────┘
                        │
                        ▼
       Mesin Weighted Hybrid Scoring
                        │
                        ▼
     Toko Interaktif Berbasis Streamlit (`app.py`)
```

---

## 📂 Struktur Repository

```text
fashion-product-recommendation-system/
├── assets/
│   └── streamlit_demo.png         # Screenshot antarmuka interaktif & benchmark
├── dataset/
│   └── fashion_products.csv       # Katalog produk & interaksi rating pengguna
├── app.py                         # Aplikasi web interaktif Streamlit
├── recommendation_system.py       # Pipeline pelatihan, tuning & evaluasi modular
├── recommendation_system.ipynb    # Analisis Data Eksploratif & eksperimen
├── requirements.txt               # Dependensi package Python
├── README.md                      # Dokumentasi Bahasa Inggris (Utama)
└── README_ID.md                   # Dokumentasi Bahasa Indonesia
```

---

## 🛠️ Teknologi yang Digunakan

- **Bahasa Pemrograman:** Python 3.11
- **Aplikasi Web:** Streamlit
- **Machine Learning & NLP:** Scikit-Learn (TfidfVectorizer, cosine_similarity), Scikit-Surprise (SVD, GridSearchCV)
- **Manipulasi & Visualisasi Data:** Pandas, NumPy, Matplotlib, Seaborn

---

## 📊 Dataset & Persiapan Data

- **Sumber:** Kaggle Fashion Products Dataset (1.000 data, 9 atribut, 0 missing values, 0 data duplikat).
- **Rekayasa Fitur Konten:** Menggabungkan Product Name, Brand, Category, Color, dan Size menjadi satu representasi fitur bernama `combined_features` sebelum dilakukan vektorisasi TF-IDF.
- **Matriks Interaksi & Validasi:** Menyusun User ID, Product ID, dan Rating (skala 1–5) ke dalam dataset Surprise dengan pembagian data latih dan data uji sebesar 80/20 (`random_state=42`) serta 3-fold cross-validation untuk optimasi hyperparameter SVD.

---

## 📈 Evaluasi Kuantitatif & Contoh Hasil Rekomendasi

### 1. Content-Based Filtering (TF-IDF + Cosine Similarity)

Evaluasi dilakukan terhadap seluruh 1.000 produk dalam katalog menggunakan rekomendasi Top-10:

| Metrik Evaluasi | Skor | Deskripsi |
|------------------|-----:|-----------|
| Mean Cosine Similarity@10 | 0.8242 | Rata-rata kemiripan berpasangan pada 10 produk yang direkomendasikan |
| Category Consistency@10 | 100.00% | Persentase produk Top-10 yang sesuai dengan segmen kategori produk acuan |
| Catalog Coverage | 100.00% | Persentase produk unik dalam katalog yang muncul dalam seluruh permintaan rekomendasi |

#### Contoh Hasil — Content-Based Top-5 (Product ID: 1 | Men's Fashion)

| Product ID | Nama Produk | Merek | Kategori | Similarity Score |
|-----------:|-------------|-------|----------|-----------------:|
| 829 | Dress | Adidas | Men's Fashion | 1.0000 |
| 489 | Dress | Adidas | Men's Fashion | 0.9130 |
| 756 | Jeans | Adidas | Men's Fashion | 0.7950 |
| 240 | Dress | H&M | Men's Fashion | 0.7939 |
| 678 | Dress | H&M | Men's Fashion | 0.7939 |

### 2. Collaborative Filtering (Baseline SVD vs. SVD dengan Optimasi GridSearchCV)

Optimasi parameter `n_factors`, `n_epochs`, `lr_all`, dan `reg_all` menggunakan `GridSearchCV` dengan 3-fold cross-validation berhasil menurunkan nilai RMSE dan MAE pada data uji dibandingkan dengan parameter bawaan SVD:

| Konfigurasi Model | RMSE | MAE | Peningkatan |
|-------------------|-----:|----:|-------------|
| Baseline SVD (Default) | 1.1282 | 0.9822 | — |
| GridSearchCV-Tuned SVD | 1.1198 | 0.9757 | -0.0084 RMSE / -0.0065 MAE |

#### Contoh Hasil — Collaborative Filtering Top-5 (User ID: 19)

| Product ID | Nama Produk | Merek | Kategori | Prediksi Rating |
|-----------:|-------------|-------|----------|----------------:|
| 233 | Shoes | Nike | Kids' Fashion | 3.0757 |
| 327 | Dress | Adidas | Kids' Fashion | 2.9979 |
| 877 | Sweater | Zara | Women's Fashion | 2.9797 |
| 351 | Jeans | Nike | Women's Fashion | 2.9741 |
| 41 | Jeans | Nike | Women's Fashion | 2.9643 |

### 3. Weighted Hybrid Recommendation (User ID: 19, Context Product ID: 1, α = 0.5)

Penggabungan prediksi rating SVD yang telah dinormalisasi dengan kemiripan konten menghasilkan pengurutan ulang pada produk dengan skor kemiripan yang sama. Product ID 761 naik ke posisi di atas Product ID 678 dan 240 karena memiliki prediksi preferensi pengguna yang lebih tinggi.

| Product ID | Nama Produk | Merek | Kategori | Similarity Score | Prediksi Rating | Hybrid Score |
|-----------:|-------------|-------|----------|-----------------:|----------------:|-------------:|
| 829 | Dress | Adidas | Men's Fashion | 1.0000 | 2.9000 | 0.7382 |
| 489 | Dress | Adidas | Men's Fashion | 0.9130 | 2.7579 | 0.6768 |
| 761 | Dress | H&M | Men's Fashion | 0.7939 | 2.8566 | 0.6297 |
| 678 | Dress | H&M | Men's Fashion | 0.7939 | 2.7165 | 0.6121 |
| 240 | Dress | H&M | Men's Fashion | 0.7939 | 2.5372 | 0.5896 |

---

## 🚀 Cara Menjalankan Proyek Secara Lokal

### 1. Clone Repository

```bash
git clone https://github.com/apriliaaamelani/fashion-product-recommendation-system.git
cd fashion-product-recommendation-system
```

### 2. Membuat Environment dan Menginstal Dependensi

```bash
conda create -n fashion-rec python=3.11 -y
conda activate fashion-rec
conda install -c conda-forge "numpy<2" pandas matplotlib seaborn scikit-learn scikit-surprise streamlit -y
```

### 3. Menjalankan Pipeline Evaluasi

```bash
python recommendation_system.py
```

### 4. Menjalankan Aplikasi Web Interaktif Streamlit

```bash
python -m streamlit run app.py
```

---

## 🔮 Pengembangan Selanjutnya

- **Multimodal Visual Embeddings:** Mengintegrasikan embedding gambar dari model CNN atau CLIP yang telah dilatih sebelumnya bersama dengan atribut tabular untuk pengembangan sistem pada katalog fashion berskala besar yang memiliki banyak gambar produk.
- **Containerized Inference API:** Mengemas mesin rekomendasi hybrid sebagai microservice FastAPI berbasis Docker yang dilengkapi dengan pemantauan latensi dan throughput.

---

## 👩‍💻 Penulis

**Aprilia Melani** — AI & Machine Learning Engineer