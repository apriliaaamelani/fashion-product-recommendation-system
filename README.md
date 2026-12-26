# 👗 Fashion Product Recommendation System

An end-to-end **Fashion Product Recommendation System** and interactive **Streamlit** storefront demo combining **TF-IDF Content-Based Filtering**, **GridSearchCV-Tuned SVD Collaborative Filtering**, and **Weighted Hybrid Scoring** to enhance e-commerce product discovery and personalization.

![Streamlit Recommendation Demo](assets/streamlit_demo.png)

---

## 📖 Overview

Modern fashion e-commerce catalogs expose shoppers to thousands of SKUs across overlapping brands, styles, and demographic segments. This project addresses product discovery and personalization through three integrated recommendation engines:

1. **Content-Based Filtering (TF-IDF + Cosine Similarity):** Encodes product metadata (`Product Name`, `Brand`, `Category`, `Color`, `Size`) into TF-IDF vectors and ranks similar items using pairwise cosine similarity, protected by a **Category Segment Guardrail** to prevent cross-segment mismatches (e.g., recommending Kids' or Women's items for a Men's query).

2. **Collaborative Filtering (GridSearchCV-Tuned SVD):** Learns latent user-item preference vectors from historical ratings using **Singular Value Decomposition (SVD)** via `scikit-surprise`, tuned via 3-fold `GridSearchCV` to minimize out-of-sample prediction error.

3. **Weighted Hybrid Recommender:** Combines normalized SVD rating predictions with content similarity to balance personal affinity with contextual item similarity and mitigate item cold-start limitations.

   **Hybrid Score Formula:**

   ```text
   Hybrid Score = α × Normalized SVD Rating + (1 − α) × Cosine Similarity
   ```

---

## 🏗️ System Architecture

```text
Fashion Products Dataset (1,000 records, 9 attributes)
                        │
                        ▼
           Data Cleaning & Feature Engineering
                        │
        ┌───────────────┴───────────────┐
        │                               │
        ▼                               ▼
Content-Based Pipeline        Collaborative Filtering Pipeline
  • Combined Text Features        • User-Item Interaction Matrix
  • TF-IDF Vectorization          • 80/20 Train-Test Split
  • Cosine Similarity Matrix      • 3-Fold GridSearchCV (SVD)
  • Category Segment Guardrail          │
        │                               │
        └───────────────┬───────────────┘
                        │
                        ▼
         Weighted Hybrid Scoring Engine
                        │
                        ▼
     Interactive Streamlit Storefront (`app.py`)
```

---

## 📂 Repository Structure

```text
fashion-product-recommendation-system/
├── assets/
│   └── streamlit_demo.png         # Interactive UI & benchmark screenshot
├── dataset/
│   └── fashion_products.csv       # Product catalog & user rating interactions
├── app.py                         # Interactive Streamlit web application
├── recommendation_system.py       # Modular training, tuning & evaluation pipeline
├── recommendation_system.ipynb    # Exploratory Data Analysis & experimentation
├── requirements.txt               # Python package dependencies
├── README.md                      # English documentation (Primary)
└── README_ID.md                   # Indonesian documentation
```

---

## 🛠️ Tech Stack

- **Language:** Python 3.11
- **Web Application:** Streamlit
- **Machine Learning & NLP:** Scikit-Learn (TfidfVectorizer, cosine_similarity), Scikit-Surprise (SVD, GridSearchCV)
- **Data Manipulation & Visualization:** Pandas, NumPy, Matplotlib, Seaborn

---

## 📊 Dataset & Data Preparation

- **Source:** Kaggle Fashion Products Dataset (1,000 records, 9 attributes, 0 missing values, 0 duplicates).
- **Content Feature Engineering:** Concatenated Product Name, Brand, Category, Color, and Size into a unified `combined_features` representation prior to TF-IDF vectorization.
- **Interaction Matrix & Validation:** Structured User ID, Product ID, and Rating (1–5 scale) into a Surprise dataset with an 80/20 train-test split (`random_state=42`) and 3-fold cross-validation for SVD hyperparameter optimization.

---

## 📈 Quantitative Evaluation & Sample Outputs

### 1. Content-Based Filtering (TF-IDF + Cosine Similarity)

Evaluated across all 1,000 catalog items on Top-10 recommendations:

| Evaluation Metric | Score | Description |
|-------------------|------:|-------------|
| Mean Cosine Similarity@10 | 0.8242 | Average pairwise similarity across Top-10 recommended items |
| Category Consistency@10 | 100.00% | Share of Top-10 items aligned with the query item's target segment |
| Catalog Coverage | 100.00% | Percentage of unique catalog items surfaced across all queries |

#### Sample Output — Content-Based Top-5 (Product ID: 1 | Men's Fashion)

| Product ID | Product Name | Brand | Category | Similarity Score |
|-----------:|--------------|-------|----------|-----------------:|
| 829 | Dress | Adidas | Men's Fashion | 1.0000 |
| 489 | Dress | Adidas | Men's Fashion | 0.9130 |
| 756 | Jeans | Adidas | Men's Fashion | 0.7950 |
| 240 | Dress | H&M | Men's Fashion | 0.7939 |
| 678 | Dress | H&M | Men's Fashion | 0.7939 |

### 2. Collaborative Filtering (Baseline SVD vs. GridSearchCV-Tuned SVD)

Tuning `n_factors`, `n_epochs`, `lr_all`, and `reg_all` via 3-fold `GridSearchCV` reduced both held-out RMSE and MAE compared to default SVD parameters:

| Model Configuration | RMSE | MAE | Improvement |
|---------------------|-----:|----:|-------------|
| Baseline SVD (Default) | 1.1282 | 0.9822 | — |
| GridSearchCV-Tuned SVD | 1.1198 | 0.9757 | -0.0084 RMSE / -0.0065 MAE |

#### Sample Output — Collaborative Filtering Top-5 (User ID: 19)

| Product ID | Product Name | Brand | Category | Predicted Rating |
|-----------:|--------------|-------|----------|-----------------:|
| 233 | Shoes | Nike | Kids' Fashion | 3.0757 |
| 327 | Dress | Adidas | Kids' Fashion | 2.9979 |
| 877 | Sweater | Zara | Women's Fashion | 2.9797 |
| 351 | Jeans | Nike | Women's Fashion | 2.9741 |
| 41 | Jeans | Nike | Women's Fashion | 2.9643 |

### 3. Weighted Hybrid Recommendation (User ID: 19, Context Product ID: 1, α = 0.5)

Blending normalized SVD rating predictions with content similarity re-ranks tied content matches (Product ID 761 promoted above 678 and 240 due to stronger predicted user preference):

| Product ID | Product Name | Brand | Category | Similarity Score | Predicted Rating | Hybrid Score |
|-----------:|--------------|-------|----------|-----------------:|-----------------:|-------------:|
| 829 | Dress | Adidas | Men's Fashion | 1.0000 | 2.9000 | 0.7382 |
| 489 | Dress | Adidas | Men's Fashion | 0.9130 | 2.7579 | 0.6768 |
| 761 | Dress | H&M | Men's Fashion | 0.7939 | 2.8566 | 0.6297 |
| 678 | Dress | H&M | Men's Fashion | 0.7939 | 2.7165 | 0.6121 |
| 240 | Dress | H&M | Men's Fashion | 0.7939 | 2.5372 | 0.5896 |

---

## 🚀 How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/apriliaaamelani/fashion-product-recommendation-system.git
cd fashion-product-recommendation-system
```

### 2. Create Environment and Install Dependencies

```bash
conda create -n fashion-rec python=3.11 -y
conda activate fashion-rec
conda install -c conda-forge "numpy<2" pandas matplotlib seaborn scikit-learn scikit-surprise streamlit -y
```

### 3. Run the Evaluation Pipeline

```bash
python recommendation_system.py
```

### 4. Launch the Interactive Streamlit Web App

```bash
python -m streamlit run app.py
```

---

## 🔮 Future Enhancements

- **Multimodal Visual Embeddings:** Integrate pre-trained CNN or CLIP image embeddings alongside tabular attributes when scaling to image-rich fashion catalogs.
- **Containerized Inference API:** Package the hybrid recommendation engine as a Dockerized FastAPI microservice with latency and throughput monitoring.

---

## 👩‍💻 Author

**Aprilia Melani** — AI & Machine Learning Engineer