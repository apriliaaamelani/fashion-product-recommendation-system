"""
Fashion Product Recommendation System
Combines Content-Based Filtering (TF-IDF + Cosine Similarity with Segment Guardrail),
Collaborative Filtering (Baseline & GridSearchCV-Tuned SVD), and Weighted Hybrid Scoring.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import GridSearchCV
from surprise.model_selection import train_test_split as surprise_train_test_split


def resolve_dataset_path(default_path: str = "dataset/fashion_products.csv") -> Path:
    """Resolve dataset path whether executed from project root or subdirectory."""
    candidates = [
        Path(default_path),
        Path(__file__).resolve().parent / default_path,
        Path("fashion_products.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Dataset not found. Checked: {[str(p) for p in candidates]}"
    )


def preprocess_products(data: pd.DataFrame) -> pd.DataFrame:
    """Combine key product metadata attributes into a unified text representation."""
    df = data.copy()
    df["combined_features"] = (
        df["Product Name"].astype(str)
        + " "
        + df["Brand"].astype(str)
        + " "
        + df["Category"].astype(str)
        + " "
        + df["Color"].astype(str)
        + " "
        + df["Size"].astype(str)
    )
    return df


def prepare_tfidf_matrix(data: pd.DataFrame):
    """Transform combined product text features into a TF-IDF matrix."""
    tfidf = TfidfVectorizer(stop_words="english")
    return tfidf.fit_transform(data["combined_features"])


def prepare_collaborative_data(data: pd.DataFrame) -> Dataset:
    """Load user-item rating interactions into a Surprise Dataset."""
    reader = Reader(rating_scale=(data["Rating"].min(), data["Rating"].max()))
    return Dataset.load_from_df(data[["User ID", "Product ID", "Rating"]], reader)


def load_and_prepare_data(filepath: str = "dataset/fashion_products.csv"):
    """Load dataset and prepare features for both recommendation pipelines."""
    csv_path = resolve_dataset_path(filepath)
    data = pd.read_csv(csv_path)
    data = preprocess_products(data)
    tfidf_matrix = prepare_tfidf_matrix(data)
    collab_data = prepare_collaborative_data(data)
    return data, collab_data, tfidf_matrix


def build_content_based_model(tfidf_matrix) -> np.ndarray:
    """Compute pairwise cosine similarity matrix across all catalog products."""
    return cosine_similarity(tfidf_matrix)


def tune_collaborative_model(collab_data: Dataset, random_state: int = 42) -> dict:
    """Run 3-fold GridSearchCV to find optimal SVD hyperparameters for RMSE."""
    param_grid = {
        "n_factors": [20, 50, 100],
        "n_epochs": [20, 30],
        "lr_all": [0.002, 0.005],
        "reg_all": [0.02, 0.1, 0.2],
        "random_state": [random_state],
    }
    gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=3, n_jobs=1)
    gs.fit(collab_data)
    return {
        "best_params": gs.best_params["rmse"],
        "cv_best_rmse": round(float(gs.best_score["rmse"]), 4),
        "cv_best_mae": round(float(gs.best_score["mae"]), 4),
    }


def train_collaborative_model(
    trainset,
    n_factors: int = 50,
    n_epochs: int = 20,
    lr_all: float = 0.005,
    reg_all: float = 0.02,
    random_state: int = 42,
) -> SVD:
    """Train an SVD matrix factorization model on user-item rating interactions."""
    algo = SVD(
        n_factors=n_factors,
        n_epochs=n_epochs,
        lr_all=lr_all,
        reg_all=reg_all,
        random_state=random_state,
    )
    algo.fit(trainset)
    return algo


def get_content_based_top_n(
    product_id: int,
    data: pd.DataFrame,
    cosine_sim: np.ndarray,
    top_n: int = 10,
    same_category: bool = True,
) -> pd.DataFrame:
    """
    Recommend Top-N similar products based on TF-IDF cosine similarity.
    Applies a category segment guardrail by default to prevent cross-segment mismatches.
    """
    matches = data.index[data["Product ID"] == product_id].tolist()
    if not matches:
        raise ValueError(f"Product ID {product_id} not found in dataset.")

    idx = matches[0]
    query_category = data.loc[idx, "Category"]
    sim_scores = sorted(
        enumerate(cosine_sim[idx]), key=lambda x: x[1], reverse=True
    )

    filtered = []
    for cand_idx, score in sim_scores:
        if cand_idx == idx:
            continue
        if same_category and data.loc[cand_idx, "Category"] != query_category:
            continue
        filtered.append((cand_idx, score))
        if len(filtered) == top_n:
            break

    top_indices = [i[0] for i in filtered]
    result = data.iloc[top_indices].copy()
    result["Similarity Score"] = [round(float(i[1]), 4) for i in filtered]
    return result


def get_collaborative_top_n(
    algo: SVD,
    user_id: int,
    data: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Recommend Top-N unrated products for a user based on predicted SVD ratings."""
    user_data = data[data["User ID"] == user_id]
    all_product_ids = data["Product ID"].unique()
    rated_product_ids = set(user_data["Product ID"].unique())
    unrated_product_ids = [
        pid for pid in all_product_ids if pid not in rated_product_ids
    ]

    predictions = [algo.predict(user_id, pid) for pid in unrated_product_ids]
    predictions.sort(key=lambda x: x.est, reverse=True)

    top_preds = predictions[:top_n]
    pred_map = {pred.iid: round(float(pred.est), 4) for pred in top_preds}

    recommended = (
        data[data["Product ID"].isin(pred_map.keys())]
        .drop_duplicates(subset="Product ID")
        .copy()
    )
    recommended["Predicted Rating"] = recommended["Product ID"].map(pred_map)
    return recommended.sort_values(by="Predicted Rating", ascending=False)


def get_hybrid_top_n(
    algo: SVD,
    user_id: int,
    product_id: int,
    data: pd.DataFrame,
    cosine_sim: np.ndarray,
    top_n: int = 10,
    alpha: float = 0.5,
    same_category: bool = True,
) -> pd.DataFrame:
    """
    Combine normalized SVD predicted ratings and content-based cosine similarity
    to provide context-aware recommendations and mitigate item cold-start issues.
    """
    matches = data.index[data["Product ID"] == product_id].tolist()
    if not matches:
        raise ValueError(f"Product ID {product_id} not found in dataset.")

    idx = matches[0]
    query_category = data.loc[idx, "Category"]
    rating_min, rating_max = data["Rating"].min(), data["Rating"].max()
    rating_span = max(rating_max - rating_min, 1e-6)

    scored_candidates = []
    for cand_idx, row in data.iterrows():
        if cand_idx == idx:
            continue
        if same_category and row["Category"] != query_category:
            continue

        cos_score = float(cosine_sim[idx][cand_idx])
        est_rating = float(algo.predict(user_id, row["Product ID"]).est)
        norm_svd = (est_rating - rating_min) / rating_span
        hybrid_score = alpha * norm_svd + (1.0 - alpha) * cos_score
        scored_candidates.append((cand_idx, cos_score, est_rating, hybrid_score))

    scored_candidates.sort(key=lambda x: x[3], reverse=True)
    top_candidates = scored_candidates[:top_n]

    result = data.iloc[[c[0] for c in top_candidates]].copy()
    result["Similarity Score"] = [round(c[1], 4) for c in top_candidates]
    result["Predicted Rating"] = [round(c[2], 4) for c in top_candidates]
    result["Hybrid Score"] = [round(c[3], 4) for c in top_candidates]
    return result


def evaluate_content_based(
    data: pd.DataFrame,
    cosine_sim: np.ndarray,
    top_n: int = 10,
    same_category: bool = True,
) -> dict:
    """
    Evaluate Content-Based Filtering across the entire catalog using ranking
    and diversity metrics: Mean Cosine Similarity@N, Category Consistency@N,
    and Catalog Coverage.
    """
    sim_means = []
    category_consistencies = []
    recommended_items = set()

    for _, row in data.iterrows():
        pid = row["Product ID"]
        query_cat = row["Category"]
        recs = get_content_based_top_n(
            pid, data, cosine_sim, top_n=top_n, same_category=same_category
        )
        sim_means.append(recs["Similarity Score"].mean())
        category_consistencies.append((recs["Category"] == query_cat).mean())
        recommended_items.update(recs["Product ID"].tolist())

    return {
        "mean_cosine_similarity": round(float(np.mean(sim_means)), 4),
        "category_consistency_pct": round(float(np.mean(category_consistencies)) * 100, 2),
        "catalog_coverage_pct": round((len(recommended_items) / len(data)) * 100, 2),
    }


def evaluate_collaborative(testset, algo: SVD) -> dict:
    """Evaluate Collaborative Filtering rating predictions using RMSE and MAE."""
    predictions = algo.test(testset)
    rmse = accuracy.rmse(predictions, verbose=False)
    mae = accuracy.mae(predictions, verbose=False)
    return {"rmse": round(float(rmse), 4), "mae": round(float(mae), 4)}


def main():
    data, collab_data, tfidf_matrix = load_and_prepare_data()
    trainset, testset = surprise_train_test_split(
        collab_data, test_size=0.2, random_state=42
    )

    # Content-Based Model
    cosine_sim = build_content_based_model(tfidf_matrix)

    # Baseline vs. GridSearchCV-Tuned Collaborative Filtering
    baseline_algo = train_collaborative_model(trainset, random_state=42)
    tuning_result = tune_collaborative_model(collab_data, random_state=42)
    best_params = tuning_result["best_params"]
    tuned_algo = train_collaborative_model(trainset, **best_params)

    # 1. Sample Recommendations (using Tuned SVD)
    sample_pid = int(data["Product ID"].iloc[0])
    sample_uid = int(data["User ID"].iloc[0])

    print(f"=== Content-Based Top-5 (Product ID: {sample_pid}) ===")
    cb_recs = get_content_based_top_n(sample_pid, data, cosine_sim, top_n=5)
    print(
        cb_recs[
            ["Product ID", "Product Name", "Brand", "Category", "Similarity Score"]
        ].to_string(index=False)
    )

    print(f"\n=== Collaborative Filtering Top-5 (User ID: {sample_uid}) ===")
    cf_recs = get_collaborative_top_n(tuned_algo, sample_uid, data, top_n=5)
    print(
        cf_recs[
            ["Product ID", "Product Name", "Brand", "Category", "Predicted Rating"]
        ].to_string(index=False)
    )

    print(
        f"\n=== Hybrid Top-5 (User ID: {sample_uid}, Context Product ID: {sample_pid}) ==="
    )
    hybrid_recs = get_hybrid_top_n(
        tuned_algo, sample_uid, sample_pid, data, cosine_sim, top_n=5
    )
    print(
        hybrid_recs[
            [
                "Product ID",
                "Product Name",
                "Brand",
                "Category",
                "Similarity Score",
                "Predicted Rating",
                "Hybrid Score",
            ]
        ].to_string(index=False)
    )

    # 2. Quantitative Model Evaluation
    print("\n=== Quantitative Evaluation Summary ===")
    cb_metrics = evaluate_content_based(data, cosine_sim, top_n=10, same_category=True)
    baseline_cf = evaluate_collaborative(testset, baseline_algo)
    tuned_cf = evaluate_collaborative(testset, tuned_algo)

    print(
        f"Content-Based -> Mean Cosine Similarity@10: {cb_metrics['mean_cosine_similarity']:.4f} | "
        f"Category Consistency@10: {cb_metrics['category_consistency_pct']:.2f}% | "
        f"Catalog Coverage: {cb_metrics['catalog_coverage_pct']:.2f}%"
    )
    print(
        f"Collaborative (Baseline SVD) -> RMSE: {baseline_cf['rmse']:.4f} | MAE: {baseline_cf['mae']:.4f}"
    )
    print(
        f"Collaborative (Tuned SVD)    -> RMSE: {tuned_cf['rmse']:.4f} | MAE: {tuned_cf['mae']:.4f} "
        f"| Best Params: { {k: v for k, v in best_params.items() if k != 'random_state'} }"
    )


if __name__ == "__main__":
    main()