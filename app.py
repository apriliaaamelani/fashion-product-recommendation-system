"""
Interactive Streamlit Web Application for the Fashion Product Recommendation System.
"""

import streamlit as st
from surprise.model_selection import train_test_split as surprise_train_test_split

from recommendation_system import (
    build_content_based_model,
    evaluate_collaborative,
    evaluate_content_based,
    get_collaborative_top_n,
    get_content_based_top_n,
    get_hybrid_top_n,
    load_and_prepare_data,
    train_collaborative_model,
    tune_collaborative_model,
)

st.set_page_config(
    page_title="Fashion Product Recommender",
    page_icon="👗",
    layout="wide",
)


@st.cache_resource
def initialize_models():
    """Load dataset, run GridSearchCV tuning, and cache trained models."""
    data, collab_data, tfidf_matrix = load_and_prepare_data()
    trainset, testset = surprise_train_test_split(
        collab_data, test_size=0.2, random_state=42
    )

    cosine_sim = build_content_based_model(tfidf_matrix)

    baseline_algo = train_collaborative_model(trainset, random_state=42)
    tuning_info = tune_collaborative_model(collab_data, random_state=42)
    tuned_algo = train_collaborative_model(trainset, **tuning_info["best_params"])

    cb_metrics = evaluate_content_based(data, cosine_sim, top_n=10, same_category=True)
    baseline_metrics = evaluate_collaborative(testset, baseline_algo)
    tuned_metrics = evaluate_collaborative(testset, tuned_algo)

    return {
        "data": data,
        "cosine_sim": cosine_sim,
        "tuned_algo": tuned_algo,
        "tuning_info": tuning_info,
        "cb_metrics": cb_metrics,
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": tuned_metrics,
    }


assets = initialize_models()
data = assets["data"]

st.title("👗 Fashion Product Recommendation System")
st.markdown(
    "Interactive recommendation engine combining **TF-IDF Content-Based Filtering**, "
    "**GridSearchCV-Tuned SVD Collaborative Filtering**, and **Weighted Hybrid Scoring**."
)

# Sidebar Controls
st.sidebar.header("⚙️ Recommendation Settings")
mode = st.sidebar.radio(
    "Recommendation Strategy",
    [
        "Weighted Hybrid (Content + Collaborative)",
        "Content-Based Filtering (TF-IDF)",
        "Collaborative Filtering (Tuned SVD)",
    ],
)

user_ids = sorted(data["User ID"].unique().tolist())
selected_user = st.sidebar.selectbox("Select User ID", user_ids, index=0)

product_options = {
    f"ID {row['Product ID']} — {row['Product Name']} ({row['Brand']} | {row['Category']})": int(
        row["Product ID"]
    )
    for _, row in data.iterrows()
}
selected_product_label = st.sidebar.selectbox(
    "Reference Product (Browsing Context)", list(product_options.keys()), index=0
)
selected_product = product_options[selected_product_label]

top_n = st.sidebar.slider("Number of Recommendations (Top-N)", min_value=3, max_value=15, value=5)
same_category = st.sidebar.checkbox("Enforce Category Segment Guardrail", value=True)
alpha = st.sidebar.slider(
    "Hybrid Weight α (0 = Pure Content, 1 = Pure Collaborative)",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.1,
)

# Reference Item Summary
ref_row = data[data["Product ID"] == selected_product].iloc[0]
st.subheader("📌 Active Browsing Context")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Product", f"{ref_row['Product Name']} (ID {ref_row['Product ID']})")
c2.metric("Brand", ref_row["Brand"])
c3.metric("Category", ref_row["Category"])
c4.metric("Color / Size", f"{ref_row['Color']} / {ref_row['Size']}")
c5.metric("Price / Rating", f"${ref_row['Price']} / {ref_row['Rating']} ★")

st.divider()

# Generate Recommendations
st.subheader(f"✨ Top-{top_n} Recommended Products")
display_cols = ["Product ID", "Product Name", "Brand", "Category", "Color", "Size", "Price"]

if mode == "Content-Based Filtering (TF-IDF)":
    recs = get_content_based_top_n(
        selected_product, data, assets["cosine_sim"], top_n=top_n, same_category=same_category
    )
    st.dataframe(recs[display_cols + ["Similarity Score"]], use_container_width=True, hide_index=True)

elif mode == "Collaborative Filtering (Tuned SVD)":
    recs = get_collaborative_top_n(assets["tuned_algo"], selected_user, data, top_n=top_n)
    st.dataframe(recs[display_cols + ["Predicted Rating"]], use_container_width=True, hide_index=True)

else:
    recs = get_hybrid_top_n(
        assets["tuned_algo"],
        selected_user,
        selected_product,
        data,
        assets["cosine_sim"],
        top_n=top_n,
        alpha=alpha,
        same_category=same_category,
    )
    st.dataframe(
        recs[display_cols + ["Similarity Score", "Predicted Rating", "Hybrid Score"]],
        use_container_width=True,
        hide_index=True,
    )

# Model Benchmark Section
with st.expander("📊 View Quantitative Evaluation & GridSearchCV Tuning Benchmark", expanded=False):
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean Cosine Similarity@10", f"{assets['cb_metrics']['mean_cosine_similarity']:.4f}")
    m2.metric("Category Consistency@10", f"{assets['cb_metrics']['category_consistency_pct']:.2f}%")
    m3.metric("Catalog Coverage", f"{assets['cb_metrics']['catalog_coverage_pct']:.2f}%")

    st.markdown("**Collaborative Filtering (SVD) — Baseline vs. GridSearchCV Tuned:**")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Baseline RMSE", f"{assets['baseline_metrics']['rmse']:.4f}")
    b2.metric("Tuned RMSE", f"{assets['tuned_metrics']['rmse']:.4f}")
    b3.metric("Baseline MAE", f"{assets['baseline_metrics']['mae']:.4f}")
    b4.metric("Tuned MAE", f"{assets['tuned_metrics']['mae']:.4f}")