# -*- coding: utf-8 -*-
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# -------------------------
# Config
# -------------------------
BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "amazon_sales_dataset.csv"

st.set_page_config(page_title="Amazon Sales | DM Dashboard", layout="wide")


px.defaults.template = "plotly_dark"
PLOTLY_FONT_SIZE = 16


st.markdown(
    """
    <style>
      html, body, [class*="css"]  { font-size: 18px !important; }
      h1 { font-size: 2.2rem !important; }
      h2 { font-size: 1.8rem !important; }
      h3 { font-size: 1.4rem !important; }
      .stMetric { font-size: 18px !important; }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------
# Robust CSV reader
# -------------------------
def robust_read_csv(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    for enc in ["cp1252", "latin1", "utf-8", "utf-8-sig"]:
        try:
            text = raw.decode(enc)
            return pd.read_csv(io.StringIO(text))
        except UnicodeDecodeError:
            continue
    text = raw.decode("cp1252", errors="replace")
    return pd.read_csv(io.StringIO(text))

# -------------------------
# Load + clean
# -------------------------
@st.cache_data
def load_and_clean(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path.resolve()}")

    df = robust_read_csv(csv_path)

    # Parse date
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    # Numeric conversion
    numeric_cols = [
        "price", "discount_percent", "quantity_sold",
        "rating", "review_count", "discounted_price", "total_revenue"
    ]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Drop critical missing values
    df = df.dropna(subset=["order_date", "price", "quantity_sold", "total_revenue"])

    # Sanity filters
    df = df[df["price"] >= 0]
    df = df[df["quantity_sold"] > 0]
    df = df[df["total_revenue"] >= 0]

    # Fill remaining
    df["discount_percent"] = df["discount_percent"].fillna(0)
    df["discounted_price"] = df["discounted_price"].fillna(df["price"])
    df["rating"] = df["rating"].fillna(df["rating"].median())
    df["review_count"] = df["review_count"].fillna(0)

    # Time features
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.month
    df["month_name"] = df["order_date"].dt.strftime("%Y-%m")

    return df

@st.cache_data
def compute_kpis(df: pd.DataFrame) -> dict:
    return {
        "Rows": int(len(df)),
        "Total Revenue": float(df["total_revenue"].sum()),
        "Avg Order Revenue": float(df["total_revenue"].mean()),
        "Avg Discount %": float(df["discount_percent"].mean()),
        "Avg Quantity": float(df["quantity_sold"].mean()),
    }


def region_choropleth(reg_rev_df: pd.DataFrame):
    region_to_iso3 = {
        "Asia": ["CHN", "IND", "JPN", "KOR", "MYS", "IDN", "THA", "VNM", "PHL", "SGP", "PAK", "BGD"],
        "Europe": ["GBR", "DEU", "ESP", "ITA", "NLD", "SWE", "NOR", "POL", "CHE", "BEL", "AUT"],
        "North America": ["USA", "CAN", "MEX"],
        "South America": ["BRA", "ARG", "CHL", "COL", "PER", "ECU", "BOL"],
        "Africa": ["ZAF", "NGA", "EGY", "KEN", "MAR", "DZA", "GHA", "ETH", "TZA", "UGA"],
        "Middle East": ["SAU", "ARE", "QAT", "KWT", "OMN", "BHR", "ISR", "JOR", "IRQ", "IRN", "TUR", "LBN"],
        "Oceania": ["AUS", "NZL", "PNG", "FJI"],
    }

    rows = []
    for _, r in reg_rev_df.iterrows():
        region = str(r["customer_region"])
        revenue = float(r["total_revenue"])
        iso_list = region_to_iso3.get(region, [])
        for iso3 in iso_list:
            rows.append({"iso_alpha": iso3, "customer_region": region, "total_revenue": revenue})

    plot_df = pd.DataFrame(rows)
    if plot_df.empty:
        fig = px.choropleth(title="No region data to map")
        fig.update_layout(font=dict(size=PLOTLY_FONT_SIZE))
        return fig

    fig = px.choropleth(
        plot_df,
        locations="iso_alpha",
        color="total_revenue",
        hover_name="customer_region",
        hover_data={"iso_alpha": True, "total_revenue": ":,.2f"},
        color_continuous_scale="Blues",  # darker = higher
        title="Total Revenue by Region (Choropleth)",
    )
    fig.update_layout(
        height=560,
        font=dict(size=PLOTLY_FONT_SIZE),
        coloraxis_colorbar=dict(title="Revenue"),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig

# -------------------------
# Clustering
# -------------------------
@st.cache_data
def run_clustering(df: pd.DataFrame, k: int):
    features = [
        "price", "discount_percent", "quantity_sold",
        "rating", "review_count", "discounted_price", "total_revenue"
    ]
    data = df[features].dropna().copy()

    scaler = StandardScaler()
    X = scaler.fit_transform(data)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    out = df.loc[data.index].copy()
    out["cluster"] = labels

    summary = out.groupby("cluster")[features].mean().round(3)

    # PCA 2D for plot
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)
    pca_df = pd.DataFrame(X2, columns=["PC1", "PC2"], index=data.index)
    pca_df["cluster"] = labels

    return out, summary, pca_df, features, pca.explained_variance_ratio_

@st.cache_data
def silhouette_by_k(df: pd.DataFrame, k_min: int = 2, k_max: int = 8):
    from sklearn.metrics import silhouette_score

    features = [
        "price", "discount_percent", "quantity_sold",
        "rating", "review_count", "discounted_price", "total_revenue"
    ]
    data = df[features].dropna().copy()
    X = StandardScaler().fit_transform(data)

    ks, scores = [], []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        scores.append(silhouette_score(X, labels))
        ks.append(k)

    best_k = ks[int(np.argmax(scores))]
    return pd.DataFrame({"k": ks, "silhouette": scores}), best_k

# -------------------------
# Classification
# -------------------------
@st.cache_data
def run_classification(df: pd.DataFrame, top_quantile: float = 0.75, threshold_proba: float = 0.5):
    df = df.copy()

    thr_value = df["total_revenue"].quantile(top_quantile)
    df["HighRevenue"] = (df["total_revenue"] >= thr_value).astype(int)

    numeric_features = ["price", "discount_percent", "quantity_sold", "rating", "review_count"]
    categorical_features = ["product_category", "customer_region", "payment_method"]

    X = df[numeric_features + categorical_features].copy()
    y = df["HighRevenue"]

    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(steps=[
        ("prep", prep),
        ("clf", LogisticRegression(max_iter=2000))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold_proba).astype(int)

    auc = roc_auc_score(y_test, proba)
    fpr, tpr, _ = roc_curve(y_test, proba)
    cm = confusion_matrix(y_test, pred)

    preds = X_test.copy()
    preds["HighRevenue_true"] = y_test.values
    preds["HighRevenue_proba"] = proba
    preds["HighRevenue_pred"] = pred

    return auc, fpr, tpr, cm, thr_value, preds

# -------------------------
# Utils
# -------------------------
def fmt_money(x: float) -> str:
    return f"{x:,.2f}"

def download_button(df: pd.DataFrame, label: str, filename: str):
    data = df.to_csv(index=False).encode("utf-8", errors="replace")
    st.download_button(label, data=data, file_name=filename, mime="text/csv")

# -------------------------
# App
# -------------------------
st.title("Amazon Sales — Data Mining Dashboard")
st.caption("Interactive EDA • Clustering Segmentation • High-Revenue Prediction")

df = load_and_clean(CSV_PATH)

# Sidebar filters
st.sidebar.header("Filters")

min_date = df["order_date"].min().date()
max_date = df["order_date"].max().date()

date_range = st.sidebar.date_input("Order date range", (min_date, max_date))
start_date, end_date = date_range if isinstance(date_range, tuple) else (min_date, max_date)

categories = sorted(df["product_category"].dropna().unique().tolist())
regions = sorted(df["customer_region"].dropna().unique().tolist())
payments = sorted(df["payment_method"].dropna().unique().tolist())

sel_categories = st.sidebar.multiselect("Product Category", categories, default=categories)
sel_regions = st.sidebar.multiselect("Customer Region", regions, default=regions)
sel_payments = st.sidebar.multiselect("Payment Method", payments, default=payments)

df_f = df[
    (df["order_date"].dt.date >= start_date) &
    (df["order_date"].dt.date <= end_date) &
    (df["product_category"].isin(sel_categories)) &
    (df["customer_region"].isin(sel_regions)) &
    (df["payment_method"].isin(sel_payments))
].copy()

# KPIs
kpis = compute_kpis(df_f)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows", f"{kpis['Rows']:,}")
c2.metric("Total Revenue", fmt_money(kpis["Total Revenue"]))
c3.metric("Avg Order Revenue", fmt_money(kpis["Avg Order Revenue"]))
c4.metric("Avg Discount %", f"{kpis['Avg Discount %']:.2f}")
c5.metric("Avg Quantity", f"{kpis['Avg Quantity']:.2f}")

st.divider()

# Tabs
tab_overview, tab_eda, tab_cluster, tab_predict = st.tabs(
    ["Overview", "EDA", "Segmentation (Clustering)", "Prediction (Classification)"]
)

# -------------------------
# Overview
# -------------------------
with tab_overview:
    st.subheader("Overview")

    colA, colB = st.columns(2)

    with colA:
        cat_rev = (
            df_f.groupby("product_category")["total_revenue"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        fig = px.bar(cat_rev, x="product_category", y="total_revenue", title="Total Revenue by Category")
        fig.update_layout(height=450, font=dict(size=PLOTLY_FONT_SIZE))
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        reg_rev = (
            df_f.groupby("customer_region")["total_revenue"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        fig = px.bar(reg_rev, x="customer_region", y="total_revenue", title="Total Revenue by Region")
        fig.update_layout(height=450, font=dict(size=PLOTLY_FONT_SIZE))
        st.plotly_chart(fig, use_container_width=True)

    # Choropleth map
    reg_rev_map = df_f.groupby("customer_region")["total_revenue"].sum().reset_index()
    reg_rev_map = reg_rev_map.rename(columns={"total_revenue": "total_revenue"})
    st.plotly_chart(region_choropleth(reg_rev_map), use_container_width=True)

    monthly = df_f.groupby("month_name")["total_revenue"].sum().reset_index()
    fig = px.line(monthly, x="month_name", y="total_revenue", title="Monthly Revenue Trend")
    fig.update_layout(height=420, font=dict(size=PLOTLY_FONT_SIZE))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Data preview")
    st.dataframe(df_f.head(50), use_container_width=True, height=420)

# -------------------------
# EDA
# -------------------------
with tab_eda:
    st.subheader("Exploratory Data Analysis")

    numeric_choices = [
        "price", "discount_percent", "quantity_sold",
        "rating", "review_count", "discounted_price", "total_revenue"
    ]

    col1, col2, col3 = st.columns(3)
    with col1:
        x_col = st.selectbox("X axis", numeric_choices, index=numeric_choices.index("discount_percent"))
    with col2:
        y_col = st.selectbox("Y axis", numeric_choices, index=numeric_choices.index("total_revenue"))
    with col3:
        color_by = st.selectbox("Color by", ["product_category", "customer_region", "payment_method"], index=0)

    fig = px.scatter(
        df_f,
        x=x_col,
        y=y_col,
        color=color_by,
        hover_data=["order_id", "product_id", "product_category", "customer_region", "payment_method"],
        title=f"{y_col} vs {x_col} (colored by {color_by})",
        opacity=0.75,
    )
    fig.update_layout(height=520, font=dict(size=PLOTLY_FONT_SIZE))
    st.plotly_chart(fig, use_container_width=True)

    st.write("Distribution (choose a feature)")
    dist_col = st.selectbox("Distribution feature", numeric_choices, index=numeric_choices.index("total_revenue"))
    fig = px.histogram(df_f, x=dist_col, nbins=40, title=f"Distribution of {dist_col}")
    fig.update_layout(height=420, font=dict(size=PLOTLY_FONT_SIZE))
    st.plotly_chart(fig, use_container_width=True)


    corr = df_f[numeric_choices].corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=True, title="Correlation Heatmap (Numeric Features)")
    fig.update_layout(height=750, font=dict(size=PLOTLY_FONT_SIZE))
    st.plotly_chart(fig, use_container_width=True)

# -------------------------
# Clustering
# -------------------------
with tab_cluster:
    st.subheader("Segmentation using K-Means Clustering")

    colL, colR = st.columns([1, 2])

    with colL:
        st.write("Pick k (clusters) or let the app suggest it.")
        auto_k = st.checkbox("Auto-suggest best k (silhouette)", value=True)

        if auto_k and len(df_f) >= 50:
            sil_df, best_k = silhouette_by_k(df_f, 2, 8)
            k = int(best_k)
            st.success(f"Suggested best k = {k}")
            fig = px.line(sil_df, x="k", y="silhouette", markers=True, title="Silhouette Score vs k")
            fig.update_layout(height=360, font=dict(size=PLOTLY_FONT_SIZE))
            st.plotly_chart(fig, use_container_width=True)
        else:
            k = st.slider("k", 2, 8, 4, 1)

    clustered_df, summary, pca_df, features, evr = run_clustering(df_f, k)

    with colR:
        fig = px.scatter(
            pca_df.reset_index(drop=True),
            x="PC1", y="PC2",
            color="cluster",
            title=f"Cluster Visualization (PCA 2D) — k={k}",
            opacity=0.85
        )
        fig.update_layout(height=520, font=dict(size=PLOTLY_FONT_SIZE))
        st.plotly_chart(fig, use_container_width=True)

    st.write("Cluster summary (mean values)")
    st.dataframe(summary, use_container_width=True, height=320)

    st.write("Download clustered results")
    download_button(clustered_df, "Download clustered_orders.csv", "clustered_orders.csv")

    st.write("Clustered preview")
    st.dataframe(clustered_df.head(50), use_container_width=True, height=420)

# -------------------------
# Classification
# -------------------------
with tab_predict:
    st.subheader("Predict High Revenue Orders (Logistic Regression)")

    colA, colB = st.columns(2)
    with colA:
        top_q = st.slider("HighRevenue definition (top X% revenue)", 0.60, 0.90, 0.75, 0.01)
    with colB:
        proba_thr = st.slider("Probability threshold", 0.10, 0.90, 0.50, 0.05)

    auc, fpr, tpr, cm, thr_value, preds = run_classification(df_f, top_quantile=top_q, threshold_proba=proba_thr)

    st.metric("ROC-AUC", f"{auc:.3f}")
    st.write(f"Revenue threshold for HighRevenue: **{fmt_money(thr_value)}**")

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))
        fig.update_layout(
            title="ROC Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=520,
            font=dict(size=PLOTLY_FONT_SIZE)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cm_df = pd.DataFrame(cm, index=["True 0", "True 1"], columns=["Pred 0", "Pred 1"])
        fig = px.imshow(cm_df, text_auto=True, title="Confusion Matrix")
        fig.update_layout(height=520, font=dict(size=PLOTLY_FONT_SIZE))
        st.plotly_chart(fig, use_container_width=True)

    st.write("Prediction results (preview)")
    st.dataframe(preds.head(50), use_container_width=True, height=420)

    download_button(preds, "Download classification_predictions.csv", "classification_predictions.csv")