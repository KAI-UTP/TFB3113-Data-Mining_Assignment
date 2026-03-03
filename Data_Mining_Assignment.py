from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    classification_report,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA


# =========================
# Config
# =========================
BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "amazon_sales_dataset.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


# =========================
# IO + cleaning
# =========================
def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found at: {csv_path.resolve()}\n"
            f"Put amazon_sales_dataset.csv in the same folder as this script."
        )
    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Parse date
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    # Ensure numeric columns are numeric
    numeric_cols = [
        "price", "discount_percent", "quantity_sold",
        "rating", "review_count", "discounted_price", "total_revenue"
    ]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Drop rows with critical missing values
    df = df.dropna(subset=["order_date", "price", "quantity_sold", "total_revenue"])

    # Basic sanity filters
    df = df[df["price"] >= 0]
    df = df[df["quantity_sold"] > 0]
    df = df[df["total_revenue"] >= 0]

    # Fill remaining missing values
    if "discount_percent" in df.columns:
        df["discount_percent"] = df["discount_percent"].fillna(0)

    if "discounted_price" in df.columns:
        df["discounted_price"] = df["discounted_price"].fillna(df["price"])

    if "rating" in df.columns:
        df["rating"] = df["rating"].fillna(df["rating"].median())

    if "review_count" in df.columns:
        df["review_count"] = df["review_count"].fillna(0)

    # Time features
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.month

    print(f"[INFO] After cleaning: {len(df):,} rows")
    return df


def save_plot(fig, filename: str):
    path = OUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[SAVED] {path}")


# =========================
# Visualization helpers
# =========================
def plot_histograms(df: pd.DataFrame, cols: list[str]):
    for c in cols:
        fig = plt.figure()
        plt.hist(df[c].dropna(), bins=30)
        plt.title(f"Distribution of {c}")
        plt.xlabel(c)
        plt.ylabel("Count")
        save_plot(fig, f"dist_{c}.png")


def plot_boxplots(df: pd.DataFrame, cols: list[str]):
    for c in cols:
        fig = plt.figure()
        plt.boxplot(df[c].dropna(), vert=True)
        plt.title(f"Boxplot of {c}")
        plt.ylabel(c)
        save_plot(fig, f"box_{c}.png")


def plot_correlation(df: pd.DataFrame, cols: list[str]):
    corr = df[cols].corr(numeric_only=True)

    fig = plt.figure()
    plt.imshow(corr.values, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
    plt.yticks(range(len(cols)), cols)
    plt.title("Correlation Heatmap (Numeric Features)")
    save_plot(fig, "eda_correlation_heatmap.png")

    corr.to_csv(OUT_DIR / "eda_correlation_matrix.csv")
    print(f"[SAVED] {OUT_DIR / 'eda_correlation_matrix.csv'}")


def cluster_pca_plot(df_clustered: pd.DataFrame, feature_cols: list[str], label_col: str = "cluster"):
    data = df_clustered[feature_cols].dropna().copy()

    scaler = StandardScaler()
    X = scaler.fit_transform(data)

    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    fig = plt.figure()
    plt.scatter(X2[:, 0], X2[:, 1], c=df_clustered.loc[data.index, label_col], s=10)
    plt.title("Clusters (PCA 2D Projection)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    save_plot(fig, "cluster_pca_2d.png")

    evr = pca.explained_variance_ratio_
    (OUT_DIR / "cluster_pca_explained_variance.txt").write_text(
        f"PCA explained variance ratio: PC1={evr[0]:.4f}, PC2={evr[1]:.4f}, total={evr.sum():.4f}\n"
    )
    print(f"[SAVED] {OUT_DIR / 'cluster_pca_explained_variance.txt'}")


def classification_plots(y_test, y_proba, y_pred):
    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig = plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    save_plot(fig, "clf_roc_curve.png")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    disp.plot(ax=ax)
    plt.title("Confusion Matrix")
    save_plot(fig, "clf_confusion_matrix.png")


def build_html_report():
    pngs = sorted([p.name for p in OUT_DIR.glob("*.png")])

    html = []
    html.append("<html><head><meta charset='utf-8'><title>Amazon Sales DM Report</title></head><body>")
    html.append("<h1>Amazon Sales Data Mining Report (Auto-generated)</h1>")
    html.append("<p>All outputs are saved in the <b>outputs/</b> folder.</p>")
    html.append("<h2>Charts</h2>")

    for img in pngs:
        html.append(f"<h3>{img}</h3>")
        html.append(f"<img src='{img}' style='max-width:1000px;width:100%;border:1px solid #ddd;'/>")

    html.append("</body></html>")

    report_path = OUT_DIR / "report.html"
    report_path.write_text("\n".join(html), encoding="utf-8")
    print(f"[SAVED] {report_path} (Open this file in your browser)")


# =========================
# EDA
# =========================
def eda(df: pd.DataFrame):
    # Revenue by category
    cat_rev = (
        df.groupby("product_category")["total_revenue"]
        .sum()
        .sort_values(ascending=False)
    )
    fig = plt.figure()
    plt.bar(cat_rev.index.astype(str), cat_rev.values)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Total Revenue")
    plt.title("Total Revenue by Product Category")
    save_plot(fig, "eda_revenue_by_category.png")

    # Revenue by region
    reg_rev = (
        df.groupby("customer_region")["total_revenue"]
        .sum()
        .sort_values(ascending=False)
    )
    fig = plt.figure()
    plt.bar(reg_rev.index.astype(str), reg_rev.values)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Total Revenue")
    plt.title("Total Revenue by Region")
    save_plot(fig, "eda_revenue_by_region.png")

    # Monthly revenue trend
    monthly = (
        df.groupby(pd.Grouper(key="order_date", freq="M"))["total_revenue"]
        .sum()
        .reset_index()
    )
    fig = plt.figure()
    plt.plot(monthly["order_date"], monthly["total_revenue"])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Total Revenue")
    plt.title("Monthly Total Revenue Trend")
    save_plot(fig, "eda_monthly_revenue_trend.png")

    # Extra visuals
    numeric_cols = [
        "price", "discount_percent", "quantity_sold",
        "rating", "review_count", "discounted_price", "total_revenue"
    ]
    plot_histograms(df, numeric_cols)
    plot_boxplots(df, numeric_cols)
    plot_correlation(df, numeric_cols)

    # Save EDA tables
    cat_rev.to_csv(OUT_DIR / "eda_revenue_by_category.csv", header=True)
    reg_rev.to_csv(OUT_DIR / "eda_revenue_by_region.csv", header=True)
    monthly.to_csv(OUT_DIR / "eda_monthly_revenue_trend.csv", index=False)
    print("[INFO] EDA tables saved.")


# =========================
# Technique 1: Clustering
# =========================
def clustering(df: pd.DataFrame, k: int = 4):
    features = [
        "price", "discount_percent", "quantity_sold",
        "rating", "review_count", "discounted_price", "total_revenue"
    ]
    data = df[features].copy().dropna()

    scaler = StandardScaler()
    X = scaler.fit_transform(data)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    sil = silhouette_score(X, labels)
    print(f"[CLUSTER] k={k} silhouette_score={sil:.3f}")

    df_clustered = df.loc[data.index].copy()
    df_clustered["cluster"] = labels

    summary = df_clustered.groupby("cluster")[features].mean().round(3)
    print("\n[CLUSTER] Segment summary (means):\n", summary)

    df_clustered.to_csv(OUT_DIR / "clustered_orders.csv", index=False)
    summary.to_csv(OUT_DIR / "cluster_summary_means.csv")
    print(f"[SAVED] {OUT_DIR / 'clustered_orders.csv'}")
    print(f"[SAVED] {OUT_DIR / 'cluster_summary_means.csv'}")

    return df_clustered, summary, features


# =========================
# Technique 2: Classification
# =========================
def classification(df: pd.DataFrame):
    df = df.copy()

    threshold = df["total_revenue"].quantile(0.75)
    df["HighRevenue"] = (df["total_revenue"] >= threshold).astype(int)

    numeric_features = ["price", "discount_percent", "quantity_sold", "rating", "review_count"]
    categorical_features = ["product_category", "customer_region", "payment_method"]

    X = df[numeric_features + categorical_features].copy()
    y = df["HighRevenue"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = LogisticRegression(max_iter=2000)

    clf = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    print(f"\n[CLASSIFICATION] ROC-AUC = {auc:.3f}")
    print("\n[CLASSIFICATION] Report:\n", classification_report(y_test, y_pred))

    classification_plots(y_test, y_proba, y_pred)

    pred_out = X_test.copy()
    pred_out["HighRevenue_true"] = y_test.values
    pred_out["HighRevenue_proba"] = y_proba
    pred_out["HighRevenue_pred"] = y_pred
    pred_out.to_csv(OUT_DIR / "classification_predictions.csv", index=False)
    print(f"[SAVED] {OUT_DIR / 'classification_predictions.csv'}")

    (OUT_DIR / "high_revenue_threshold.txt").write_text(
        f"HighRevenue threshold (75th percentile of total_revenue) = {threshold}\n"
    )
    print(f"[SAVED] {OUT_DIR / 'high_revenue_threshold.txt'}")

    return auc


# =========================
# Main
# =========================
def main():
    df = load_data(CSV_PATH)
    df = clean_data(df)

    df.to_csv(OUT_DIR / "cleaned_amazon_sales.csv", index=False)
    print(f"[SAVED] {OUT_DIR / 'cleaned_amazon_sales.csv'}")

    eda(df)

    clustered_df, cluster_summary, cluster_features = clustering(df, k=4)
    cluster_pca_plot(clustered_df, cluster_features, label_col="cluster")

    auc = classification(df)

    build_html_report()

    print("\n✅ Done. Open outputs/report.html to see everything.")
    print(f"   - Classification ROC-AUC: {auc:.3f}")


if __name__ == "__main__":
    main()