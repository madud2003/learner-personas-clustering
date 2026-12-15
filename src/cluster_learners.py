"""Duolingo Learner Personas Clustering Pipeline.

Loads ``learners.csv``, handles anomalous/bot-like accounts and skewed/missing
features, selects k=5 via elbow and silhouette analysis, compares K-Means
against Ward hierarchical clustering and Gaussian Mixture Models (GMM),
profiles each persona, generates supporting charts, and saves ``clusters.csv``.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

ALL_BEHAVIOR_COLS = [
    "courses_active",
    "days_active_last_30",
    "sessions_per_week",
    "avg_session_minutes",
    "longest_streak_days",
    "lessons_completed_90d",
    "xp_earned_90d",
    "share_sessions_weekend",
    "share_sessions_morning",
    "leaderboard_weeks_joined",
    "share_lessons_new_content",
    "days_since_last_active",
]

# Feature set used for clustering: excludes `courses_active` (uncorrelated with
# all behavioral features, |r| <= 0.023) and `xp_earned_90d` (r = 0.97 collinear
# with `lessons_completed_90d`, preventing volume double-weighting).
CLUSTER_COLS = [
    "days_active_last_30",
    "sessions_per_week",
    "avg_session_minutes",
    "longest_streak_days",
    "lessons_completed_90d",
    "share_sessions_weekend",
    "share_sessions_morning",
    "leaderboard_weeks_joined",
    "share_lessons_new_content",
    "days_since_last_active",
]

SKEWED_COLS = [
    "sessions_per_week",
    "avg_session_minutes",
    "longest_streak_days",
    "lessons_completed_90d",
    "days_since_last_active",
]

BOT_LABEL = "Anomalous / Bot-Like Accounts"

PERSONA_ORDER = [
    "Morning Habit Builders",
    "Casual Drifters",
    "Weekend Bingers",
    "Competitive Power Learners",
    "Pre-Trip Crammers",
    BOT_LABEL,
]

PALETTE = {
    "Morning Habit Builders": "#2ca02c",
    "Casual Drifters": "#7f7f7f",
    "Weekend Bingers": "#ff7f0e",
    "Competitive Power Learners": "#1f77b4",
    "Pre-Trip Crammers": "#9467bd",
    BOT_LABEL: "#d62728",
}


def detect_bot_accounts(df: pd.DataFrame) -> pd.Series:
    """Identify automated / XP-farming accounts whose activity is non-human.

    Specifically isolates the separated cluster of accounts executing >= 120
    sessions/week (~17+ per day) at <= 2.0 minutes/session while completing
    >= 4,000 lessons in 90 days (~44+ lessons/day).
    """
    return (
        (df["sessions_per_week"] >= 120)
        & (df["avg_session_minutes"] <= 2.0)
        & (df["lessons_completed_90d"] >= 4000)
    )


def preprocess_features(df_clean: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Log-transform right-skewed columns, standardize, and KNN-impute missing values."""
    X_df = df_clean[CLUSTER_COLS].copy()
    for col in SKEWED_COLS:
        X_df[col] = np.log1p(X_df[col])

    scaler = StandardScaler()
    X_scaled_with_na = scaler.fit_transform(X_df)

    imputer = KNNImputer(n_neighbors=10)
    X_scaled = imputer.fit_transform(X_scaled_with_na)
    return X_scaled, X_df


def assign_persona_names(df_clean: pd.DataFrame, raw_labels: np.ndarray) -> pd.Series:
    """Map numeric cluster IDs to human-readable persona names deterministically."""
    temp = df_clean[CLUSTER_COLS].copy()
    temp["raw_cluster"] = raw_labels
    meds = temp.groupby("raw_cluster")[CLUSTER_COLS].median()

    name_map: dict[int, str] = {}
    for cid, row in meds.iterrows():
        if row["share_sessions_morning"] > 0.55:
            name_map[int(cid)] = "Morning Habit Builders"
        elif row["share_sessions_weekend"] > 0.70:
            name_map[int(cid)] = "Weekend Bingers"
        elif row["leaderboard_weeks_joined"] >= 8:
            name_map[int(cid)] = "Competitive Power Learners"
        elif row["days_since_last_active"] >= 20 and row["share_lessons_new_content"] >= 0.80:
            name_map[int(cid)] = "Pre-Trip Crammers"
        else:
            name_map[int(cid)] = "Casual Drifters"

    if len(set(name_map.values())) != 5:
        raise ValueError(f"Expected 5 distinct personas, got mapping: {name_map}")

    return pd.Series(raw_labels, index=df_clean.index).map(name_map)


def align_labels(ref: np.ndarray, alt: np.ndarray) -> np.ndarray:
    """Align integer labels `alt` to match `ref` via Hungarian optimal matching."""
    ct = pd.crosstab(ref, alt)
    r_idx, c_idx = linear_sum_assignment(-ct.values)
    mapping = {ct.columns[c]: ct.index[r] for r, c in zip(r_idx, c_idx)}
    return pd.Series(alt).map(mapping).to_numpy()


def evaluate_k_range(X: np.ndarray, k_values: range) -> pd.DataFrame:
    """Compute K-Means, Ward, and GMM quality metrics across candidate k values."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE)
        km_labels = km.fit_predict(X)
        gmm_tied = GaussianMixture(
            n_components=k, covariance_type="tied", reg_covar=1e-3, n_init=10, random_state=RANDOM_STATE
        ).fit(X)
        rows.append(
            {
                "k": k,
                "kmeans_inertia": km.inertia_,
                "kmeans_silhouette": silhouette_score(X, km_labels),
                "kmeans_calinski_harabasz": calinski_harabasz_score(X, km_labels),
                "kmeans_davies_bouldin": davies_bouldin_score(X, km_labels),
                "gmm_tied_bic": gmm_tied.bic(X),
            }
        )
    return pd.DataFrame(rows)


def compare_methods(X: np.ndarray, k: int = 5) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Fit K-Means, Ward hierarchical clustering, and GMMs at k=5 and compare via ARI."""
    km = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE).fit_predict(X)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    gmm_tied = GaussianMixture(
        n_components=k, covariance_type="tied", reg_covar=1e-3, n_init=10, random_state=RANDOM_STATE
    ).fit_predict(X)
    gmm_full = GaussianMixture(
        n_components=k, covariance_type="full", reg_covar=1e-3, n_init=10, random_state=RANDOM_STATE
    ).fit_predict(X)

    models = {
        "K-Means (k=5)": km,
        "Ward Hierarchical (k=5)": align_labels(km, ward),
        "GMM Tied Covariance (k=5)": align_labels(km, gmm_tied),
        "GMM Full Covariance (k=5)": align_labels(km, gmm_full),
    }

    records = []
    for name, labels in models.items():
        records.append(
            {
                "method": name,
                "silhouette": round(silhouette_score(X, labels), 4),
                "calinski_harabasz": round(calinski_harabasz_score(X, labels), 1),
                "davies_bouldin": round(davies_bouldin_score(X, labels), 3),
                "ari_vs_kmeans": round(adjusted_rand_score(km, labels), 4),
            }
        )
    return models, pd.DataFrame(records)


def build_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Compute size, share, medians, and subscription/notification rates for every cluster."""
    df_p = df.copy()
    df_p["is_super"] = (df_p["subscription"] == "super").astype(float) * 100.0
    df_p["notif_on"] = (df_p["notifications_enabled"] == "yes").astype(float) * 100.0

    counts = df_p["cluster"].value_counts().reindex(PERSONA_ORDER)
    meds = df_p.groupby("cluster")[ALL_BEHAVIOR_COLS].median().reindex(PERSONA_ORDER)
    rates = df_p.groupby("cluster")[["is_super", "notif_on"]].mean().reindex(PERSONA_ORDER)

    summary = meds.copy()
    summary.insert(0, "pct_of_learners", (counts / len(df_p) * 100.0).round(2))
    summary.insert(0, "count", counts.astype(int))
    summary["super_pct"] = rates["is_super"].round(1)
    summary["notifications_on_pct"] = rates["notif_on"].round(1)
    return summary.round(2)


def plot_distributions_and_skew(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot raw vs log1p histograms for heavily right-skewed behavioral metrics."""
    fig, axes = plt.subplots(len(SKEWED_COLS), 2, figsize=(12, 14))
    for i, col in enumerate(SKEWED_COLS):
        vals = df[col].dropna()
        skew_raw = vals.skew()
        log_vals = np.log1p(vals)
        skew_log = log_vals.skew()

        sns.histplot(vals, bins=40, ax=axes[i, 0], color="#4c72b0", edgecolor="none")
        axes[i, 0].set_title(f"{col} — Raw (skew = {skew_raw:.2f})", fontsize=10, fontweight="bold")
        axes[i, 0].set_xlabel("")

        sns.histplot(log_vals, bins=40, ax=axes[i, 1], color="#55a868", edgecolor="none")
        axes[i, 1].set_title(f"log1p({col}) — Transformed (skew = {skew_log:.2f})", fontsize=10, fontweight="bold")
        axes[i, 1].set_xlabel("")

    fig.suptitle("Skewness Before and After log1p Transformation", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(out_dir / "01_distributions_and_skew.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Pearson correlation matrix across all 12 numeric behavior features."""
    corr = df[ALL_BEHAVIOR_COLS].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(
        "Behavioral Feature Correlations\n(xp_earned_90d & lessons_completed_90d r = 0.97; courses_active r ≈ 0.00)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "02_correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_anomalies(df: pd.DataFrame, bot_mask: pd.Series, out_dir: Path) -> None:
    """Visualize the 31 isolated bot-like accounts against normal human learners."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    human = df[~bot_mask]
    bots = df[bot_mask]

    axes[0].scatter(
        human["sessions_per_week"],
        human["avg_session_minutes"],
        s=12,
        alpha=0.35,
        color="#4c72b0",
        label=f"Human Learners (n={len(human):,})",
    )
    axes[0].scatter(
        bots["sessions_per_week"],
        bots["avg_session_minutes"],
        s=45,
        alpha=0.9,
        color="#d62728",
        edgecolor="black",
        linewidth=0.5,
        label=f"Bot-Like Accounts (n={len(bots)})",
    )
    axes[0].axvline(120, color="#d62728", linestyle="--", alpha=0.6)
    axes[0].axhline(2.0, color="#d62728", linestyle="--", alpha=0.6)
    axes[0].set_xlabel("Sessions per Week")
    axes[0].set_ylabel("Avg Session Minutes")
    axes[0].set_title("High-Frequency Micro-Session Burst Pattern", fontweight="bold")
    axes[0].legend(loc="upper right")

    axes[1].scatter(
        human["lessons_completed_90d"],
        human["xp_earned_90d"] / 1000.0,
        s=12,
        alpha=0.35,
        color="#4c72b0",
        label="Human Learners",
    )
    axes[1].scatter(
        bots["lessons_completed_90d"],
        bots["xp_earned_90d"] / 1000.0,
        s=45,
        alpha=0.9,
        color="#d62728",
        edgecolor="black",
        linewidth=0.5,
        label="Bot-Like Accounts",
    )
    axes[1].set_xlabel("Lessons Completed (90 Days)")
    axes[1].set_ylabel("XP Earned (90 Days, Thousands)")
    axes[1].set_title("Extreme 90-Day Volume (4,147–8,924 Lessons)", fontweight="bold")
    axes[1].legend(loc="upper left")

    fig.suptitle("Detection of Non-Human / Bot-Like Accounts (Set Aside Before Clustering)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "03_anomaly_detection.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_k_selection(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot K-Means Elbow (inertia), Silhouette Score, and GMM BIC across k."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(metrics_df["k"], metrics_df["kmeans_inertia"] / 1000.0, marker="o", linewidth=2, color="#1f77b4")
    axes[0].axvline(5, color="#d62728", linestyle="--", alpha=0.7, label="Selected k = 5")
    axes[0].set_title("Elbow Method (K-Means Inertia)", fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (Thousands)")
    axes[0].set_xticks(metrics_df["k"])
    axes[0].legend()

    axes[1].plot(metrics_df["k"], metrics_df["kmeans_silhouette"], marker="s", linewidth=2, color="#2ca02c")
    axes[1].axvline(5, color="#d62728", linestyle="--", alpha=0.7, label="Local peak at k = 5 (0.232)")
    axes[1].set_title("Silhouette Score vs. k", fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(metrics_df["k"])
    axes[1].legend()

    axes[2].plot(metrics_df["k"], metrics_df["gmm_tied_bic"] / 1000.0, marker="^", linewidth=2, color="#9467bd")
    axes[2].axvline(5, color="#d62728", linestyle="--", alpha=0.7, label="BIC flattens after k = 5")
    axes[2].set_title("GMM (Tied Covariance) BIC", fontweight="bold")
    axes[2].set_xlabel("Number of Clusters (k)")
    axes[2].set_ylabel("BIC (Thousands, lower is better)")
    axes[2].set_xticks(metrics_df["k"])
    axes[2].legend()

    fig.suptitle("Model Selection Across k = 2 to 10 (5,969 Human Learners)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "04_k_selection_elbow_silhouette.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_method_comparison_pca(
    X: np.ndarray,
    df_clean: pd.DataFrame,
    models: dict[str, np.ndarray],
    comp_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot 2D PCA projections comparing K-Means, Ward Hierarchical, and GMM (Tied)."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    var1, var2 = pca.explained_variance_ratio_ * 100.0

    # Map integer cluster IDs using K-Means persona names
    km_labels = models["K-Means (k=5)"]
    persona_series = assign_persona_names(df_clean, km_labels)
    id_to_name = (
        pd.DataFrame({"id": km_labels, "name": persona_series.values})
        .drop_duplicates()
        .set_index("id")["name"]
        .to_dict()
    )

    selected_methods = ["K-Means (k=5)", "Ward Hierarchical (k=5)", "GMM Tied Covariance (k=5)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=True, sharey=True)

    for ax, mname in zip(axes, selected_methods):
        labels = models[mname]
        ari = comp_df.loc[comp_df["method"] == mname, "ari_vs_kmeans"].values[0]
        sil = comp_df.loc[comp_df["method"] == mname, "silhouette"].values[0]
        for cid, pname in sorted(id_to_name.items(), key=lambda x: PERSONA_ORDER.index(x[1])):
            mask = labels == cid
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=10,
                alpha=0.45,
                color=PALETTE[pname],
                label=pname,
            )
        ax.set_title(f"{mname}\nARI vs K-Means = {ari:.3f} | Sil = {sil:.3f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"PC1 ({var1:.1f}% var)")

    axes[0].set_ylabel(f"PC2 ({var2:.1f}% var)")
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="lower center", ncol=5, frameon=True, markerscale=2.2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Clustering Agreement in 2D PCA Space (K-Means vs. Ward vs. GMM)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_dir / "05_method_comparison_pca.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_persona_profiles(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """Create a normalized behavioral heatmap + segment size & conversion bar chart."""
    profile_cols = [
        "days_active_last_30",
        "sessions_per_week",
        "avg_session_minutes",
        "longest_streak_days",
        "lessons_completed_90d",
        "share_sessions_weekend",
        "share_sessions_morning",
        "leaderboard_weeks_joined",
        "share_lessons_new_content",
        "days_since_last_active",
        "super_pct",
        "notifications_on_pct",
    ]
    pretty_cols = [
        "Days Active\n(Last 30d)",
        "Sessions /\nWeek",
        "Session\nMinutes",
        "Longest\nStreak (d)",
        "Lessons\n(90d)",
        "Weekend\nShare",
        "Morning\nShare",
        "Leaderboard\nWeeks",
        "New Content\nShare",
        "Days Since\nActive",
        "Super\nSub %",
        "Notifs\nOn %",
    ]

    raw_mat = summary_df[profile_cols].copy()
    # Min-max scale columns across the 5 human personas (or all 6 rows with log on extreme counts for color readability)
    color_mat = raw_mat.copy()
    for c in ["sessions_per_week", "avg_session_minutes", "longest_streak_days", "lessons_completed_90d", "days_since_last_active"]:
        color_mat[c] = np.log1p(color_mat[c])
    norm_mat = (color_mat - color_mat.min()) / (color_mat.max() - color_mat.min())

    annot_df = raw_mat.copy().astype(object)
    for c in raw_mat.columns:
        for idx in raw_mat.index:
            val = raw_mat.loc[idx, c]
            if c in ["days_active_last_30", "longest_streak_days", "lessons_completed_90d", "leaderboard_weeks_joined", "days_since_last_active"]:
                annot_df.loc[idx, c] = f"{int(round(val)):,}"
            elif c in ["super_pct", "notifications_on_pct"]:
                annot_df.loc[idx, c] = f"{val:.1f}%"
            elif c in ["share_sessions_weekend", "share_sessions_morning", "share_lessons_new_content"]:
                annot_df.loc[idx, c] = f"{val:.2f}"
            else:
                annot_df.loc[idx, c] = f"{val:.1f}"

    fig = plt.figure(figsize=(15, 6.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1.3], wspace=0.08)

    ax_hm = fig.add_subplot(gs[0])
    sns.heatmap(
        norm_mat,
        annot=annot_df,
        fmt="",
        cmap="YlGnBu",
        cbar=False,
        linewidths=0.6,
        xticklabels=pretty_cols,
        yticklabels=[f"{idx} (n={summary_df.loc[idx, 'count']:,})" for idx in summary_df.index],
        ax=ax_hm,
    )
    ax_hm.set_title("Persona Behavioral Signatures (Medians; Super & Notif Rates in %)", fontsize=12, fontweight="bold", pad=10)
    ax_hm.set_ylabel("")
    ax_hm.tick_params(axis="x", rotation=0, labelsize=8.5)
    ax_hm.tick_params(axis="y", labelsize=9.5)

    ax_bar = fig.add_subplot(gs[1])
    y_pos = np.arange(len(summary_df))
    colors = [PALETTE[name] for name in summary_df.index]
    ax_bar.barh(y_pos, summary_df["pct_of_learners"], color=colors, edgecolor="black", linewidth=0.5)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([])
    ax_bar.invert_yaxis()
    ax_bar.grid(axis="y", visible=False)
    ax_bar.set_xlabel("% of 6,000 Learners")
    ax_bar.set_title("Segment Share", fontsize=12, fontweight="bold", pad=10)
    ax_bar.set_xlim(0, 36)
    for y, pct in zip(y_pos, summary_df["pct_of_learners"]):
        ax_bar.text(pct + 0.6, y, f"{pct:.1f}%", va="center", fontsize=9, fontweight="bold")

    fig.savefig(out_dir / "06_persona_profiles_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    charts_dir = root / "charts"
    outputs_dir = root / "outputs"
    charts_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_csv(root / "learners.csv")
    bot_mask = detect_bot_accounts(df)
    df_clean = df[~bot_mask].copy()

    X_scaled, _ = preprocess_features(df_clean)

    # Evaluate k=2..10
    k_metrics = evaluate_k_range(X_scaled, range(2, 11))
    k_metrics.to_csv(outputs_dir / "k_selection_metrics.csv", index=False)

    # Fit K-Means (k=5) and compare with Ward & GMM
    models, comp_df = compare_methods(X_scaled, k=5)
    comp_df.to_csv(outputs_dir / "model_comparison.csv", index=False)

    # Assign final persona labels
    df["cluster"] = BOT_LABEL
    df.loc[~bot_mask, "cluster"] = assign_persona_names(df_clean, models["K-Means (k=5)"]).values

    # Save clusters.csv
    clusters_out = df[["learner_id", "cluster"]]
    clusters_out.to_csv(root / "clusters.csv", index=False)

    # Profile summary
    summary = build_profiles(df)
    summary.to_csv(outputs_dir / "cluster_profiles.csv")

    # Generate charts
    plot_distributions_and_skew(df, charts_dir)
    plot_correlation_heatmap(df, charts_dir)
    plot_anomalies(df, bot_mask, charts_dir)
    plot_k_selection(k_metrics, charts_dir)
    plot_method_comparison_pca(X_scaled, df_clean, models, comp_df, charts_dir)
    plot_persona_profiles(summary, charts_dir)

    print("=== K SELECTION METRICS ===")
    print(k_metrics.round(4).to_string(index=False))
    print("\n=== MODEL COMPARISON (k=5) ===")
    print(comp_df.to_string(index=False))
    print("\n=== PERSONA PROFILES ===")
    print(summary.to_string())
    print(f"\nSaved clusters.csv with {len(clusters_out):,} rows.")


if __name__ == "__main__":
    main()
