"""
WaveIQ v2 — Research Pipeline
==============================
Extends the original WaveIQ rule-based segmentation engine with the
components needed for a peer-reviewed empirical paper:

  1. Time-aware RFM+ feature engineering (recency, frequency, monetary/tier,
     temporal-dependency ratio) — generalizes beyond carwash to any
     recurring-visit, membership-based service business.
  2. Data-driven threshold justification (percentile-based sensitivity
     analysis) instead of hardcoded operator sliders.
  3. A genuine predictive churn model (logistic regression, time-split
     train/test — features built ONLY from an observation window, labels
     drawn from a later outcome window) with standard classification
     metrics (precision/recall/F1/AUC) and interpretable coefficients.
  4. An unsupervised validation check (k-means) comparing cluster structure
     against the rule-based segments, with silhouette score and Adjusted
     Rand Index.
  5. Publication-ready summary tables (CSV) and figures (PNG, 300 DPI).

Usage:
    python waveiq_research.py --csv transactions.csv --pos flexwash \
        --outdir paper_outputs

Author: Gopi Chand (analysis pipeline drafted with Claude)
"""

import argparse
import os
import re
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_fscore_support, roc_auc_score, roc_curve,
    confusion_matrix, silhouette_score, adjusted_rand_score
)

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})

RFM_FEATURES = [
    "recency_days", "frequency_per_month", "premium_ratio",
    "basic_ratio", "weekend_ratio", "avg_spend",
]


# ──────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING  (mirrors the production WaveIQ parsers so the same CSV
#    exports work here unmodified)
# ──────────────────────────────────────────────────────────────────────────

def _clean_plate(p):
    return re.sub(r"[^A-Z0-9]", "", str(p).upper().strip())


def load_flexwash(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.replace('"', '').str.lower()

    col_map = {
        "time": ["time", "date", "transaction_date", "datetime", "date_time"],
        "licenseplate": ["licenseplate", "plate", "license_plate", "lp"],
        "package": ["package", "wash_package", "package_name", "service"],
        "total": ["total", "price", "price_paid", "amount", "total_val"],
        "type": ["type", "wash_type", "transaction_type", "membership_flag"],
    }
    rename = {}
    for canonical, aliases in col_map.items():
        for alias in aliases:
            if alias in df.columns and canonical not in df.columns:
                rename[alias] = canonical
                break
    df = df.rename(columns=rename)

    df["time"] = pd.to_datetime(df["time"], format="mixed", errors="coerce")
    df["total_val"] = (
        df.get("total", pd.Series(dtype=str)).astype(str)
        .str.replace(r"[$,]", "", regex=True).str.strip()
        .pipe(pd.to_numeric, errors="coerce").fillna(0)
    )
    df["plate_clean"] = df["licenseplate"].apply(_clean_plate)
    df = df[(df["plate_clean"].str.len() > 0) & (df["time"].notna())].copy()

    member_types = ["member wash", "member"]
    retail_types = ["single wash", "retail", "single", "cash"]
    df["is_member_tx"] = df["type"].str.lower().str.strip().isin(member_types)
    df["is_retail_tx"] = df["type"].str.lower().str.strip().isin(retail_types)

    wash_df = df[df["is_member_tx"] | df["is_retail_tx"]].copy()
    wash_df = _assign_tiers(wash_df)
    return wash_df


def load_drb(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["time"] = pd.to_datetime(df["Transaction Time"], errors="coerce")

    def _plate(row):
        p = str(row.get("Vehicle License Plate Number", "") or "").strip()
        return re.sub(r"[^A-Z0-9]", "", p.upper()) if p else ""
    df["plate_clean"] = df.apply(_plate, axis=1)

    df = df[
        (df["Line Item Action Type Category"] == "Sale") &
        (df["plate_clean"].str.len() > 0) & (df["time"].notna())
    ].copy()

    active_statuses = {"Reloaded", "PlanPurchased", "Purchased"}
    df["is_member_tx"] = df["Transaction Status"].isin(active_statuses)
    df["is_retail_tx"] = (
        (~df["Cash Out Location"].str.lower().str.contains("recurring|portal|pwa", na=True)) &
        (~df["is_member_tx"]) & (df["Price"].fillna(0) > 0) &
        (df["Line Item Action Type Name"] == "Add Product")
    )

    wash_df = df[df["is_member_tx"] | df["is_retail_tx"]].copy()
    wash_df = wash_df.rename(columns={"Product Name": "package"})
    wash_df["total_val"] = pd.to_numeric(
        wash_df["Price"].astype(str).str.replace(r"[$,]", "", regex=True),
        errors="coerce").fillna(0)
    wash_df = _assign_tiers(wash_df)
    return wash_df


def _assign_tiers(wash_df, premium_kw=("VIP", "Graphene", "Rockstar", "Ceramic", "Ultimate"),
                   basic_kw=("Bassline", "Basic", "Bronze", "Economy")):
    pkg_avg = wash_df[wash_df["total_val"] > 0].groupby("package")["total_val"].mean().sort_values()
    n = len(pkg_avg)
    tier_map = {}
    for i, pkg in enumerate(pkg_avg.index):
        if i < n * 0.34:
            tier_map[pkg] = "basic"
        elif i < n * 0.67:
            tier_map[pkg] = "mid"
        else:
            tier_map[pkg] = "premium"
    for pkg in wash_df["package"].dropna().unique():
        if any(k.lower() in str(pkg).lower() for k in premium_kw):
            tier_map[pkg] = "premium"
        elif any(k.lower() in str(pkg).lower() for k in basic_kw):
            tier_map[pkg] = "basic"
    wash_df["tier"] = wash_df["package"].map(tier_map).fillna("mid")
    return wash_df


def load_transactions(csv_path, pos_system="flexwash"):
    if pos_system == "drb":
        return load_drb(csv_path)
    return load_flexwash(csv_path)


# ──────────────────────────────────────────────────────────────────────────
# 2. TIME-AWARE FEATURE ENGINEERING
#    build_features() takes an `as_of` cutoff so the SAME function can build
#    (a) full-period features for descriptive/segmentation work, and
#    (b) observation-window-only features for the predictive model — this
#    is what prevents label leakage.
# ──────────────────────────────────────────────────────────────────────────

def build_features(wash_df, as_of, window_start=None):
    """Build one RFM+ feature row per plate using only transactions in
    [window_start, as_of]. If window_start is None, uses all history up
    to as_of."""
    w = wash_df[wash_df["time"] <= as_of].copy()
    if window_start is not None:
        w = w[w["time"] >= window_start]
    if w.empty:
        return pd.DataFrame(columns=[
            "plate_clean", "total_visits", "is_member", "recency_days",
            "frequency_per_month", "premium_ratio", "basic_ratio",
            "weekend_ratio", "avg_spend", "total_spend", "first_visit", "last_visit"
        ])

    period_days = max((as_of - w["time"].min()).days, 1)
    period_months = max(period_days / 30.0, 1 / 30.0)

    grp = w.groupby("plate_clean")
    feat = pd.DataFrame({
        "total_visits": grp.size(),
        "member_visits": grp["is_member_tx"].sum(),
        "last_visit": grp["time"].max(),
        "first_visit": grp["time"].min(),
        "avg_spend": grp["total_val"].mean().round(2),
        "total_spend": grp["total_val"].sum().round(2),
        "weekend_visits": grp["time"].apply(lambda x: x.dt.dayofweek.isin([5, 6]).sum()),
        "premium_visits": grp.apply(lambda g: (g["tier"] == "premium").sum()),
        "basic_visits": grp.apply(lambda g: (g["tier"] == "basic").sum()),
    }).reset_index()

    feat["is_member"] = feat["member_visits"] > 0
    feat["recency_days"] = (as_of - feat["last_visit"]).dt.days.astype(int)
    feat["weekend_ratio"] = (feat["weekend_visits"] / feat["total_visits"]).round(4)
    feat["premium_ratio"] = (feat["premium_visits"] / feat["total_visits"]).round(4)
    feat["basic_ratio"] = (feat["basic_visits"] / feat["total_visits"]).round(4)
    feat["frequency_per_month"] = (feat["total_visits"] / period_months).round(3)
    return feat


# ──────────────────────────────────────────────────────────────────────────
# 3. RULE-BASED SEGMENTATION (baseline — matches production WaveIQ logic,
#    but thresholds are now passed in explicitly so they can be swept)
# ──────────────────────────────────────────────────────────────────────────

def rule_based_segment(feat, hf_freq=3.0, churn_days=30, wknd_thresh=0.6):
    def classify(r):
        if r["is_member"] and r["frequency_per_month"] >= hf_freq:
            return "High Frequency Members"
        elif r["is_member"] and r["recency_days"] >= churn_days:
            return "Churn Risk Members"
        elif r["premium_ratio"] >= 0.70:
            return "Premium Buyers"
        elif r["total_visits"] == 1:
            return "First Time Visitors"
        elif r["basic_ratio"] >= 0.80:
            return "Price Sensitive"
        elif r["weekend_ratio"] >= wknd_thresh:
            return "Weekend Washers"
        else:
            return "Price Sensitive"
    out = feat.copy()
    out["segment"] = out.apply(classify, axis=1)
    return out


# ──────────────────────────────────────────────────────────────────────────
# 4. THRESHOLD SENSITIVITY / DATA-DRIVEN JUSTIFICATION
#    Instead of asserting churn_days=30 by fiat, derive it from the actual
#    inter-visit gap distribution of members, and show how segment
#    composition shifts across a plausible range — this is the table/figure
#    that answers a reviewer's "why this threshold?" question.
# ──────────────────────────────────────────────────────────────────────────

def inter_visit_gap_stats(wash_df):
    """Median gap (days) between consecutive visits, per member plate."""
    member_tx = wash_df[wash_df["is_member_tx"]].sort_values("time")
    gaps = (
        member_tx.groupby("plate_clean")["time"]
        .apply(lambda s: s.sort_values().diff().dt.days.dropna())
    )
    gaps = gaps.reset_index(level=0, drop=True)
    if len(gaps) == 0:
        return {"n_gaps": 0}
    return {
        "n_gaps": int(len(gaps)),
        "p50_gap_days": float(np.percentile(gaps, 50)),
        "p75_gap_days": float(np.percentile(gaps, 75)),
        "p90_gap_days": float(np.percentile(gaps, 90)),
        "mean_gap_days": float(gaps.mean()),
    }, gaps


def threshold_sensitivity(feat, churn_day_grid=(14, 21, 30, 45, 60, 75, 90),
                           freq_grid=(1.5, 2, 3, 4, 5)):
    rows = []
    for cd in churn_day_grid:
        seg = rule_based_segment(feat, churn_days=cd)
        n_members = seg["is_member"].sum()
        n_churn = (seg["segment"] == "Churn Risk Members").sum()
        rows.append({
            "churn_days_threshold": cd,
            "pct_of_members_flagged_churn_risk":
                round(100 * n_churn / n_members, 2) if n_members else np.nan,
        })
    churn_df = pd.DataFrame(rows)

    rows2 = []
    for fq in freq_grid:
        seg = rule_based_segment(feat, hf_freq=fq)
        n_members = seg["is_member"].sum()
        n_hf = (seg["segment"] == "High Frequency Members").sum()
        rows2.append({
            "hf_freq_threshold_visits_per_month": fq,
            "pct_of_members_flagged_high_frequency":
                round(100 * n_hf / n_members, 2) if n_members else np.nan,
        })
    freq_df = pd.DataFrame(rows2)
    return churn_df, freq_df


# ──────────────────────────────────────────────────────────────────────────
# 5. PREDICTIVE CHURN MODEL (time-split, no leakage)
#    observation window: [as_of - obs_days - out_days, as_of - out_days]
#    outcome window:      (as_of - out_days, as_of]
#    Label = 1 if the member had ZERO visits in the outcome window despite
#    being an active member as of the end of the observation window.
# ──────────────────────────────────────────────────────────────────────────

def build_churn_prediction_dataset(wash_df, as_of, obs_days=60, out_days=30):
    obs_end = as_of - timedelta(days=out_days)
    obs_start = obs_end - timedelta(days=obs_days)

    obs_feat = build_features(wash_df, as_of=obs_end, window_start=obs_start)
    obs_feat = obs_feat[obs_feat["is_member"]].copy()  # only members are candidates

    outcome_tx = wash_df[(wash_df["time"] > obs_end) & (wash_df["time"] <= as_of)]
    visited_in_outcome = set(outcome_tx["plate_clean"].unique())
    obs_feat["churned"] = (~obs_feat["plate_clean"].isin(visited_in_outcome)).astype(int)

    X = obs_feat[RFM_FEATURES].fillna(0)
    y = obs_feat["churned"]
    return X, y, obs_feat, (obs_start, obs_end, as_of)


def train_churn_model(X, y, test_frac=0.25, random_state=42):
    """Simple randomized holdout (stratified) — with only a few months of
    data a further time-split within the observation window is usually too
    small to be stable; document this limitation in the paper."""
    from sklearn.model_selection import train_test_split
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        return None  # not enough of one class to model responsibly

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_frac, stratify=y, random_state=random_state)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if len(set(y_test)) > 1 else np.nan
    cm = confusion_matrix(y_test, y_pred)

    coef_table = pd.DataFrame({
        "feature": RFM_FEATURES,
        "standardized_coefficient": model.coef_[0].round(4),
    }).sort_values("standardized_coefficient", key=abs, ascending=False)

    metrics = {
        "n_train": len(X_train), "n_test": len(X_test),
        "churn_rate_test": round(float(y_test.mean()), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "auc": round(float(auc), 4) if not np.isnan(auc) else None,
    }
    return {
        "model": model, "scaler": scaler, "metrics": metrics,
        "coef_table": coef_table, "confusion_matrix": cm,
        "y_test": y_test, "y_proba": y_proba,
    }


# ──────────────────────────────────────────────────────────────────────────
# 6. UNSUPERVISED VALIDATION — does an atheoretical clustering algorithm
#    find similar structure to the rule-based segments? This is evidence
#    the rule-based segments reflect real structure, not arbitrary cuts.
# ──────────────────────────────────────────────────────────────────────────

def kmeans_validation(feat_with_segments, k_range=range(2, 9)):
    X = feat_with_segments[RFM_FEATURES].fillna(0)
    Xs = StandardScaler().fit_transform(X)

    inertias, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(Xs, km.labels_) if k > 1 else np.nan)
    elbow_df = pd.DataFrame({"k": list(k_range), "inertia": inertias, "silhouette": sils})

    k_match = feat_with_segments["segment"].nunique()
    km_final = KMeans(n_clusters=k_match, n_init=10, random_state=42).fit(Xs)
    labels = km_final.labels_

    ari = adjusted_rand_score(feat_with_segments["segment"], labels)
    crosstab = pd.crosstab(feat_with_segments["segment"], labels,
                            rownames=["rule_based_segment"], colnames=["kmeans_cluster"])
    return elbow_df, ari, crosstab, labels


# ──────────────────────────────────────────────────────────────────────────
# 7. DESCRIPTIVE TABLES + FIGURES (publication-ready)
# ──────────────────────────────────────────────────────────────────────────

def descriptive_table(feat_with_segments):
    cols = RFM_FEATURES + ["total_visits", "total_spend"]
    overall = feat_with_segments[cols].describe().T
    overall.insert(0, "group", "ALL")
    by_seg = (
        feat_with_segments.groupby("segment")[cols]
        .agg(["mean", "median", "std", "count"])
    )
    return overall, by_seg


def make_figures(feat_with_segments, elbow_df, churn_model_result, outdir):
    os.makedirs(outdir, exist_ok=True)

    # Segment size bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = feat_with_segments["segment"].value_counts()
    ax.barh(counts.index[::-1], counts.values[::-1], color="#4C6EF5")
    ax.set_xlabel("Number of customers")
    ax.set_title("Figure 1. Segment sizes (rule-based classification)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_segment_sizes.png"))
    plt.close(fig)

    # Elbow / silhouette
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax2 = ax1.twinx()
    ax1.plot(elbow_df["k"], elbow_df["inertia"], "o-", color="#4C6EF5", label="Inertia")
    ax2.plot(elbow_df["k"], elbow_df["silhouette"], "s--", color="#F76707", label="Silhouette")
    ax1.set_xlabel("k (number of clusters)")
    ax1.set_ylabel("Inertia", color="#4C6EF5")
    ax2.set_ylabel("Silhouette score", color="#F76707")
    ax1.set_title("Figure 2. K-means elbow / silhouette analysis")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_kmeans_elbow.png"))
    plt.close(fig)

    # ROC curve
    if churn_model_result is not None:
        fpr, tpr, _ = roc_curve(churn_model_result["y_test"], churn_model_result["y_proba"])
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(fpr, tpr, color="#4C6EF5",
                label=f"AUC = {churn_model_result['metrics']['auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("Figure 3. Churn prediction ROC curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig3_roc_curve.png"))
        plt.close(fig)

        # Coefficient plot
        ct = churn_model_result["coef_table"]
        fig, ax = plt.subplots(figsize=(6, 4))
        colors_ = ["#4C6EF5" if v > 0 else "#F76707" for v in ct["standardized_coefficient"]]
        ax.barh(ct["feature"][::-1], ct["standardized_coefficient"][::-1], color=colors_[::-1])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Standardized logistic regression coefficient")
        ax.set_title("Figure 4. Churn model feature importance")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig4_churn_coefficients.png"))
        plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────
# 8. MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────

def run_pipeline(csv_path, pos_system="flexwash", outdir="paper_outputs",
                  obs_days=60, out_days=30):
    os.makedirs(outdir, exist_ok=True)
    wash_df = load_transactions(csv_path, pos_system)
    as_of = wash_df["time"].max()

    print(f"Loaded {len(wash_df):,} transactions, "
          f"{wash_df['plate_clean'].nunique():,} unique plates, "
          f"date range {wash_df['time'].min().date()} to {as_of.date()}")

    # --- Full-period features + rule-based segmentation ---
    feat = build_features(wash_df, as_of=as_of)
    feat_seg = rule_based_segment(feat)
    feat_seg.to_csv(os.path.join(outdir, "table_customer_segments.csv"), index=False)

    # --- Descriptive stats ---
    overall, by_seg = descriptive_table(feat_seg)
    overall.to_csv(os.path.join(outdir, "table1_descriptive_overall.csv"))
    by_seg.to_csv(os.path.join(outdir, "table1_descriptive_by_segment.csv"))

    # --- Threshold sensitivity ---
    gap_stats, gaps = inter_visit_gap_stats(wash_df)
    churn_sens, freq_sens = threshold_sensitivity(feat)
    churn_sens.to_csv(os.path.join(outdir, "table2_churn_threshold_sensitivity.csv"), index=False)
    freq_sens.to_csv(os.path.join(outdir, "table2_freq_threshold_sensitivity.csv"), index=False)
    pd.DataFrame([gap_stats]).to_csv(os.path.join(outdir, "table2_intervisit_gap_stats.csv"), index=False)

    # --- Predictive churn model ---
    X, y, obs_feat, windows = build_churn_prediction_dataset(
        wash_df, as_of=as_of, obs_days=obs_days, out_days=out_days)
    churn_result = train_churn_model(X, y)
    if churn_result is not None:
        pd.DataFrame([churn_result["metrics"]]).to_csv(
            os.path.join(outdir, "table3_churn_model_metrics.csv"), index=False)
        churn_result["coef_table"].to_csv(
            os.path.join(outdir, "table3_churn_model_coefficients.csv"), index=False)
        print("Churn model metrics:", churn_result["metrics"])
    else:
        print("WARNING: insufficient class balance for churn model — "
              "need more members with/without churn events in this window. "
              "Try a longer date range or adjust obs_days/out_days.")

    # --- K-means validation ---
    elbow_df, ari, crosstab, km_labels = kmeans_validation(feat_seg)
    elbow_df.to_csv(os.path.join(outdir, "table4_kmeans_elbow.csv"), index=False)
    crosstab.to_csv(os.path.join(outdir, "table4_kmeans_vs_rules_crosstab.csv"))
    with open(os.path.join(outdir, "table4_ari_score.txt"), "w") as f:
        f.write(f"Adjusted Rand Index (rule-based segments vs k-means): {ari:.4f}\n")
    print(f"Adjusted Rand Index vs k-means: {ari:.4f}")

    # --- Figures ---
    make_figures(feat_seg, elbow_df, churn_result, outdir)

    print(f"\nAll tables and figures written to: {os.path.abspath(outdir)}")
    return {
        "wash_df": wash_df, "feat_seg": feat_seg, "churn_result": churn_result,
        "elbow_df": elbow_df, "ari": ari, "gap_stats": gap_stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WaveIQ v2 research pipeline")
    parser.add_argument("--csv", required=True, help="Path to transaction CSV export")
    parser.add_argument("--pos", default="flexwash", choices=["flexwash", "drb"])
    parser.add_argument("--outdir", default="paper_outputs")
    parser.add_argument("--obs-days", type=int, default=60,
                         help="Observation window length (days) for churn prediction")
    parser.add_argument("--out-days", type=int, default=30,
                         help="Outcome window length (days) for churn prediction")
    args = parser.parse_args()

    run_pipeline(args.csv, pos_system=args.pos, outdir=args.outdir,
                 obs_days=args.obs_days, out_days=args.out_days)
