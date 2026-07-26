"""
Ancestry-stratified ML models for hypertension biomarker discovery.

Trains one model per ancestry group using only that group's data,
giving each population its own optimized feature set and SHAP signature.

Ancestry groups and their data sources:
  African American — GENE_FORECAST (491 samples, whole blood RNA-seq)
  Chinese          — GSE236442     (30 samples,  blood RNA-seq)
  European         — GSE74144      (36 samples,  WBC Agilent microarray)
  Caucasian        — GSE75360      (10 samples,  PBMC Illumina microarray)

Output per ancestry:
  results/tables/{ancestry}_ml_metrics.csv
  results/tables/{ancestry}_top_biomarkers.csv   (top 25 by SHAP + variance)
  results/figures/{ancestry}_AUROC.png
  results/figures/{ancestry}_SHAP.png

Combined:
  results/tables/ancestry_stratified_summary.csv
  results/figures/ancestry_stratified_AUROC.png

Usage:
    python ancestry_stratified_models.py
"""

import os
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import xgboost as xgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")
RAW_DIR   = os.path.join(BASE, "data", "raw")

# Each entry: (processed_csv, metadata_csv, label_col, ancestry_label)
ANCESTRY_CONFIGS = {
    "African_American": (
        "GENE_FORECAST_processed.csv",
        "GENE_FORECAST_metadata.csv",
        "hypertension",
        "African American",
    ),
    "Chinese": (
        "GSE236442_processed.csv",
        "GSE236442_metadata.csv",
        "hypertension",
        "Chinese",
    ),
    "European": (
        "GSE74144_processed.csv",
        "GSE74144_metadata.csv",
        "hypertension_bin",
        "European",
    ),
    "Caucasian": (
        "GSE75360_processed.csv",
        "GSE75360_metadata.csv",
        "hypertension_status",
        "Caucasian",
    ),
}

# Condition string → binary mapping
CMAP = {
    "hypertensive": 1, "control": 0, "healthy": 0,
    "Hypertensive": 1, "Normotensive": 0,
    "HYPERTENSION": 1, "NO_HYPERTENSION": 0,
    "hypertensive patient": 1,
    "resistant hypertension": 1,
    0: 0, 1: 1, "0": 0, "1": 1,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def encode_label(series: pd.Series) -> np.ndarray:
    mapped = series.map(CMAP)
    if mapped.isna().any():
        mapped = mapped.fillna(
            series.astype(str).map(
                lambda v: 1 if "hypert" in v.lower()
                          else (0 if any(k in v.lower() for k in ["norm", "health", "control"]) else np.nan)
            )
        )
    return mapped.astype(float).values


def build_ensembl_map() -> dict:
    path = os.path.join(TABLE_DIR, "GSE164196_DEGs_AA_vs_CA_unfiltered.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)[["ensembl_gene_id", "external_gene_name"]].dropna()
    df = df[df["external_gene_name"].str.strip() != ""]
    mapping = {}
    for eid, sym in zip(df["ensembl_gene_id"], df["external_gene_name"]):
        mapping[str(eid)] = sym
        mapping[str(eid).split(".")[0]] = sym
    return mapping


def build_ilmn_map() -> dict:
    path = os.path.join(RAW_DIR, "GSE75360", "GPL10558_annotation.txt")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        lines = f.readlines()
    from io import StringIO
    start = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
    end   = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
    ann = pd.read_csv(StringIO("".join(lines[start:end])), sep="\t", low_memory=False)
    ann = ann[["ID", "Gene symbol"]].dropna()
    ann = ann[ann["Gene symbol"].str.strip() != ""]
    ann["Gene symbol"] = ann["Gene symbol"].str.split(";").str[0].str.strip()
    return dict(zip(ann["ID"].astype(str), ann["Gene symbol"]))


def resolve_gene_names(feature_names: list, ensembl_map: dict, ilmn_map: dict) -> list:
    resolved = []
    for f in feature_names:
        if f.startswith("ENSG"):
            resolved.append(ensembl_map.get(f, ensembl_map.get(f.split(".")[0], f)))
        elif f.startswith("ILMN_"):
            resolved.append(ilmn_map.get(f, f))
        else:
            resolved.append(f)
    return resolved


def get_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "SVM": Pipeline([
            ("sc", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
        ]),
        "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                      eval_metric="logloss", random_state=42, n_jobs=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    }


def load_ancestry_data(expr_file, meta_file, label_col, n_features=100):
    expr = pd.read_csv(os.path.join(PROC_DIR, expr_file), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR,  meta_file), index_col="sample_id")

    shared = expr.columns.intersection(meta.index)
    expr = expr[shared]
    meta = meta.loc[shared]

    y = encode_label(meta[label_col])
    valid = ~np.isnan(y)
    expr = expr.loc[:, valid]
    y    = y[valid].astype(int)
    meta = meta.loc[valid]

    # Top variance feature selection — deduplicate index first
    expr = expr[~expr.index.duplicated(keep="first")]
    var      = expr.var(axis=1)
    features = var.nlargest(n_features).index.tolist()
    X_df     = expr.loc[features]
    X_df     = X_df[~X_df.index.duplicated(keep="first")]
    features = X_df.index.tolist()
    X        = X_df.T.values

    return X, y, features, expr, meta


def compute_metrics(y_true, y_pred, y_prob):
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "auroc":    round(auroc, 3),
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "f1":       round(f1_score(y_true, y_pred, zero_division=0), 3),
        "n":        len(y_true),
        "n_htn":    int(y_true.sum()),
        "n_ctrl":   int((y_true == 0).sum()),
    }


def shap_top_features(model, X, feature_names, top_n=25):
    """Extract top SHAP features from RandomForest."""
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            # Binary RF: list of 2 arrays — take class 1 if available, else class 0
            sv = sv[1] if len(sv) > 1 else sv[0]
        if hasattr(sv, 'ndim') and sv.ndim == 3:
            sv = sv[:, :, 1]
        mean_abs = np.abs(sv).mean(axis=0)
        idx = np.argsort(mean_abs)[::-1][:top_n]
        return pd.DataFrame({
            "gene":       [feature_names[i] for i in idx],
            "shap_importance": mean_abs[idx],
        })
    except Exception as e:
        log.warning(f"SHAP failed: {e}")
        return pd.DataFrame({"gene": feature_names[:top_n],
                             "shap_importance": [float("nan")] * top_n})


def plot_shap(model, X, feature_names, title, out_path, top_n=20):
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        if hasattr(sv, 'ndim') and sv.ndim == 3:
            sv = sv[:, :, 1]
        plt.figure(figsize=(10, 6))
        shap.summary_plot(sv, X, feature_names=feature_names,
                          max_display=top_n, show=False, plot_type="dot")
        plt.title(title, fontsize=11)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"SHAP → {out_path}")
    except Exception as e:
        log.warning(f"SHAP plot failed: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    ensembl_map = build_ensembl_map()
    ilmn_map    = build_ilmn_map()
    log.info(f"Ensembl map: {len(ensembl_map)}  |  ILMN map: {len(ilmn_map)}")

    all_summary = []

    for ancestry_key, (expr_f, meta_f, label_col, ancestry_label) in ANCESTRY_CONFIGS.items():
        log.info(f"\n{'='*60}")
        log.info(f"  {ancestry_label}")
        log.info(f"{'='*60}")

        # ── Load ────────────────────────────────────────────────────────────
        try:
            X, y, features, expr_full, meta = load_ancestry_data(expr_f, meta_f, label_col)
        except Exception as e:
            log.error(f"Failed to load {ancestry_key}: {e}")
            continue

        log.info(f"Samples: {len(y)} | HTN=1: {y.sum()} | HTN=0: {(y==0).sum()} | Features: {len(features)}")

        # Adaptive CV folds based on smallest class
        min_class  = min(y.sum(), (y == 0).sum())
        n_splits   = max(2, min(5, int(min_class)))
        log.info(f"CV folds: {n_splits}")

        models   = get_models()
        cv       = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        metrics_rows = []

        for model_name, model in models.items():
            try:
                y_pred = cross_val_predict(model, X, y, cv=cv, method="predict")
                y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
                m = compute_metrics(y, y_pred, y_prob)
                m.update({"model": model_name, "ancestry": ancestry_label})
                metrics_rows.append(m)
                log.info(f"  {model_name:<14} AUROC={m['auroc']:.3f}  Acc={m['accuracy']:.3f}  F1={m['f1']:.3f}")
            except Exception as e:
                log.warning(f"  {model_name} failed: {e}")

        # ── Save per-ancestry metrics ────────────────────────────────────────
        df_m = pd.DataFrame(metrics_rows)
        df_m.to_csv(os.path.join(TABLE_DIR, f"{ancestry_key}_ml_metrics.csv"), index=False)
        all_summary.extend(metrics_rows)

        # ── SHAP + biomarker table (using RandomForest) ──────────────────────
        log.info(f"  Training RF for SHAP ...")
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        rf.fit(X, y)

        # Resolve feature names to gene symbols
        gene_names = resolve_gene_names(features, ensembl_map, ilmn_map)

        shap_df = shap_top_features(rf, X, gene_names, top_n=25)
        shap_df["ancestry"] = ancestry_label
        shap_path = os.path.join(TABLE_DIR, f"{ancestry_key}_top_biomarkers.csv")
        shap_df.to_csv(shap_path, index=False)
        log.info(f"  Top biomarkers → {shap_path}")
        log.info(f"  Top 5 genes: {shap_df['gene'].head(5).tolist()}")

        plot_shap(rf, X, gene_names,
                  f"SHAP — {ancestry_label} Hypertension Biomarkers",
                  os.path.join(FIG_DIR, f"{ancestry_key}_SHAP.png"))

        # ── Per-ancestry AUROC bar chart ─────────────────────────────────────
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = {"RandomForest": "#4e79a7", "SVM": "#f28e2b",
                  "XGBoost": "#e15759", "MLP": "#76b7b2"}
        for row in metrics_rows:
            ax.bar(row["model"], row["auroc"],
                   color=colors.get(row["model"], "#999"),
                   edgecolor="white", alpha=0.88)
            ax.text(row["model"], row["auroc"] + 0.01,
                    f"{row['auroc']:.3f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(0.5, color="gray", linestyle="--", lw=0.8, label="random")
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("AUROC")
        ax.set_title(f"{ancestry_label} — n={len(y)} (HTN={y.sum()}, Ctrl={(y==0).sum()})", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f"{ancestry_key}_AUROC.png"), dpi=150)
        plt.close()

    # ── Combined summary table ───────────────────────────────────────────────
    df_all = pd.DataFrame(all_summary)
    df_all.to_csv(os.path.join(TABLE_DIR, "ancestry_stratified_summary.csv"), index=False)
    log.info(f"\nSummary → {os.path.join(TABLE_DIR, 'ancestry_stratified_summary.csv')}")

    # ── Combined AUROC comparison figure ────────────────────────────────────
    order = ["African American", "Chinese", "European", "Caucasian"]
    order = [a for a in order if a in df_all["ancestry"].unique()]
    pivot = df_all.pivot_table(index="ancestry", columns="model", values="auroc")
    pivot = pivot.reindex([a for a in order if a in pivot.index])

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax, colormap="tab10", edgecolor="white", width=0.7)
    ax.axhline(0.5, color="gray", linestyle="--", lw=0.8, label="random")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("AUROC (5-fold CV)")
    ax.set_title("Ancestry-Stratified Hypertension ML Models — AUROC by Group", fontsize=11)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    # Annotate sample counts
    counts = df_all.groupby("ancestry")[["n", "n_htn", "n_ctrl"]].first()
    for i, anc in enumerate(pivot.index):
        n = counts.loc[anc, "n"] if anc in counts.index else "?"
        ax.text(i, -0.07, f"n={n}", ha="center", va="top",
                fontsize=8, transform=ax.get_xaxis_transform())

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "ancestry_stratified_AUROC.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Combined figure → {fig_path}")

    # ── Print final summary ──────────────────────────────────────────────────
    log.info("\n" + "="*60)
    log.info("ANCESTRY-STRATIFIED RESULTS SUMMARY")
    log.info("="*60)
    best = df_all.loc[df_all.groupby("ancestry")["auroc"].idxmax()]
    for _, row in best.iterrows():
        log.info(f"  {row['ancestry']:<20} Best: {row['model']:<14} "
                 f"AUROC={row['auroc']:.3f}  n={row['n']}")
    log.info("\nDone.")


if __name__ == "__main__":
    main()
