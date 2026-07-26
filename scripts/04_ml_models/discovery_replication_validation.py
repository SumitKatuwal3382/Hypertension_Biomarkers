"""
Step 3: Cross-dataset validation using GENE-FORECAST DISCOVERY/REPLICATION split.

Train on DISCOVERY cohort (n=245), evaluate on held-out REPLICATION cohort (n=246).
Feature selection is done on DISCOVERY only — no data leakage.

Also compares:
  - Full feature model (top-100 by variance)
  - Biomarker panel model (9 SHAP∩DEG genes)

Output:
  results/tables/discovery_replication_results.csv
  results/figures/discovery_replication_ROC.png
  results/figures/discovery_replication_comparison.png
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, roc_curve)
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

N_FEATURES   = 100
RANDOM_STATE = 42

# Final biomarker panel for African American (from biomarker_panel.py)
AA_PANEL_GENES = [
    "ARHGDIA", "DEFA1", "HBG2", "HBM", "IFI27",
    "LINGO3", "MIDN", "PPDPF", "RAB11B",
]

MODELS = {
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost":      GradientBoostingClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVM":          SVC(probability=True, kernel="rbf", random_state=RANDOM_STATE),
    "MLP":          MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                                   random_state=RANDOM_STATE),
}

MODEL_STYLES = {
    "RandomForest": ("#4e79a7", "-"),
    "XGBoost":      ("#e15759", "--"),
    "SVM":          ("#59a14f", "-."),
    "MLP":          ("#f28e2b", ":"),
}


def load_split():
    expr = pd.read_csv(os.path.join(PROC_DIR, "GENE_FORECAST_processed.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR, "GENE_FORECAST_metadata.csv"),
                       index_col="sample_id")
    expr = expr[~expr.index.duplicated(keep="first")]

    shared     = expr.columns.intersection(meta.index)
    expr, meta = expr[shared], meta.loc[shared]

    disc_idx = meta[meta["group"] == "DISCOVERY"].index
    repl_idx = meta[meta["group"] == "REPLICATION"].index

    log.info(f"DISCOVERY   n={len(disc_idx)}  "
             f"HTN={meta.loc[disc_idx,'hypertension'].sum()}  "
             f"ctrl={(meta.loc[disc_idx,'hypertension']==0).sum()}")
    log.info(f"REPLICATION n={len(repl_idx)}  "
             f"HTN={meta.loc[repl_idx,'hypertension'].sum()}  "
             f"ctrl={(meta.loc[repl_idx,'hypertension']==0).sum()}")
    return expr, meta, disc_idx, repl_idx


def get_xy(expr, meta, idx, features):
    X = expr.loc[features, idx].T.values
    y = meta.loc[idx, "hypertension"].astype(int).values
    return X, y


def fit_eval(X_train, y_train, X_test, y_test):
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_train)
    X_te = sc.transform(X_test)

    out = {}
    for name, model in MODELS.items():
        model.fit(X_tr, y_train)
        probs = model.predict_proba(X_te)[:, 1]
        preds = (probs >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_test, probs)

        out[name] = {
            "auroc":    roc_auc_score(y_test, probs),
            "accuracy": accuracy_score(y_test, preds),
            "f1":       f1_score(y_test, preds, zero_division=0),
            "fpr": fpr, "tpr": tpr,
        }
        log.info(f"  {name:15s}  AUROC={out[name]['auroc']:.3f}  "
                 f"acc={out[name]['accuracy']:.3f}  F1={out[name]['f1']:.3f}")
    return out


def plot_roc(res_full, res_panel, panel_n, out_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (res, title) in zip([ax1, ax2], [
        (res_full,  f"Full feature model  (top-{N_FEATURES} variable genes)"),
        (res_panel, f"Biomarker panel model  ({panel_n} SHAP∩DEG genes)"),
    ]):
        for name, r in res.items():
            c, ls = MODEL_STYLES[name]
            ax.plot(r["fpr"], r["tpr"], color=c, linestyle=ls, linewidth=2,
                    label=f"{name}  AUROC={r['auroc']:.3f}")
        ax.plot([0,1],[0,1], "k--", alpha=0.4, linewidth=1, label="Random  0.500")
        ax.fill_between([0,1],[0,1], alpha=0.04, color="gray")
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_ylabel("True Positive Rate", fontsize=10)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.25)

    fig.suptitle("African American Hypertension — Cross-Dataset Validation\n"
                 "Train: GENE-FORECAST DISCOVERY (n=245)  →  Test: REPLICATION (n=246)",
                 fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"ROC plot → {out_path}")


def plot_comparison(res_full, res_panel, panel_n, out_path):
    models  = list(res_full.keys())
    au_full = [res_full[m]["auroc"]  for m in models]
    au_pan  = [res_panel[m]["auroc"] for m in models]
    ac_full = [res_full[m]["accuracy"]  for m in models]
    ac_pan  = [res_panel[m]["accuracy"] for m in models]

    x = np.arange(len(models))
    w = 0.32

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (metric, yfull, ypan, ylabel) in zip(axes, [
        ("AUROC",    au_full, au_pan, "AUROC"),
        ("Accuracy", ac_full, ac_pan, "Accuracy"),
    ]):
        b1 = ax.bar(x - w/2, yfull, w, label=f"Full features (n={N_FEATURES})",
                    color="#4e79a7", alpha=0.85)
        b2 = ax.bar(x + w/2, ypan,  w, label=f"Panel genes (n={panel_n})",
                    color="#e15759", alpha=0.85)
        ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
        ax.set_xticks(x); ax.set_xticklabels(models, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.set_title(f"{metric} — Full vs Panel Model\n(REPLICATION holdout)", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for bar in list(b1) + list(b2):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Full Feature Model vs Biomarker Panel — Validation on REPLICATION Cohort",
                 fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Comparison bar → {out_path}")


def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    log.info("Loading GENE-FORECAST ...")
    expr, meta, disc_idx, repl_idx = load_split()

    # ── Full-feature model ────────────────────────────────────────────────────
    log.info(f"\n{'='*55}\nFull-feature model  (top-{N_FEATURES} by variance on DISCOVERY)\n{'='*55}")
    features_full = expr[disc_idx].var(axis=1).nlargest(N_FEATURES).index.tolist()
    X_tr_f, y_tr = get_xy(expr, meta, disc_idx, features_full)
    X_te_f, y_te = get_xy(expr, meta, repl_idx, features_full)
    res_full = fit_eval(X_tr_f, y_tr, X_te_f, y_te)

    # ── Panel-gene model ──────────────────────────────────────────────────────
    panel_genes = [g for g in AA_PANEL_GENES if g in expr.index]
    log.info(f"\n{'='*55}\nPanel-gene model  ({len(panel_genes)} genes)\n{'='*55}")
    log.info(f"  Genes: {panel_genes}")
    X_tr_p, _  = get_xy(expr, meta, disc_idx, panel_genes)
    X_te_p, _  = get_xy(expr, meta, repl_idx, panel_genes)
    res_panel = fit_eval(X_tr_p, y_tr, X_te_p, y_te)

    # ── Save table ────────────────────────────────────────────────────────────
    rows = []
    for name in MODELS:
        for fset, res, n_feat in [("full_100",    res_full,  N_FEATURES),
                                   ("panel_genes", res_panel, len(panel_genes))]:
            rows.append({
                "model": name, "feature_set": fset,
                "n_features": n_feat,
                "auroc":    round(res[name]["auroc"],    4),
                "accuracy": round(res[name]["accuracy"], 4),
                "f1":       round(res[name]["f1"],       4),
                "train": "DISCOVERY (n=245)", "test": "REPLICATION (n=246)",
            })
    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "discovery_replication_results.csv")
    df_out.to_csv(out_csv, index=False)
    log.info(f"\nResults → {out_csv}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_roc(res_full, res_panel, len(panel_genes),
             os.path.join(FIG_DIR, "discovery_replication_ROC.png"))
    plot_comparison(res_full, res_panel, len(panel_genes),
                    os.path.join(FIG_DIR, "discovery_replication_comparison.png"))

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info(f"\n{'='*60}")
    log.info("VALIDATION SUMMARY  (DISCOVERY → REPLICATION)")
    log.info(f"{'='*60}")
    log.info(f"{'Model':15s}  {'Full AUROC':>12s}  {'Panel AUROC':>12s}  {'Drop':>6s}")
    for name in MODELS:
        f = res_full[name]["auroc"]
        p = res_panel[name]["auroc"]
        log.info(f"{name:15s}  {f:>12.3f}  {p:>12.3f}  {f-p:>+6.3f}")
    log.info(f"\nBest full-feature: {max(r['auroc'] for r in res_full.values()):.3f}")
    log.info(f"Best panel:        {max(r['auroc'] for r in res_panel.values()):.3f}")
    log.info("\nDone.")


if __name__ == "__main__":
    main()
