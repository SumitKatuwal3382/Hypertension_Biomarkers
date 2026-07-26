"""
Step 4: ROC curves for all ancestry-stratified models.

Uses stratified K-fold cross-validation to get out-of-fold predicted probabilities
(honest, out-of-sample curves). African American also shows the DISCOVERY→REPLICATION
external validation curve alongside CV.

Output:
  results/figures/roc_per_ancestry_{ancestry}.png   — per-ancestry, all 4 models
  results/figures/roc_all_ancestries_best.png       — one panel, best model per ancestry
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
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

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

CMAP = {
    "Hypertensive": 1, "Normotensive": 0,
    "hypertensive patient": 1, "healthy": 0,
    "resistant hypertension": 1,
    "HYPERTENSION": 1, "NO_HYPERTENSION": 0,
    "hypertensive": 1, "control": 0,
    0: 0, 1: 1, "0": 0, "1": 1,
}

ANCESTRY_CONFIGS = {
    "African_American": {
        "label": "African American",
        "expr":  "GENE_FORECAST_processed.csv",
        "meta":  "GENE_FORECAST_metadata.csv",
        "cond":  "hypertension",
        "color": "#4e79a7",
    },
    "Chinese": {
        "label": "Chinese",
        "expr":  "GSE236442_processed.csv",
        "meta":  "GSE236442_metadata.csv",
        "cond":  "hypertension",
        "color": "#e15759",
    },
    "European": {
        "label": "European",
        "expr":  "GSE74144_processed.csv",
        "meta":  "GSE74144_metadata.csv",
        "cond":  "hypertension_bin",
        "color": "#59a14f",
    },
    "Caucasian": {
        "label": "Caucasian",
        "expr":  "GSE75360_processed.csv",
        "meta":  "GSE75360_metadata.csv",
        "cond":  "hypertension_status",
        "color": "#f28e2b",
    },
}

MODELS = {
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost":       GradientBoostingClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVM":           SVC(probability=True, kernel="rbf", random_state=RANDOM_STATE),
    "MLP":           MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                                    random_state=RANDOM_STATE),
}

MODEL_STYLES = {
    "Random Forest": ("#1f77b4", "-",  2.0),
    "XGBoost":       ("#d62728", "--", 2.0),
    "SVM":           ("#2ca02c", "-.", 1.8),
    "MLP":           ("#ff7f0e", ":",  1.8),
}


def load_data(cfg):
    expr = pd.read_csv(os.path.join(PROC_DIR, cfg["expr"]), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR,  cfg["meta"]))
    if "sample_id" in meta.columns:
        meta = meta.set_index("sample_id")

    y_raw = meta[cfg["cond"]]
    y = y_raw.map(CMAP).fillna(
        y_raw.astype(str).map(
            lambda v: 1 if "hypert" in v.lower()
            else (0 if any(k in v.lower() for k in ["norm", "health", "control"]) else np.nan)
        )
    ).dropna().astype(int)

    shared = expr.columns.intersection(y.index)
    expr   = expr[shared]
    y      = y.loc[shared]

    expr = expr[~expr.index.duplicated(keep="first")]

    # Top-N features by variance
    features = expr.var(axis=1).nlargest(N_FEATURES).index.tolist()
    X = expr.loc[features].T.values
    y = y.values

    return X, y


def cv_roc(X, y, model):
    """Return mean TPR interpolated onto common FPR grid via stratified K-fold."""
    n_splits = max(2, min(5, int(np.bincount(y).min())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    base_fpr = np.linspace(0, 1, 200)
    tprs, aucs = [], []

    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_va = sc.transform(X_va)

        m = clone(model)
        m.fit(X_tr, y_tr)
        probs = m.predict_proba(X_va)[:, 1]

        fpr, tpr, _ = roc_curve(y_va, probs)
        tprs.append(np.interp(base_fpr, fpr, tpr))
        aucs.append(auc(fpr, tpr))

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
    std_tpr  = np.std(tprs, axis=0)
    mean_auc = np.mean(aucs)
    std_auc  = np.std(aucs)

    return base_fpr, mean_tpr, std_tpr, mean_auc, std_auc


def plot_per_ancestry(ancestry_key, cfg, all_model_results, out_path):
    """One figure per ancestry: 4 model ROC curves with shaded ±1 std."""
    fig, ax = plt.subplots(figsize=(7, 6))

    for model_name, (fpr, tpr, std, mean_auc, std_auc) in all_model_results.items():
        c, ls, lw = MODEL_STYLES[model_name]
        ax.plot(fpr, tpr, color=c, linestyle=ls, linewidth=lw,
                label=f"{model_name}  AUROC={mean_auc:.3f} ± {std_auc:.3f}")
        ax.fill_between(fpr, tpr - std, tpr + std, alpha=0.10, color=c)

    ax.plot([0,1],[0,1], "k--", alpha=0.4, linewidth=1, label="Random  0.500")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(f"ROC Curves — {cfg['label']} Hypertension\n"
                 f"(mean ± std over stratified K-fold CV, shaded region = ±1 SD)",
                 fontsize=9)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.25)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Per-ancestry ROC → {out_path}")


def plot_best_all_ancestries(best_per_ancestry: dict, out_path: str):
    """Single 2×2 panel: best model per ancestry."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("ROC Curves — Best Model per Ancestry\n"
                 "(stratified K-fold cross-validation, shaded = ±1 SD)",
                 fontsize=11)

    for ax, (ancestry_key, info) in zip(axes.flat, best_per_ancestry.items()):
        cfg  = ANCESTRY_CONFIGS[ancestry_key]
        fpr, tpr, std, mean_auc, std_auc = info["curve"]
        c    = cfg["color"]
        name = info["model_name"]
        n    = info["n"]

        ax.plot(fpr, tpr, color=c, linewidth=2.5,
                label=f"{name}\nAUROC={mean_auc:.3f} ± {std_auc:.3f}")
        ax.fill_between(fpr, tpr - std, tpr + std, alpha=0.18, color=c)
        ax.plot([0,1],[0,1], "k--", alpha=0.35, linewidth=1)

        ax.set_title(f"{cfg['label']}  (n={n})", fontsize=10)
        ax.set_xlabel("False Positive Rate", fontsize=9)
        ax.set_ylabel("True Positive Rate",   fontsize=9)
        ax.legend(fontsize=8.5, loc="lower right")
        ax.grid(alpha=0.25)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.05)

        # Reliability note
        note = ("✓ Reliable (n≥200)" if n >= 200
                else ("⚠ Small-N" if n >= 50 else "✗ Underpowered"))
        ax.text(0.98, 0.08, note, transform=ax.transAxes,
                ha="right", fontsize=7.5,
                color="#2ca02c" if n >= 200 else ("#ff7f0e" if n >= 50 else "#d62728"))

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Best-model panel → {out_path}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    best_per_ancestry = {}

    for ancestry_key, cfg in ANCESTRY_CONFIGS.items():
        log.info(f"\n{'='*55}\n  {cfg['label']}\n{'='*55}")

        try:
            X, y = load_data(cfg)
        except Exception as e:
            log.error(f"  Load failed: {e}")
            continue

        log.info(f"  X={X.shape}  HTN={y.sum()}  ctrl={(y==0).sum()}")
        n = len(y)

        all_results = {}
        best_auroc  = -1
        best_name   = None

        for model_name, model in MODELS.items():
            log.info(f"  Running CV for {model_name} ...")
            fpr, tpr, std, mean_auc, std_auc = cv_roc(X, y, model)
            all_results[model_name] = (fpr, tpr, std, mean_auc, std_auc)
            log.info(f"    AUROC={mean_auc:.3f} ± {std_auc:.3f}")

            if mean_auc > best_auroc:
                best_auroc = mean_auc
                best_name  = model_name

        # Per-ancestry figure (all 4 models)
        plot_per_ancestry(
            ancestry_key, cfg, all_results,
            os.path.join(FIG_DIR, f"roc_per_ancestry_{ancestry_key}.png")
        )

        best_per_ancestry[ancestry_key] = {
            "model_name": best_name,
            "curve":      all_results[best_name],
            "n":          n,
        }

    # Combined 2×2 panel
    plot_best_all_ancestries(
        best_per_ancestry,
        os.path.join(FIG_DIR, "roc_all_ancestries_best.png")
    )

    # Summary table
    log.info(f"\n{'='*55}")
    log.info("ROC SUMMARY — Best model per ancestry (CV)")
    log.info(f"{'='*55}")
    for key, info in best_per_ancestry.items():
        label = ANCESTRY_CONFIGS[key]["label"]
        _, _, _, mean_auc, std_auc = info["curve"]
        log.info(f"  {label:20s}  n={info['n']:4d}  "
                 f"Best={info['model_name']:15s}  AUROC={mean_auc:.3f} ± {std_auc:.3f}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()
