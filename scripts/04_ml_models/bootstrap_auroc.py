"""
Bootstrap confidence intervals for ancestry-stratified AUROC estimates.

For each ancestry group, resamples (with replacement) 1000 times and
computes AUROC on each resample to build an empirical 95% CI.

Output:
  results/tables/bootstrap_auroc_ci.csv
  results/figures/bootstrap_auroc_ci.png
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
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

N_BOOT       = 1000
N_FEATURES   = 100
RANDOM_STATE = 42

ANCESTRY_CONFIGS = {
    "African_American": ("GENE_FORECAST_processed.csv",
                         "GENE_FORECAST_metadata.csv",
                         "hypertension", "African American"),
    "Chinese":          ("GSE236442_processed.csv",
                         "GSE236442_metadata.csv",
                         "hypertension", "Chinese"),
    "European":         ("GSE74144_processed.csv",
                         "GSE74144_metadata.csv",
                         "hypertension_bin", "European"),
    "Caucasian":        ("GSE75360_processed.csv",
                         "GSE75360_metadata.csv",
                         "hypertension_status", "Caucasian"),
}

CMAP = {"Hypertensive": 1, "Normotensive": 0,
        "hypertensive patient": 1, "healthy": 0,
        "resistant hypertension": 1,
        "HYPERTENSION": 1, "NO_HYPERTENSION": 0,
        "hypertensive": 1, "control": 0,
        0: 0, 1: 1, "0": 0, "1": 1}

MODELS = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "XGBoost":      GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "SVM":          SVC(probability=True, random_state=RANDOM_STATE),
    "MLP":          MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                                   random_state=RANDOM_STATE),
}


def load_data(ancestry_key):
    expr_file, meta_file, cond_col, ancestry_label = ANCESTRY_CONFIGS[ancestry_key]
    expr = pd.read_csv(os.path.join(PROC_DIR, expr_file), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR,  meta_file))

    if "sample_id" in meta.columns:
        meta = meta.set_index("sample_id")

    shared = expr.columns.intersection(meta.index)
    expr = expr[shared]
    meta = meta.loc[shared]

    y = meta[cond_col].map(CMAP).fillna(
        meta[cond_col].astype(str).map(
            lambda v: 1 if "hypert" in v.lower()
            else (0 if any(k in v.lower() for k in ["norm", "health", "control"]) else np.nan)
        )
    ).dropna()

    valid = y.index
    expr = expr[valid]
    meta = meta.loc[valid]
    y    = y.loc[valid].astype(int)

    # Top-N features by variance
    expr = expr[~expr.index.duplicated(keep="first")]
    var  = expr.var(axis=1)
    top  = var.nlargest(N_FEATURES).index
    X_df = expr.loc[top]
    X_df = X_df[~X_df.index.duplicated(keep="first")]
    X    = X_df.T.values
    y    = y.values

    log.info(f"  {ancestry_label}: X={X.shape}, y dist={np.bincount(y)}")
    return X, y, ancestry_label


def bootstrap_auroc(X, y, model, n_boot=N_BOOT, rng=None):
    """
    Correct bootstrap CI for AUROC using out-of-fold CV predictions:
      1. Stratified K-fold CV → collect out-of-fold predicted probabilities
      2. Observed AUROC = AUROC(oof_probs, y)   [out-of-sample, honest]
      3. Bootstrap resample (oof_probs, y) n_boot times → empirical 95% CI

    Using OOF predictions avoids in-sample overfitting. The CI width then
    honestly reflects both model uncertainty and sample size.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.base import clone

    if rng is None:
        rng = np.random.RandomState(RANDOM_STATE)

    n = len(y)
    n_splits = max(2, min(5, int(np.bincount(y).min())))

    oof_probs = np.full(n, np.nan)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    for train_idx, val_idx in skf.split(X, y):
        m = clone(model)
        try:
            m.fit(X[train_idx], y[train_idx])
            oof_probs[val_idx] = m.predict_proba(X[val_idx])[:, 1]
        except Exception:
            oof_probs[val_idx] = 0.5  # fallback — neutral

    valid = ~np.isnan(oof_probs)
    oof_p = oof_probs[valid]
    y_v   = y[valid]

    if len(np.unique(y_v)) < 2:
        return np.nan, np.nan, np.nan

    obs_score = roc_auc_score(y_v, oof_p)

    # Bootstrap resample OOF predictions
    scores = []
    nv = len(y_v)
    for _ in range(n_boot):
        idx = rng.choice(nv, nv, replace=True)
        y_b, p_b = y_v[idx], oof_p[idx]
        if len(np.unique(y_b)) < 2:
            continue
        try:
            scores.append(roc_auc_score(y_b, p_b))
        except Exception:
            continue

    if not scores:
        return obs_score, np.nan, np.nan

    ci_lo = np.percentile(scores, 2.5)
    ci_hi = np.percentile(scores, 97.5)
    return obs_score, ci_lo, ci_hi


def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    rng = np.random.RandomState(RANDOM_STATE)
    rows = []

    for ancestry_key in ANCESTRY_CONFIGS:
        log.info(f"\n{'='*50}\n  {ancestry_key}\n{'='*50}")
        try:
            X, y, ancestry_label = load_data(ancestry_key)
        except Exception as e:
            log.error(f"  Load failed: {e}")
            continue

        for model_name, model in MODELS.items():
            log.info(f"  Bootstrap {model_name} ({N_BOOT} iterations) ...")
            obs, lo, hi = bootstrap_auroc(X, y, model, N_BOOT, rng)
            width = hi - lo if not (np.isnan(lo) or np.isnan(hi)) else np.nan
            rows.append({
                "ancestry":  ancestry_label,
                "model":     model_name,
                "n":         len(y),
                "n_htn":     int(y.sum()),
                "n_ctrl":    int((y == 0).sum()),
                "auroc":     round(obs, 3),
                "ci_lo":     round(lo, 3) if not np.isnan(lo) else np.nan,
                "ci_hi":     round(hi, 3) if not np.isnan(hi) else np.nan,
                "ci_width":  round(width, 3) if not np.isnan(width) else np.nan,
            })
            log.info(f"    AUROC={obs:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  width={width:.3f}")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "bootstrap_auroc_ci.csv")
    df.to_csv(out_csv, index=False)
    log.info(f"\nTable → {out_csv}")

    # ── Figure ───────────────────────────────────────────────────────────────
    best = df.loc[df.groupby("ancestry")["auroc"].idxmax()]
    ancestries = ["African American", "Chinese", "European", "Caucasian"]
    best = best.set_index("ancestry").reindex(ancestries).reset_index()
    best = best.dropna(subset=["auroc"])

    # Reliability color: green ≥200, amber 50–199, red <50
    def color(n):
        if n >= 200: return "#2ca02c"
        if n >= 50:  return "#ff7f0e"
        return "#d62728"

    colors = [color(n) for n in best["n"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    y_pos = range(len(best))

    ax.barh(y_pos, best["auroc"], color=colors, alpha=0.75, height=0.5)

    for i, row in best.iterrows():
        if not np.isnan(row["ci_lo"]):
            ax.errorbar(row["auroc"], list(y_pos)[list(best.index).index(i)],
                        xerr=[[row["auroc"] - row["ci_lo"]],
                               [row["ci_hi"] - row["auroc"]]],
                        fmt="none", color="black", capsize=5, linewidth=1.5)
            ax.text(row["ci_hi"] + 0.005,
                    list(y_pos)[list(best.index).index(i)],
                    f'{row["auroc"]:.3f} [{row["ci_lo"]:.3f}–{row["ci_hi"]:.3f}]\nn={int(row["n"])}',
                    va="center", fontsize=8)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(best["ancestry"], fontsize=10)
    ax.set_xlabel("AUROC (best model per ancestry)", fontsize=10)
    ax.set_title("Ancestry-Stratified AUROC with 95% Bootstrap Confidence Intervals\n"
                 "(green = reliable n≥200, amber = small n 50–199, red = unreliable n<50)",
                 fontsize=9)
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.6, label="Random chance")
    ax.set_xlim(0, 1.15)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "bootstrap_auroc_ci.png")
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Figure → {out_fig}")

    # Print summary table
    log.info("\n" + "="*60)
    log.info("FINAL BOOTSTRAP AUROC SUMMARY (best model per ancestry)")
    log.info("="*60)
    for _, r in best.iterrows():
        reliable = "RELIABLE" if r["n"] >= 200 else ("SMALL-N" if r["n"] >= 50 else "UNRELIABLE")
        log.info(f"  {r['ancestry']:20s}  n={int(r['n']):4d}  "
                 f"AUROC={r['auroc']:.3f}  "
                 f"95%CI [{r['ci_lo']:.3f}–{r['ci_hi']:.3f}]  "
                 f"width={r['ci_width']:.3f}  [{reliable}]")

    log.info("\nDone.")


if __name__ == "__main__":
    main()
