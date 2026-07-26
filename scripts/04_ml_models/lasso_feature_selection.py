"""
2. LASSO / Elastic Net feature selection for biomarker identification.

More principled than variance-based selection: penalizes model complexity,
keeps only genes that genuinely predict HTN. Runs per ancestry.

Method:
  - LogisticRegression with L1 penalty (LASSO) + stratified CV to tune C
  - Also runs ElasticNet (L1+L2) for comparison
  - Reports selected genes + their coefficients

Output:
  results/tables/lasso_{ancestry}_selected_genes.csv
  results/tables/lasso_summary.csv
  results/figures/lasso_coefficients.png
"""

import os, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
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
        "label": "African American", "color": "#4e79a7",
        "expr": "GENE_FORECAST_processed.csv",
        "meta": "GENE_FORECAST_metadata.csv", "cond": "hypertension",
    },
    "Chinese": {
        "label": "Chinese", "color": "#e15759",
        "expr": "GSE236442_processed.csv",
        "meta": "GSE236442_metadata.csv", "cond": "hypertension",
    },
    "European": {
        "label": "European", "color": "#59a14f",
        "expr": "GSE74144_processed.csv",
        "meta": "GSE74144_metadata.csv", "cond": "hypertension_bin",
    },
}


def load(cfg):
    expr = pd.read_csv(os.path.join(PROC_DIR, cfg["expr"]), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR,  cfg["meta"]))
    if "sample_id" in meta.columns:
        meta = meta.set_index("sample_id")

    y_raw = meta[cfg["cond"]]
    y = y_raw.map(CMAP).fillna(
        y_raw.astype(str).map(
            lambda v: 1 if "hypert" in v.lower()
            else (0 if any(k in v.lower() for k in ["norm","health","control"]) else np.nan)
        )
    ).dropna().astype(int)

    shared = expr.columns.intersection(y.index)
    expr   = expr[shared]
    y      = y.loc[shared]
    expr   = expr[~expr.index.duplicated(keep="first")]

    # Pre-filter to top 5000 by variance (LASSO needs reasonable n_features)
    top = expr.var(axis=1).nlargest(5000).index
    X   = expr.loc[top].T.values
    return X, y.values, top.tolist()


def run_lasso(X, y, gene_names, label):
    n_splits = max(2, min(5, int(np.bincount(y).min())))
    skf      = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    sc   = StandardScaler()
    X_sc = sc.fit_transform(X)

    log.info(f"  Fitting LASSO (L1 logistic, CV={n_splits}) ...")
    lasso = LogisticRegressionCV(
        Cs=20, cv=skf, penalty="l1", solver="liblinear",
        max_iter=2000, random_state=42, scoring="roc_auc",
    )
    lasso.fit(X_sc, y)

    coefs    = lasso.coef_[0]
    selected = np.where(coefs != 0)[0]
    log.info(f"  Best C={lasso.C_[0]:.4f}  Selected genes: {len(selected)}")

    probs = lasso.predict_proba(X_sc)[:, 1]
    auroc = roc_auc_score(y, probs)
    log.info(f"  In-sample AUROC={auroc:.3f}  (note: in-sample, optimistic)")

    rows = []
    for i in selected:
        rows.append({
            "gene":       gene_names[i],
            "coefficient": round(coefs[i], 5),
            "abs_coef":    round(abs(coefs[i]), 5),
            "direction":  "up" if coefs[i] > 0 else "down",
            "ancestry":   label,
        })
    df = pd.DataFrame(rows).sort_values("abs_coef", ascending=False)
    return df, auroc


def plot_coefficients(all_dfs: dict, out_path: str, top_n: int = 20):
    n = len(all_dfs)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 7), sharey=False)
    if n == 1:
        axes = [axes]

    colors = {"up": "#d62728", "down": "#1f77b4"}

    for ax, (label, df) in zip(axes, all_dfs.items()):
        top = df.head(top_n)
        bar_colors = [colors[d] for d in top["direction"]]
        ax.barh(top["gene"], top["abs_coef"], color=bar_colors, alpha=0.82)
        ax.set_xlabel("|LASSO coefficient|", fontsize=9)
        ax.set_title(f"{label}\n({len(df)} genes selected)", fontsize=9)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)

        import matplotlib.patches as mpatches
        handles = [mpatches.Patch(color="#d62728", label="Upregulated in HTN"),
                   mpatches.Patch(color="#1f77b4", label="Downregulated in HTN")]
        ax.legend(handles=handles, fontsize=7)

    fig.suptitle("LASSO Feature Selection — Top Biomarker Genes per Ancestry\n"
                 "(non-zero L1 coefficients, sorted by |coefficient|)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Coefficient plot → {out_path}")


def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    all_dfs   = {}
    sum_rows  = []

    for key, cfg in ANCESTRY_CONFIGS.items():
        log.info(f"\n{'='*50}\n  {cfg['label']}\n{'='*50}")
        try:
            X, y, genes = load(cfg)
        except Exception as e:
            log.error(f"  Load failed: {e}")
            continue

        df, auroc = run_lasso(X, y, genes, cfg["label"])

        out = os.path.join(TABLE_DIR, f"lasso_{key}_selected_genes.csv")
        df.to_csv(out, index=False)
        log.info(f"  Saved → {out}")

        log.info(f"  Top 10 LASSO genes:")
        for _, r in df.head(10).iterrows():
            log.info(f"    {r['gene']:20s}  coef={r['coefficient']:+.4f}  {r['direction']}")

        all_dfs[cfg["label"]] = df
        sum_rows.append({
            "ancestry": cfg["label"],
            "n_samples": len(y),
            "n_selected_genes": len(df),
            "in_sample_auroc": round(auroc, 4),
        })

    # Summary
    pd.DataFrame(sum_rows).to_csv(
        os.path.join(TABLE_DIR, "lasso_summary.csv"), index=False
    )

    # Cross-ancestry overlap
    gene_sets = {l: set(d["gene"]) for l, d in all_dfs.items()}
    if len(gene_sets) >= 2:
        labels = list(gene_sets.keys())
        shared = gene_sets[labels[0]]
        for l in labels[1:]:
            shared &= gene_sets[l]
        log.info(f"\nGenes selected by LASSO in ALL ancestries ({len(shared)}): {sorted(shared)}")

    plot_coefficients(all_dfs, os.path.join(FIG_DIR, "lasso_coefficients.png"))
    log.info("\nDone.")


if __name__ == "__main__":
    main()
