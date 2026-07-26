"""
1. Dimensionality reduction visualization (t-SNE / PCA).

Shows sample structure colored by:
  - Ancestry
  - HTN status (case/control)

Uses merged ComBat-corrected expression matrix so all datasets are comparable.

Output:
  results/figures/tsne_by_ancestry.png
  results/figures/tsne_by_condition.png
  results/figures/pca_by_ancestry.png
  results/figures/pca_by_condition.png
"""

import os, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
FIG_DIR   = os.path.join(BASE, "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

ANCESTRY_COLORS = {
    "African American": "#4e79a7",
    "Chinese":          "#e15759",
    "European":         "#59a14f",
    "Caucasian":        "#f28e2b",
}
HTN_COLORS = {1: "#d62728", 0: "#1f77b4"}
HTN_LABELS = {1: "Hypertensive", 0: "Normotensive"}


def load_merged():
    expr = pd.read_csv(os.path.join(PROC_DIR, "merged_v3_blood_HTN_expression.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR,  "merged_v3_blood_HTN_metadata.csv"))

    # Standardise column names
    if "sample_id" in meta.columns:
        meta = meta.set_index("sample_id")
    elif meta.index.name != "sample_id":
        meta.index.name = "sample_id"

    shared = expr.columns.intersection(meta.index)
    expr   = expr[shared]
    meta   = meta.loc[shared]
    return expr, meta


def reduce(X_scaled: np.ndarray, method: str = "tsne"):
    if method == "pca":
        coords = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    else:
        # PCA first to 50 dims, then t-SNE (standard practice)
        n_comp = min(50, X_scaled.shape[1], X_scaled.shape[0] - 1)
        pca_coords = PCA(n_components=n_comp, random_state=42).fit_transform(X_scaled)
        perplexity  = min(30, len(X_scaled) // 4)
        coords = TSNE(n_components=2, perplexity=perplexity,
                      random_state=42, max_iter=1000).fit_transform(pca_coords)
    return coords


def scatter(coords, labels, palette, title, xlabel, ylabel, out_path, marker_map=None):
    fig, ax = plt.subplots(figsize=(9, 7))
    unique = sorted(set(labels), key=str)

    for val in unique:
        mask = [l == val for l in labels]
        c    = palette.get(val, "#aaaaaa")
        m    = marker_map.get(val, "o") if marker_map else "o"
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=c, marker=m, s=30, alpha=0.75,
                   edgecolors="white", linewidths=0.3,
                   label=str(val))

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, markerscale=1.4,
              bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved → {out_path}")


def main():
    log.info("Loading merged expression ...")
    expr, meta = load_merged()
    log.info(f"Matrix: {expr.shape}  samples: {len(meta)}")

    # Top 2000 variable genes for speed
    top_genes = expr.var(axis=1).nlargest(2000).index
    X = expr.loc[top_genes].T.values
    sc = StandardScaler()
    X_sc = sc.fit_transform(X)

    ancestry = meta["ancestry"].fillna("Unknown").tolist()
    htn_raw  = meta["hypertension_bin"].fillna(-1)
    htn      = htn_raw.astype(int).tolist()
    htn_label = [HTN_LABELS.get(h, "Unknown") for h in htn]

    # ── PCA ──────────────────────────────────────────────────────────────────
    log.info("Running PCA ...")
    pca_coords = reduce(X_sc, "pca")
    pca_var    = PCA(n_components=2, random_state=42).fit(X_sc).explained_variance_ratio_ * 100

    scatter(pca_coords, ancestry, ANCESTRY_COLORS,
            "PCA — Blood HTN Samples by Ancestry\n(ComBat batch-corrected)",
            f"PC1 ({pca_var[0]:.1f}%)", f"PC2 ({pca_var[1]:.1f}%)",
            os.path.join(FIG_DIR, "pca_by_ancestry.png"))

    htn_palette = {HTN_LABELS[k]: v for k, v in HTN_COLORS.items()}
    scatter(pca_coords, htn_label, htn_palette,
            "PCA — Blood HTN Samples by Condition\n(ComBat batch-corrected)",
            f"PC1 ({pca_var[0]:.1f}%)", f"PC2 ({pca_var[1]:.1f}%)",
            os.path.join(FIG_DIR, "pca_by_condition.png"))

    # ── t-SNE ────────────────────────────────────────────────────────────────
    log.info("Running t-SNE (PCA→50→t-SNE) ...")
    tsne_coords = reduce(X_sc, "tsne")

    scatter(tsne_coords, ancestry, ANCESTRY_COLORS,
            "t-SNE — Blood HTN Samples by Ancestry\n(ComBat batch-corrected, top-2000 variable genes)",
            "t-SNE 1", "t-SNE 2",
            os.path.join(FIG_DIR, "tsne_by_ancestry.png"))

    scatter(tsne_coords, htn_label, htn_palette,
            "t-SNE — Blood HTN Samples by Condition\n(ComBat batch-corrected, top-2000 variable genes)",
            "t-SNE 1", "t-SNE 2",
            os.path.join(FIG_DIR, "tsne_by_condition.png"))

    log.info("Done.")


if __name__ == "__main__":
    main()
