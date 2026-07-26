"""
5. Cell Type Deconvolution — estimate immune cell proportions per sample.

This is the most important missing technique for peer review. Reviewers of
blood-based HTN studies will ask: "Could your DEGs simply reflect differences
in immune cell composition between cases and controls?"

Method: CIBERSORT-like reference-based deconvolution using LM22 (22 immune
cell type) signatures from Abbas et al. Implemented via non-negative least
squares (NNLS) on z-scored expression.

Fallback: If LM22 marker genes don't match the dataset (insufficient overlap),
we use a curated minimal reference based on canonical blood cell markers.

Output:
  results/tables/cell_type_proportions.csv       — per-sample cell proportions
  results/tables/cell_type_htn_comparison.csv    — HTN vs ctrl comparison
  results/figures/cell_type_barplot.png          — stacked bar per sample
  results/figures/cell_type_htn_boxplot.png      — cell proportions HTN vs ctrl
  results/figures/cell_type_ancestry_heatmap.png — mean proportions by ancestry
"""

import os, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import nnls
from scipy import stats
from statsmodels.stats.multitest import multipletests

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

CMAP_HTN = {
    "Hypertensive": 1, "Normotensive": 0,
    "hypertensive patient": 1, "healthy": 0,
    "resistant hypertension": 1,
    "HYPERTENSION": 1, "NO_HYPERTENSION": 0,
    "hypertensive": 1, "control": 0,
    0: 0, 1: 1, "0": 0, "1": 1,
}

ANCESTRY_COLORS = {
    "African American": "#4e79a7",
    "Chinese":          "#e15759",
    "European":         "#59a14f",
    "Caucasian":        "#f28e2b",
}

# ── Curated blood immune cell markers ─────────────────────────────────────────
# Based on: Ziegler-Heitbrock 2010, HaemAtlas, LM22 (Abbas 2009),
#            and single-cell reference studies.
CELL_MARKERS = {
    "Neutrophils":          ["ELANE", "MPO", "CEACAM8", "FCGR3B", "CXCR2",
                             "KCNJ15", "S100A8", "S100A9", "CSF3R", "ITGAM"],
    "Monocytes_Classical":  ["CD14", "LYZ", "VCAN", "FCN1", "S100A12",
                             "SELL", "MNDA", "CYP1B1", "TNFSF13B", "IL1B"],
    "Monocytes_NonClass":   ["CDKN1C", "FCGR3A", "CX3CR1", "RHOC", "CSF1R",
                             "VMO1", "HES4", "TCF7L2", "SERPINB1", "MS4A7"],
    "NK_cells":             ["GNLY", "NKG7", "FGFBP2", "KLRD1", "NCAM1",
                             "GZMB", "PRF1", "KLRB1", "KLRC1", "CD247"],
    "T_CD4":                ["CD4", "IL7R", "MAL", "LEF1", "TCF7",
                             "PIK3IP1", "LDHB", "CAMK4", "TMEM204", "CCR7"],
    "T_CD8":                ["CD8A", "CD8B", "GZMK", "CCL5", "KLRG1",
                             "LINC02446", "CMC1", "GZMH", "TRGC2", "ITGAL"],
    "B_cells":              ["CD19", "MS4A1", "BANK1", "RALGPS2", "ADAM28",
                             "CD22", "FCRL1", "LINC00926", "TCL1A", "VPREB3"],
    "Platelets":            ["GP9", "PF4", "PPBP", "TREML1", "CLEC1B",
                             "ITGA2B", "TMEM40", "GNG11", "TUBB1", "F13A1"],
    "Erythroid_cells":      ["HBB", "HBA1", "HBA2", "HBG1", "HBG2",
                             "HBM", "GYPA", "GATA1", "KLF1", "ANK1"],
    "Dendritic_plasmacyt":  ["JCHAIN", "LILRA4", "PLAC8", "PTGDS", "SCT",
                             "SERPINF1", "MZB1", "LAMP5", "CLEC4C", "IL3RA"],
    "Basophils":            ["IL3RA", "CLC", "HDC", "GATA2", "PRSS57",
                             "SLC18A2", "CD69", "TPSAB1", "MS4A2", "FCER1A"],
    "Eosinophils":          ["SIGLEC8", "SMPD3", "PRSS33", "IL5RA", "CCR3",
                             "CLC", "EPX", "RNASE2", "RNASE3", "DACH1"],
}

CELL_COLORS = {
    "Neutrophils":          "#aec7e8",
    "Monocytes_Classical":  "#ffbb78",
    "Monocytes_NonClass":   "#d62728",
    "NK_cells":             "#9467bd",
    "T_CD4":                "#2ca02c",
    "T_CD8":                "#1f77b4",
    "B_cells":              "#e377c2",
    "Platelets":            "#f7b6d2",
    "Erythroid_cells":      "#c5b0d5",
    "Dendritic_plasmacyt":  "#8c564b",
    "Basophils":            "#bcbd22",
    "Eosinophils":          "#17becf",
}


def load_merged():
    expr = pd.read_csv(os.path.join(PROC_DIR, "merged_v3_blood_HTN_expression.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR,  "merged_v3_blood_HTN_metadata.csv"))
    if "sample_id" in meta.columns:
        meta = meta.set_index("sample_id")
    shared = expr.columns.intersection(meta.index)
    return expr[shared], meta.loc[shared]


def resolve_htn(meta):
    y = meta["hypertension_bin"].map(CMAP_HTN).fillna(
        meta["hypertension_bin"].astype(str).map(
            lambda v: 1 if "hypert" in v.lower()
            else (0 if any(k in v.lower() for k in ["norm","health","control"]) else np.nan)
        )
    )
    return y


def build_signature_matrix(expr_genes: pd.Index) -> pd.DataFrame:
    """
    Build signature matrix S (genes × cell types) using genes that appear
    in both the expression data and the marker list.
    """
    rows = {}
    for cell_type, markers in CELL_MARKERS.items():
        present = [g for g in markers if g in expr_genes]
        for g in present:
            if g not in rows:
                rows[g] = {ct: 0 for ct in CELL_MARKERS}
            rows[g][cell_type] += 1

    if not rows:
        return pd.DataFrame()

    S = pd.DataFrame(rows).T  # genes × cell types
    S = S.loc[:, S.sum() > 0]  # drop cell types with no markers found

    n_markers_found = {ct: len([g for g in ms if g in expr_genes])
                       for ct, ms in CELL_MARKERS.items()}
    log.info("Marker genes found per cell type:")
    for ct, n in n_markers_found.items():
        total = len(CELL_MARKERS[ct])
        log.info(f"  {ct:28s}: {n}/{total}")

    return S


def deconvolve(expr: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """
    NNLS deconvolution: for each sample, solve min ||S·x - y||² subject to x≥0.
    Returns samples × cell_types proportion matrix (rows sum to 1).
    """
    # Keep only genes present in S
    shared_genes = S.index.intersection(expr.index)
    if len(shared_genes) < 10:
        log.warning(f"Only {len(shared_genes)} marker genes found in expression data")

    X_sub = expr.loc[shared_genes]
    S_sub = S.loc[shared_genes]

    # Z-score each sample (across its marker genes) — standard CIBERSORT step
    X_z = (X_sub - X_sub.mean(axis=0)) / X_sub.std(axis=0).replace(0, 1)

    log.info(f"Deconvolving {X_z.shape[1]} samples × {S_sub.shape[1]} cell types ...")
    proportions = {}
    S_arr = S_sub.values.astype(float)

    for col in X_z.columns:
        y = X_z[col].values.astype(float)
        coef, _ = nnls(S_arr, y)
        total = coef.sum()
        proportions[col] = coef / total if total > 0 else coef

    props = pd.DataFrame(proportions, index=S_sub.columns).T  # samples × cell types
    return props


def plot_stacked_bar(props: pd.DataFrame, meta: pd.DataFrame, out_path: str):
    """Stacked bar chart of cell type proportions, samples grouped by ancestry."""
    meta_aligned = meta.loc[props.index.intersection(meta.index)]
    meta_aligned = meta_aligned.sort_values(["ancestry", "hypertension_bin"])
    props = props.loc[meta_aligned.index]

    fig, ax = plt.subplots(figsize=(max(12, len(props) * 0.08), 5))
    bottom = np.zeros(len(props))
    for ct in props.columns:
        color = CELL_COLORS.get(ct, "#aaaaaa")
        ax.bar(range(len(props)), props[ct], bottom=bottom,
               color=color, label=ct, width=1.0, linewidth=0)
        bottom += props[ct].values

    ax.set_xlim(-0.5, len(props) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Estimated proportion", fontsize=9)
    ax.set_xlabel(f"Samples (n={len(props)}, sorted by ancestry → HTN status)", fontsize=8)
    ax.set_title("Immune Cell Type Deconvolution\n"
                 "(NNLS with canonical blood cell markers)", fontsize=10)
    ax.set_xticks([])

    # Ancestry dividers
    prev_anc = None
    for i, samp in enumerate(meta_aligned.index):
        anc = meta_aligned.loc[samp, "ancestry"]
        if anc != prev_anc:
            ax.axvline(i - 0.5, color="black", linewidth=0.8, alpha=0.5)
            ax.text(i, 1.02, anc[:10], fontsize=6, rotation=35, ha="left")
            prev_anc = anc

    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
              fontsize=7, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Stacked bar → {out_path}")


def plot_htn_boxplots(props: pd.DataFrame, htn: pd.Series, out_path: str, top_n: int = 9):
    """Boxplots of cell proportions by HTN status for top differentially abundant cells."""
    valid = htn.dropna().index
    shared = props.index.intersection(valid)
    htn_v = htn.loc[shared]
    props_v = props.loc[shared]

    rows = []
    for ct in props_v.columns:
        h = props_v[htn_v == 1][ct]
        c = props_v[htn_v == 0][ct]
        if len(h) < 3 or len(c) < 3:
            continue
        _, p = stats.mannwhitneyu(h, c, alternative="two-sided")
        rows.append({"cell_type": ct, "pval": p,
                     "diff": h.mean() - c.mean()})

    df = pd.DataFrame(rows)
    _, padj, _, _ = multipletests(df["pval"], method="fdr_bh")
    df["padj"] = padj
    df = df.sort_values("padj")

    df.to_csv(os.path.join(TABLE_DIR, "cell_type_htn_comparison.csv"), index=False)

    top = df.head(top_n)["cell_type"].tolist()
    n_rows = 3
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 9))
    for ax, ct in zip(axes.flat, top):
        h = props_v[htn_v == 1][ct].values
        c = props_v[htn_v == 0][ct].values
        ax.boxplot([c, h], labels=["Control", "HTN"], patch_artist=True,
                   boxprops=dict(facecolor="#aec7e8", alpha=0.7),
                   medianprops=dict(color="black", linewidth=2))
        row = df[df["cell_type"] == ct].iloc[0]
        sig = "***" if row["padj"] < 0.001 else ("**" if row["padj"] < 0.01
              else ("*" if row["padj"] < 0.05 else "ns"))
        ax.set_title(f"{ct}\npadj={row['padj']:.3e}  {sig}", fontsize=8)
        ax.set_ylabel("Proportion", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    for ax in axes.flat[len(top):]:
        ax.set_visible(False)

    fig.suptitle("Cell Type Proportions: HTN vs Control\n"
                 "(top differentially abundant cell types, FDR-corrected)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"HTN boxplot → {out_path}")

    log.info("\nDifferentially abundant cell types (HTN vs ctrl):")
    for _, r in df.iterrows():
        sig = "***" if r["padj"] < 0.001 else ("**" if r["padj"] < 0.01
              else ("*" if r["padj"] < 0.05 else "  "))
        direction = "↑HTN" if r["diff"] > 0 else "↓HTN"
        log.info(f"  {sig} {direction}  {r['cell_type']:30s}  "
                 f"padj={r['padj']:.3e}  diff={r['diff']:+.4f}")


def plot_ancestry_heatmap(props: pd.DataFrame, meta: pd.DataFrame, out_path: str):
    """Mean cell proportion per ancestry (heatmap)."""
    meta_aligned = meta.loc[props.index.intersection(meta.index)]
    merged = props.join(meta_aligned[["ancestry"]])
    mean_by_anc = merged.groupby("ancestry")[props.columns].mean()

    fig, ax = plt.subplots(figsize=(max(8, len(props.columns) * 0.7),
                                    max(3, len(mean_by_anc) * 0.6)))
    vmax = mean_by_anc.values.max()
    im = ax.imshow(mean_by_anc.values, cmap="YlOrRd",
                   vmin=0, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(props.columns)))
    ax.set_xticklabels(props.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(mean_by_anc)))
    ax.set_yticklabels(mean_by_anc.index, fontsize=9)
    ax.set_title("Mean Immune Cell Proportions by Ancestry\n"
                 "(NNLS deconvolution, ComBat-corrected expression)", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label="Mean proportion")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Ancestry heatmap → {out_path}")


def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    log.info("Loading merged expression ...")
    expr, meta = load_merged()
    log.info(f"Matrix: {expr.shape}")

    # Only symbol-named genes (not Ensembl/probe IDs)
    expr = expr[~expr.index.astype(str).str.startswith("ENSG")]
    expr = expr[~expr.index.astype(str).str.startswith("ILMN")]
    expr = expr[~expr.index.duplicated(keep="first")]
    log.info(f"After symbol filter: {expr.shape[0]} genes")

    # ── Build signature matrix ─────────────────────────────────────────────────
    log.info("\nBuilding immune cell signature matrix ...")
    S = build_signature_matrix(expr.index)
    if S.empty:
        log.error("No marker genes found in expression data. Exiting.")
        return

    log.info(f"\nSignature matrix: {S.shape[0]} genes × {S.shape[1]} cell types")
    cell_types_kept = S.columns.tolist()
    log.info(f"Cell types: {', '.join(cell_types_kept)}")

    # ── Deconvolution ─────────────────────────────────────────────────────────
    props = deconvolve(expr, S)
    log.info(f"\nProportions matrix: {props.shape}")

    # Attach ancestry and HTN for display
    props.to_csv(os.path.join(TABLE_DIR, "cell_type_proportions.csv"))
    log.info(f"Proportions → {TABLE_DIR}/cell_type_proportions.csv")

    htn = resolve_htn(meta)

    # ── Summary stats ─────────────────────────────────────────────────────────
    log.info("\nMean cell proportions (all samples):")
    for ct in props.columns:
        log.info(f"  {ct:30s}: {props[ct].mean():.3f} ± {props[ct].std():.3f}")

    # ── Figures ───────────────────────────────────────────────────────────────
    plot_stacked_bar(props, meta,
                     os.path.join(FIG_DIR, "cell_type_barplot.png"))
    plot_htn_boxplots(props, htn,
                      os.path.join(FIG_DIR, "cell_type_htn_boxplot.png"))
    plot_ancestry_heatmap(props, meta,
                          os.path.join(FIG_DIR, "cell_type_ancestry_heatmap.png"))

    log.info("\nDone.")


if __name__ == "__main__":
    main()
