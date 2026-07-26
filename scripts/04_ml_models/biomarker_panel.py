"""
Step 2: Intersect DEG lists with SHAP top features → final biomarker panel.

Logic per ancestry:
  African American — FDR<0.05 DEGs  ∩  SHAP top features  (both statistically valid)
  Chinese          — FDR<0.05 DEGs  ∩  SHAP top features
  European         — nominal DEGs   ∩  SHAP top features  (labeled exploratory)
  Caucasian        — nominal DEGs   ∩  SHAP top features  (labeled exploratory)

Output:
  results/tables/final_biomarker_panel.csv     — combined panel, all ancestries
  results/figures/biomarker_venn.png           — 2×2 Venn overlap
  results/figures/biomarker_heatmap.png        — log2FC heatmap across ancestries
  results/figures/biomarker_upset.png          — UpSet-style membership chart
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

ANCESTRY_CONFIGS = {
    "African_American": {"label": "African American", "evidence": "FDR-significant"},
    "Chinese":          {"label": "Chinese",          "evidence": "FDR-significant"},
    "European":         {"label": "European",         "evidence": "nominal (exploratory)"},
    "Caucasian":        {"label": "Caucasian",        "evidence": "nominal (exploratory)"},
}

ANCESTRY_COLORS = {
    "African American": "#4e79a7",
    "Chinese":          "#e15759",
    "European":         "#59a14f",
    "Caucasian":        "#f28e2b",
}


def load_shap_genes(ancestry_key: str) -> set:
    path = os.path.join(TABLE_DIR, f"{ancestry_key}_top_biomarkers.csv")
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path)
    genes = df["gene"].dropna().astype(str)
    # Drop unresolved IDs
    genes = genes[~genes.str.startswith("ENSG") &
                  ~genes.str.startswith("ILMN") &
                  (genes.str.len() > 1)]
    return set(genes)


def load_deg_genes(ancestry_key: str) -> tuple[set, pd.DataFrame]:
    path = os.path.join(TABLE_DIR, f"{ancestry_key}_DEGs_significant.csv")
    if not os.path.exists(path):
        return set(), pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return set(), df
    genes = df["gene"].dropna().astype(str)
    genes = genes[~genes.str.startswith("ENSG") &
                  ~genes.str.startswith("ILMN") &
                  (genes.str.len() > 1)]
    return set(genes), df.set_index("gene")


def build_panel():
    panels = {}
    all_deg_dfs = {}

    for ancestry_key, cfg in ANCESTRY_CONFIGS.items():
        label    = cfg["label"]
        evidence = cfg["evidence"]

        shap_genes        = load_shap_genes(ancestry_key)
        deg_genes, deg_df = load_deg_genes(ancestry_key)

        log.info(f"\n{label}:")
        log.info(f"  SHAP genes:  {len(shap_genes)}")
        log.info(f"  DEG genes:   {len(deg_genes)}  ({evidence})")

        intersection = shap_genes & deg_genes
        log.info(f"  Intersection: {sorted(intersection)}")

        # If intersection is empty, fall back to SHAP-only (add flag)
        if len(intersection) == 0:
            log.warning(f"  No intersection — using SHAP top genes as panel (no DEG support)")
            intersection = shap_genes
            evidence += " (SHAP-only, no DEG overlap)"

        panels[label] = {"genes": intersection, "evidence": evidence, "shap": shap_genes, "deg": deg_genes}
        all_deg_dfs[label] = deg_df

    return panels, all_deg_dfs


def make_panel_table(panels, all_deg_dfs) -> pd.DataFrame:
    rows = []
    for label, info in panels.items():
        deg_df = all_deg_dfs.get(label, pd.DataFrame())
        for gene in sorted(info["genes"]):
            row = {
                "ancestry":  label,
                "gene":      gene,
                "evidence":  info["evidence"],
                "in_shap":   gene in info["shap"],
                "in_deg":    gene in info["deg"],
            }
            if not deg_df.empty and gene in deg_df.index:
                g = deg_df.loc[gene]
                # Handle duplicate index entries
                if isinstance(g, pd.DataFrame):
                    g = g.iloc[0]
                row["log2FC"] = round(float(g.get("log2FC", np.nan)), 3)
                row["padj"]   = float(g.get("padj", np.nan))
                row["pval"]   = float(g.get("pval", np.nan))
            else:
                row["log2FC"] = np.nan
                row["padj"]   = np.nan
                row["pval"]   = np.nan
            rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(["ancestry", "in_deg", "in_shap"], ascending=[True, False, False])
    return df


def venn_diagram(panels: dict, out_path: str):
    """2×2 grid of pairwise overlap Venns for the 4 ancestries."""
    labels_list = list(panels.keys())
    gene_sets   = [panels[l]["genes"] for l in labels_list]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle("Biomarker Panel Overlap Across Ancestries", fontsize=12)

    pairs = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
    for ax, (i, j) in zip(axes.flat, pairs):
        A, B   = gene_sets[i], gene_sets[j]
        lA, lB = labels_list[i], labels_list[j]
        only_A = A - B
        only_B = B - A
        both   = A & B

        # Draw two overlapping ellipses
        e1 = Ellipse((0.35, 0.5), 0.55, 0.7, angle=0,
                     fill=True, facecolor=ANCESTRY_COLORS[lA], alpha=0.35,
                     edgecolor=ANCESTRY_COLORS[lA], linewidth=1.5)
        e2 = Ellipse((0.65, 0.5), 0.55, 0.7, angle=0,
                     fill=True, facecolor=ANCESTRY_COLORS[lB], alpha=0.35,
                     edgecolor=ANCESTRY_COLORS[lB], linewidth=1.5)
        ax.add_patch(e1)
        ax.add_patch(e2)

        ax.text(0.18, 0.5, str(len(only_A)), ha="center", va="center",
                fontsize=16, fontweight="bold", color=ANCESTRY_COLORS[lA])
        ax.text(0.82, 0.5, str(len(only_B)), ha="center", va="center",
                fontsize=16, fontweight="bold", color=ANCESTRY_COLORS[lB])
        ax.text(0.50, 0.5, str(len(both)),   ha="center", va="center",
                fontsize=16, fontweight="bold", color="black")

        # Shared gene names (if ≤5)
        if 0 < len(both) <= 5:
            ax.text(0.50, 0.25, "\n".join(sorted(both)),
                    ha="center", va="center", fontsize=7, color="black",
                    style="italic")

        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title(f"{lA}\nvs {lB}", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Venn diagram → {out_path}")


def log2fc_heatmap(panel_df: pd.DataFrame, all_deg_dfs: dict, out_path: str):
    """Heatmap: genes (rows) × ancestries (cols), colored by log2FC."""
    all_labels = list(ANCESTRY_COLORS.keys())

    # Get log2FC for every panel gene in every ancestry's DEG table
    panel_genes = sorted(panel_df["gene"].unique())

    mat = pd.DataFrame(index=panel_genes, columns=all_labels, dtype=float)
    for label, deg_df in all_deg_dfs.items():
        if deg_df.empty:
            continue
        for gene in panel_genes:
            if gene in deg_df.index:
                g = deg_df.loc[gene]
                if isinstance(g, pd.DataFrame):
                    g = g.iloc[0]
                mat.loc[gene, label] = float(g.get("log2FC", np.nan))

    # Drop genes with no log2FC data at all
    mat = mat.dropna(how="all")
    if mat.empty:
        log.warning("No log2FC data for heatmap")
        return

    # Cluster rows by mean absolute log2FC
    mat["_sort"] = mat.abs().mean(axis=1)
    mat = mat.sort_values("_sort", ascending=False).drop(columns="_sort")

    # Limit to top 40 genes for readability
    mat = mat.head(40)

    fig, ax = plt.subplots(figsize=(8, max(6, len(mat) * 0.35 + 1.5)))
    vmax = max(1.0, mat.abs().max().max())
    im = ax.imshow(mat.values.astype(float), cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels(mat.index, fontsize=8)

    # Mark cells where gene is in the panel for that ancestry
    for ai, label in enumerate(all_labels):
        panel_for_anc = set(panel_df[panel_df["ancestry"] == label]["gene"])
        for gi, gene in enumerate(mat.index):
            if gene in panel_for_anc:
                ax.add_patch(plt.Rectangle((ai - 0.5, gi - 0.5), 1, 1,
                                           fill=False, edgecolor="black",
                                           linewidth=1.5))

    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02,
                 label="log2FC (HTN vs control)")
    ax.set_title("Biomarker Panel — log2 Fold Change by Ancestry\n"
                 "(black border = gene in final panel for that ancestry)",
                 fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Heatmap → {out_path}")


def cross_ancestry_summary(panels: dict):
    """Print genes appearing in 2+ ancestries."""
    from collections import Counter
    gene_count = Counter()
    gene_ancestries = {}
    for label, info in panels.items():
        for g in info["genes"]:
            gene_count[g] += 1
            gene_ancestries.setdefault(g, []).append(label)

    shared = {g: ancs for g, ancs in gene_ancestries.items() if len(ancs) >= 2}
    log.info(f"\n{'='*55}")
    log.info(f"Genes in 2+ ancestry panels: {len(shared)}")
    for gene, ancs in sorted(shared.items(), key=lambda x: -len(x[1])):
        log.info(f"  {gene:20s}  {', '.join(ancs)}")
    return shared


def main():
    panels, all_deg_dfs = build_panel()

    panel_df = make_panel_table(panels, all_deg_dfs)
    out_csv  = os.path.join(TABLE_DIR, "final_biomarker_panel.csv")
    panel_df.to_csv(out_csv, index=False)
    log.info(f"\nFinal panel → {out_csv}  ({len(panel_df)} gene-ancestry pairs)")

    # Print per-ancestry counts
    log.info("\nPanel size per ancestry:")
    for label, grp in panel_df.groupby("ancestry"):
        both = grp[grp["in_shap"] & grp["in_deg"]]
        log.info(f"  {label:20s}: {len(grp)} genes  "
                 f"({len(both)} SHAP∩DEG, {len(grp)-len(both)} SHAP-only)")

    cross_ancestry_summary(panels)

    venn_diagram(panels, os.path.join(FIG_DIR, "biomarker_venn.png"))
    log2fc_heatmap(panel_df, all_deg_dfs,
                   os.path.join(FIG_DIR, "biomarker_heatmap.png"))

    log.info("\nDone.")


if __name__ == "__main__":
    main()
