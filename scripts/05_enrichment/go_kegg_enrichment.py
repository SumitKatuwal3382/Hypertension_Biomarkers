"""
GO and KEGG pathway enrichment for ancestry-specific hypertension biomarkers.

Input: top biomarker gene lists per ancestry (from ancestry_stratified_models.py)
       + significant DEG lists where available

Enrichment via g:Profiler (gprofiler-official):
  - GO:BP  — Biological Process
  - GO:MF  — Molecular Function
  - KEGG   — pathways

Output:
  results/tables/enrichment_{ancestry}_results.csv   — full enrichment table
  results/tables/enrichment_summary.csv              — top terms across all ancestries
  results/figures/enrichment_{ancestry}_dotplot.png  — dot plot per ancestry
  results/figures/enrichment_comparison.png          — cross-ancestry heatmap

Usage:
    python go_kegg_enrichment.py
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from gprofiler import GProfiler

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

os.makedirs(os.path.join(BASE, "scripts", "05_enrichment"), exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR,   exist_ok=True)

ANCESTRIES = {
    "African_American": "African American",
    "Chinese":          "Chinese",
    "European":         "European",
    "Caucasian":        "Caucasian",
}

SOURCES = ["GO:BP", "GO:MF", "KEGG"]
SOURCE_COLORS = {
    "GO:BP": "#4e79a7",
    "GO:MF": "#f28e2b",
    "KEGG":  "#e15759",
}


def load_gene_list(ancestry_key: str) -> list[str]:
    """Load top biomarker genes + DEG genes if available."""
    genes = set()

    # 1. Top SHAP biomarkers
    shap_path = os.path.join(TABLE_DIR, f"{ancestry_key}_top_biomarkers.csv")
    if os.path.exists(shap_path):
        df = pd.read_csv(shap_path)
        valid = df[df["gene"].notna() &
                   ~df["gene"].str.startswith("ENSG") &
                   ~df["gene"].str.startswith("ILMN") &
                   ~df["gene"].str.startswith("LOC") &
                   (df["gene"].str.len() > 1)]
        genes.update(valid["gene"].tolist())

    # 2. DEG table (where available)
    for deg_name in [f"{ancestry_key}_DEGs_significant.csv",
                     "GSE236442_DEGs_significant.csv",
                     f"GSE164196_DEGs_{ancestry_key.replace('_', '_vs_')}_unfiltered.csv"]:
        deg_path = os.path.join(TABLE_DIR, deg_name)
        if os.path.exists(deg_path):
            df = pd.read_csv(deg_path)
            gene_col = next((c for c in df.columns
                             if c.lower() in ["gene", "symbol", "external_gene_name", "gene_symbol"]), None)
            if gene_col:
                valid = df[gene_col].dropna().astype(str)
                valid = valid[~valid.str.startswith("ENSG") & ~valid.str.startswith("ILMN")]
                genes.update(valid.tolist())
                log.info(f"  Added {len(valid)} genes from {deg_name}")
            break

    return sorted(genes)


def run_enrichment(genes: list[str], ancestry_label: str) -> pd.DataFrame:
    if len(genes) < 5:
        log.warning(f"  Too few genes ({len(genes)}) for enrichment — skipping.")
        return pd.DataFrame()

    log.info(f"  Running g:Profiler on {len(genes)} genes ...")
    gp = GProfiler(return_dataframe=True)
    try:
        results = gp.profile(
            organism="hsapiens",
            query=genes,
            sources=SOURCES,
            significance_threshold_method="fdr",
            user_threshold=0.05,
            no_evidences=False,
        )
    except Exception as e:
        log.error(f"  g:Profiler error: {e}")
        return pd.DataFrame()

    if results.empty:
        log.warning(f"  No significant terms found for {ancestry_label}.")
        return results

    results["ancestry"] = ancestry_label
    results["-log10_pval"] = -np.log10(results["p_value"].clip(1e-300))
    results["gene_ratio"] = results["intersection_size"] / results["query_size"]
    log.info(f"  Significant terms: {len(results)}")
    return results


def dotplot(df: pd.DataFrame, ancestry_label: str, out_path: str, top_n: int = 15):
    if df.empty:
        return

    # Take top_n per source by p-value
    top = (df.sort_values("p_value")
             .groupby("source")
             .head(top_n // len(SOURCES) + 2)
             .sort_values(["-log10_pval"], ascending=False)
             .drop_duplicates("name")
             .head(top_n))

    if top.empty:
        return

    fig, ax = plt.subplots(figsize=(10, max(5, len(top) * 0.45 + 1.5)))

    scatter = ax.scatter(
        top["gene_ratio"],
        range(len(top)),
        s=top["intersection_size"] * 12,
        c=[SOURCE_COLORS.get(s, "#999") for s in top["source"]],
        alpha=0.85, edgecolors="white", linewidths=0.5
    )

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(
        [t[:60] + "…" if len(t) > 60 else t for t in top["name"]],
        fontsize=8
    )
    ax.set_xlabel("Gene Ratio (intersection / query)", fontsize=9)
    ax.set_title(f"GO/KEGG Enrichment — {ancestry_label} Hypertension", fontsize=10)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    # Legend: source colors
    handles = [mpatches.Patch(color=SOURCE_COLORS[s], label=s) for s in SOURCES
               if s in top["source"].values]
    ax.legend(handles=handles, title="Source", loc="lower right", fontsize=8)

    # Size legend
    sizes = [5, 20, 50]
    for sz in sizes:
        ax.scatter([], [], s=sz * 12, c="gray", alpha=0.6,
                   label=f"n={sz}")
    ax.legend(handles=handles +
              [plt.scatter([], [], s=sz * 12, c="gray", alpha=0.6, label=f"n={sz}")
               for sz in sizes],
              title="Source / Gene count",
              bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Dot plot → {out_path}")


def comparison_heatmap(all_results: dict[str, pd.DataFrame], out_path: str, top_n: int = 20):
    """Cross-ancestry heatmap of -log10(p) for shared/top terms."""
    # Collect top terms per ancestry
    top_terms = set()
    for anc, df in all_results.items():
        if df.empty:
            continue
        top_terms.update(df.nsmallest(top_n, "p_value")["name"].tolist())

    if not top_terms:
        return

    mat = {}
    for anc, df in all_results.items():
        if df.empty:
            mat[anc] = {t: 0 for t in top_terms}
            continue
        row = {}
        for t in top_terms:
            match = df[df["name"] == t]
            row[t] = match["-log10_pval"].values[0] if len(match) else 0
        mat[anc] = row

    heat = pd.DataFrame(mat).T.fillna(0)
    # Keep terms present in ≥2 ancestries
    heat = heat.loc[:, (heat > 0).sum() >= 2]
    if heat.empty:
        return
    heat = heat[heat.max(axis=0).nlargest(min(top_n, len(heat.columns))).index]

    fig, ax = plt.subplots(figsize=(max(10, len(heat.columns) * 0.7), max(4, len(heat) * 0.8)))
    im = ax.imshow(heat.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels([t[:45] + "…" if len(t) > 45 else t
                        for t in heat.columns],
                       rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels(heat.index, fontsize=9)
    ax.set_title("GO/KEGG Enrichment — Cross-Ancestry Comparison\n(-log10 FDR-adjusted p-value)",
                 fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label="-log10(p)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Comparison heatmap → {out_path}")


def main():
    gp = GProfiler(return_dataframe=True)
    all_results = {}
    all_rows = []

    for ancestry_key, ancestry_label in ANCESTRIES.items():
        log.info(f"\n{'='*55}")
        log.info(f"  {ancestry_label}")
        log.info(f"{'='*55}")

        genes = load_gene_list(ancestry_key)
        log.info(f"  Gene list: {len(genes)} genes → {genes[:8]}")

        df = run_enrichment(genes, ancestry_label)
        all_results[ancestry_label] = df

        if not df.empty:
            out_csv = os.path.join(TABLE_DIR, f"enrichment_{ancestry_key}_results.csv")
            df.to_csv(out_csv, index=False)
            log.info(f"  Full table → {out_csv}")

            # Print top 5 per source
            for src in SOURCES:
                sub = df[df["source"] == src].nsmallest(5, "p_value")
                if not sub.empty:
                    log.info(f"\n  Top {src}:")
                    for _, r in sub.iterrows():
                        log.info(f"    {r['name'][:55]:55s}  p={r['p_value']:.2e}"
                                 f"  n={r['intersection_size']}")

            dotplot(df, ancestry_label,
                    os.path.join(FIG_DIR, f"enrichment_{ancestry_key}_dotplot.png"))
            all_rows.append(df)

    # Combined summary
    if all_rows:
        summary = pd.concat(all_rows, ignore_index=True)
        summary_path = os.path.join(TABLE_DIR, "enrichment_summary.csv")
        summary.to_csv(summary_path, index=False)
        log.info(f"\nSummary table → {summary_path}  ({len(summary)} terms)")

        comparison_heatmap(
            all_results,
            os.path.join(FIG_DIR, "enrichment_comparison_heatmap.png")
        )

    log.info("\nDone.")


if __name__ == "__main__":
    main()
