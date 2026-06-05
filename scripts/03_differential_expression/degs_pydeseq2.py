"""
Differential expression analysis for Hypertension Biomarkers project.

Two modes:
  --already_normalized  Uses linear model (OLS) + BH-FDR on log2-transformed data.
                        Appropriate for pre-normalized data (Cufflinks FPKM, etc.).
  (default)             PyDESeq2 Wald test on raw integer counts.

Runs:
  1. All samples combined (hypertensive vs control)
  2. Per-ancestry group if --ancestry_col is provided

Outputs:
  results/tables/<GSE_ID>_DEGs_<group>_all.csv       — all genes tested
  results/tables/<GSE_ID>_DEGs_<group>_significant.csv — FDR<0.05 & |log2FC|>1
  results/tables/<GSE_ID>_DEG_summary.csv
  results/figures/<GSE_ID>_volcano_<group>.png

Usage:
    python degs_pydeseq2.py --gse GSE164196 --already_normalized
    python degs_pydeseq2.py --gse GSE164196 --already_normalized --ancestry_col race
    python degs_pydeseq2.py --gse GSE164196 --condition_col hypertension  # raw counts mode
"""

import argparse
import os
import logging
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
META_DIR  = os.path.join(BASE, "data", "metadata")
PROC_DIR  = os.path.join(BASE, "data", "processed")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

FC_THRESHOLD  = 1.0
FDR_THRESHOLD = 0.05
KEY_GENES = {"AGT", "NOS3", "NR3C2", "IL6", "TNF", "TNFA",
             "MIR21", "MIR155", "MIR126", "MIR146A"}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_processed(gse_id: str) -> pd.DataFrame:
    path = os.path.join(PROC_DIR, f"{gse_id}_processed.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run scripts/02_preprocessing/preprocess.py first."
        )
    df = pd.read_csv(path, index_col=0)
    log.info(f"Loaded processed expression: {df.shape} (genes x samples)")
    return df


def load_metadata(gse_id: str) -> pd.DataFrame:
    path = os.path.join(META_DIR, f"{gse_id}_metadata.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Metadata not found: {path}")
    return pd.read_csv(path, index_col="sample_id")


# ---------------------------------------------------------------------------
# DEG methods
# ---------------------------------------------------------------------------

def run_lm_deg(expr: pd.DataFrame, meta: pd.DataFrame,
               condition_col: str, label: str) -> pd.DataFrame:
    """
    Linear model DEG on log2-normalized data.
    For each gene: OLS y ~ condition, extract coefficient + t-test p-value.
    Applies Benjamini-Hochberg FDR correction.
    Returns DataFrame sorted by padj.
    """
    from statsmodels.stats.multitest import multipletests

    shared = expr.columns.intersection(meta.index)
    if len(shared) < 4:
        log.warning(f"[{label}] Only {len(shared)} samples — skipping.")
        return pd.DataFrame()

    expr_sub = expr[shared]
    cond = meta.loc[shared, condition_col].astype(str)
    levels = sorted(cond.unique())
    if len(levels) < 2:
        log.warning(f"[{label}] Only one condition level: {levels} — skipping.")
        return pd.DataFrame()

    # Encode condition as 0/1 (last level = 1 = "case")
    y = (cond == levels[-1]).astype(float).values
    n_case = y.sum()
    n_ctrl = len(y) - n_case
    log.info(f"[{label}] {levels[0]}={int(n_ctrl)}  {levels[-1]}={int(n_case)}")

    X = expr_sub.values  # genes x samples
    n_genes = X.shape[0]

    log2fc_arr  = np.zeros(n_genes)
    pvalue_arr  = np.ones(n_genes)
    mean_case   = np.zeros(n_genes)
    mean_ctrl   = np.zeros(n_genes)

    for i in range(n_genes):
        g = X[i]
        g_case = g[y == 1]
        g_ctrl = g[y == 0]
        mean_case[i] = g_case.mean()
        mean_ctrl[i] = g_ctrl.mean()
        log2fc_arr[i] = mean_case[i] - mean_ctrl[i]  # already in log2 space
        if g_case.std() == 0 and g_ctrl.std() == 0:
            continue
        _, pvalue_arr[i] = stats.ttest_ind(g_case, g_ctrl, equal_var=False)

    _, padj_arr, _, _ = multipletests(pvalue_arr, method="fdr_bh")

    results = pd.DataFrame({
        "gene":           expr_sub.index,
        "log2FoldChange": log2fc_arr,
        "mean_case":      mean_case,
        "mean_ctrl":      mean_ctrl,
        "pvalue":         pvalue_arr,
        "padj":           padj_arr,
        "label":          label,
        "n_case":         int(n_case),
        "n_ctrl":         int(n_ctrl),
    })
    results = results.sort_values("padj").reset_index(drop=True)

    n_sig = ((results.padj < FDR_THRESHOLD) & (results.log2FoldChange.abs() > FC_THRESHOLD)).sum()
    log.info(f"[{label}] Significant DEGs (FDR<{FDR_THRESHOLD}, |lfc|>{FC_THRESHOLD}): {n_sig}")
    return results


def run_deseq2_deg(counts: pd.DataFrame, meta: pd.DataFrame,
                   condition_col: str, label: str) -> pd.DataFrame:
    """PyDESeq2 Wald test on raw integer counts."""
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
        from pydeseq2.default_inference import DefaultInference
    except ImportError:
        raise ImportError("pydeseq2 not installed. Use --already_normalized for pre-normalized data.")

    shared = counts.columns.intersection(meta.index)
    if len(shared) < 4:
        log.warning(f"[{label}] Only {len(shared)} samples — skipping.")
        return pd.DataFrame()

    counts_T = counts[shared].T.astype(int)
    meta_sub = meta.loc[shared, [condition_col]].copy()
    meta_sub[condition_col] = meta_sub[condition_col].astype("category")

    inference = DefaultInference(n_cpus=4)
    dds = DeseqDataSet(counts=counts_T, metadata=meta_sub,
                       design_factors=condition_col, inference=inference)
    dds.deseq2()

    levels = meta_sub[condition_col].cat.categories.tolist()
    stat_res = DeseqStats(dds, contrast=[condition_col, levels[-1], levels[0]],
                          inference=inference)
    stat_res.summary()

    results = stat_res.results_df.copy().reset_index()
    results.columns = ["gene"] + list(results.columns[1:])
    results["label"] = label
    n_sig = ((results.padj < FDR_THRESHOLD) & (results.log2FoldChange.abs() > FC_THRESHOLD)).sum()
    log.info(f"[{label}] Significant DEGs: {n_sig}")
    return results


# ---------------------------------------------------------------------------
# Volcano plot
# ---------------------------------------------------------------------------

def volcano_plot(results: pd.DataFrame, label: str, gse_id: str,
                 condition_levels: tuple = ("0", "1")):
    os.makedirs(FIG_DIR, exist_ok=True)

    df = results.dropna(subset=["log2FoldChange", "padj"]).copy()
    df["-log10padj"] = -np.log10(df["padj"].clip(lower=1e-300))

    sig_up = (df.padj < FDR_THRESHOLD) & (df.log2FoldChange >  FC_THRESHOLD)
    sig_dn = (df.padj < FDR_THRESHOLD) & (df.log2FoldChange < -FC_THRESHOLD)
    ns     = ~(sig_up | sig_dn)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df.loc[ns,     "log2FoldChange"], df.loc[ns,     "-log10padj"],
               c="#BBBBBB", s=10, alpha=0.4, label="NS", rasterized=True)
    ax.scatter(df.loc[sig_up, "log2FoldChange"], df.loc[sig_up, "-log10padj"],
               c="#E74C3C", s=18, alpha=0.8, label=f"Up ({sig_up.sum()})")
    ax.scatter(df.loc[sig_dn, "log2FoldChange"], df.loc[sig_dn, "-log10padj"],
               c="#2980B9", s=18, alpha=0.8, label=f"Down ({sig_dn.sum()})")

    # Annotate key genes of interest that are significant
    for _, row in df[sig_up | sig_dn].iterrows():
        gene_up = str(row["gene"]).upper()
        if gene_up in KEY_GENES:
            ax.annotate(row["gene"],
                        xy=(row["log2FoldChange"], row["-log10padj"]),
                        xytext=(5, 3), textcoords="offset points",
                        fontsize=7, color="#2C3E50",
                        arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    # Annotate top 10 most significant genes by name
    top10 = df[sig_up | sig_dn].nsmallest(10, "padj")
    for _, row in top10.iterrows():
        gene_name = row.get("external_gene_name", row["gene"])
        if pd.isna(gene_name) or str(gene_name) == "nan":
            gene_name = str(row["gene"])
        ax.annotate(gene_name,
                    xy=(row["log2FoldChange"], row["-log10padj"]),
                    xytext=(6, 2), textcoords="offset points",
                    fontsize=6.5, color="#1A1A2E")

    ax.axvline(x= FC_THRESHOLD, linestyle="--", color="gray", lw=0.8)
    ax.axvline(x=-FC_THRESHOLD, linestyle="--", color="gray", lw=0.8)
    ax.axhline(y=-np.log10(FDR_THRESHOLD), linestyle="--", color="gray", lw=0.8)
    ax.set_xlabel("log2 Fold Change", fontsize=11)
    ax.set_ylabel("-log10(adj. p-value)", fontsize=11)
    case_label = f"HTN=1" if condition_levels == ("0", "1") else condition_levels[1]
    ctrl_label = f"HTN=0" if condition_levels == ("0", "1") else condition_levels[0]
    ax.set_title(f"{gse_id} — DEGs: {case_label} vs {ctrl_label}\n({label})", fontsize=11)
    ax.legend(fontsize=9)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"{gse_id}_volcano_{label}.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"Volcano plot saved → {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gse", required=True)
    parser.add_argument("--already_normalized", action="store_true",
                        help="Use linear model (log2 data). Skip PyDESeq2.")
    parser.add_argument("--condition_col", default="hypertension")
    parser.add_argument("--ancestry_col",  default=None)
    args = parser.parse_args()

    gse_id = args.gse
    log.info(f"=== DEG Analysis: {gse_id} ===")
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    expr     = load_processed(gse_id)
    metadata = load_metadata(gse_id)

    # Align
    shared = expr.columns.intersection(metadata.index)
    expr   = expr[shared]
    meta   = metadata.loc[shared]

    all_results = []

    def _run(expr_sub, meta_sub, label):
        if args.already_normalized:
            return run_lm_deg(expr_sub, meta_sub, args.condition_col, label)
        else:
            return run_deseq2_deg(expr_sub, meta_sub, args.condition_col, label)

    # ── All samples ──
    res_all = _run(expr, meta, label="all_samples")
    if not res_all.empty:
        all_results.append(res_all)
        levels = sorted(meta[args.condition_col].astype(str).unique())
        volcano_plot(res_all, "all_samples", gse_id, condition_levels=tuple(levels))

    # ── Per ancestry ──
    if args.ancestry_col and args.ancestry_col in meta.columns:
        for ancestry in sorted(meta[args.ancestry_col].dropna().unique()):
            idx = meta[meta[args.ancestry_col] == ancestry].index
            if len(idx) < 6:
                log.warning(f"Skipping '{ancestry}': only {len(idx)} samples.")
                continue
            safe_label = str(ancestry).replace(" ", "_")
            res_anc = _run(expr[idx], meta.loc[idx], label=safe_label)
            if not res_anc.empty:
                all_results.append(res_anc)
                levels = sorted(meta.loc[idx, args.condition_col].astype(str).unique())
                volcano_plot(res_anc, safe_label, gse_id, condition_levels=tuple(levels))

    if not all_results:
        log.error("No results produced.")
        return

    combined = pd.concat(all_results, ignore_index=True)

    # Save all results
    out_all = os.path.join(TABLE_DIR, f"{gse_id}_DEGs_all_groups.csv")
    combined.to_csv(out_all, index=False)
    log.info(f"Full results → {out_all}")

    # Save significant only
    sig = combined[
        (combined.padj < FDR_THRESHOLD) &
        (combined.log2FoldChange.abs() > FC_THRESHOLD)
    ].sort_values(["label", "padj"])
    out_sig = os.path.join(TABLE_DIR, f"{gse_id}_DEGs_significant.csv")
    sig.to_csv(out_sig, index=False)
    log.info(f"Significant DEGs → {out_sig}  ({len(sig)} rows)")

    # Summary
    summary = (
        combined
        .assign(sig=lambda d: (d.padj < FDR_THRESHOLD) & (d.log2FoldChange.abs() > FC_THRESHOLD))
        .groupby("label")["sig"].sum()
        .reset_index()
        .rename(columns={"sig": "n_sig_DEGs"})
    )
    log.info(f"\n{summary.to_string(index=False)}")
    summary.to_csv(os.path.join(TABLE_DIR, f"{gse_id}_DEG_summary.csv"), index=False)
    log.info("Done.")


if __name__ == "__main__":
    main()
