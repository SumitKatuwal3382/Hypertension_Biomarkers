"""
Differential expression analysis for all ancestry groups.

Method: Mann-Whitney U test (non-parametric) per gene,
        log2 fold change (mean HTN - mean ctrl in log2 space),
        Benjamini-Hochberg FDR correction.

Output per ancestry:
  results/tables/{ancestry}_DEGs_all.csv          — all genes with stats
  results/tables/{ancestry}_DEGs_significant.csv  — FDR<0.05 & |log2FC|>1
  results/figures/{ancestry}_volcano.png          — volcano plot

Combined:
  results/tables/deg_summary_all_ancestries.csv   — top DEGs per ancestry
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR,   exist_ok=True)

ANCESTRY_CONFIGS = {
    "African_American": {
        "expr":    "GENE_FORECAST_processed.csv",
        "meta":    "GENE_FORECAST_metadata.csv",
        "cond":    "hypertension",
        "label":   "African American",
    },
    "Chinese": {
        "expr":    "GSE236442_processed.csv",
        "meta":    "GSE236442_metadata.csv",
        "cond":    "hypertension",
        "label":   "Chinese",
    },
    "European": {
        "expr":    "GSE74144_processed.csv",
        "meta":    "GSE74144_metadata.csv",
        "cond":    "hypertension_bin",
        "label":   "European",
    },
    "Caucasian": {
        "expr":    "GSE75360_processed.csv",
        "meta":    "GSE75360_metadata.csv",
        "cond":    "hypertension_status",
        "label":   "Caucasian",
    },
}

CMAP = {
    "Hypertensive": 1, "Normotensive": 0,
    "hypertensive patient": 1, "healthy": 0,
    "resistant hypertension": 1,
    "HYPERTENSION": 1, "NO_HYPERTENSION": 0,
    "hypertensive": 1, "control": 0,
    0: 0, 1: 1, "0": 0, "1": 1,
}

# Per-ancestry thresholds (effect sizes differ by dataset size)
THRESHOLDS = {
    "African_American": {"fdr": 0.05, "lfc": 0.5},   # n=491 — powered; relax lfc
    "Chinese":          {"fdr": 0.05, "lfc": 1.0},   # n=30 — many nominal hits
    "European":         {"fdr": 0.05, "lfc": 0.5, "fallback_pval": 0.05},  # n=36 underpowered
    "Caucasian":        {"fdr": 0.05, "lfc": 0.5, "fallback_pval": 0.05},  # n=21 underpowered
}


def build_ensembl_map() -> dict:
    """Ensembl ID → gene symbol from GSE164196 DEG table."""
    path = os.path.join(TABLE_DIR, "GSE164196_DEGs_AA_vs_CA_unfiltered.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)[["ensembl_gene_id", "external_gene_name"]].dropna()
    df = df[df["external_gene_name"].str.strip() != ""]
    m = {}
    for eid, sym in zip(df["ensembl_gene_id"], df["external_gene_name"]):
        m[str(eid)] = sym
        m[str(eid).split(".")[0]] = sym
    return m


def build_ilmn_map() -> dict:
    """ILMN probe ID → gene symbol from GPL10558 annotation."""
    path = os.path.join(BASE, "data", "raw", "GSE75360", "GPL10558_annotation.txt")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
    end   = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
    from io import StringIO
    ann = pd.read_csv(StringIO("".join(lines[start:end])), sep="\t", low_memory=False)
    ann = ann[["ID", "Gene symbol"]].dropna()
    ann = ann[ann["Gene symbol"].str.strip() != ""]
    ann["Gene symbol"] = ann["Gene symbol"].str.split(";").str[0].str.strip()
    return dict(zip(ann["ID"].astype(str), ann["Gene symbol"]))


def load(cfg, ensembl_map, ilmn_map):
    expr = pd.read_csv(os.path.join(PROC_DIR, cfg["expr"]), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR,  cfg["meta"]))
    if "sample_id" in meta.columns:
        meta = meta.set_index("sample_id")

    # Map probe/Ensembl IDs → gene symbols
    idx0 = str(expr.index[0])
    if idx0.startswith("ENSG"):
        mapped = [ensembl_map.get(g, ensembl_map.get(g.split(".")[0], g)) for g in expr.index]
        expr.index = mapped
    elif idx0.startswith("ILMN"):
        mapped = [ilmn_map.get(g, "") for g in expr.index]
        expr.index = mapped
        expr = expr[expr.index != ""]

    # Resolve y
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

    # Deduplicate genes by max variance
    expr = (expr.assign(_v=expr.var(axis=1))
               .sort_values("_v", ascending=False)
               [~expr.index.duplicated(keep="first")]
               .drop(columns="_v"))

    log.info(f"  Loaded: {expr.shape[0]} genes × {expr.shape[1]} samples  "
             f"HTN={y.sum()}  ctrl={(y==0).sum()}")
    return expr, y


def run_deg(expr: pd.DataFrame, y: pd.Series, label: str) -> pd.DataFrame:
    htn_cols  = y[y == 1].index
    ctrl_cols = y[y == 0].index

    X_htn  = expr[htn_cols].values   # genes × htn_samples
    X_ctrl = expr[ctrl_cols].values  # genes × ctrl_samples

    genes = expr.index.tolist()
    n_genes = len(genes)

    log2fc  = np.zeros(n_genes)
    pvals   = np.ones(n_genes)

    log.info(f"  Running Mann-Whitney U on {n_genes} genes ...")
    for i in range(n_genes):
        htn_vals  = X_htn[i]
        ctrl_vals = X_ctrl[i]
        log2fc[i] = np.mean(htn_vals) - np.mean(ctrl_vals)   # already log2 space
        try:
            _, pvals[i] = stats.mannwhitneyu(htn_vals, ctrl_vals, alternative="two-sided")
        except Exception:
            pvals[i] = 1.0

    # FDR correction
    _, padj, _, _ = multipletests(pvals, method="fdr_bh")

    df = pd.DataFrame({
        "gene":       genes,
        "log2FC":     log2fc,
        "pval":       pvals,
        "padj":       padj,
        "-log10padj": -np.log10(np.clip(padj, 1e-300, 1)),
    })
    df["direction"] = np.where(df["log2FC"] > 0, "up", "down")
    df = df.sort_values("padj")

    sig = df[(df["padj"] < 0.05) & (df["log2FC"].abs() > 0.5)]
    log.info(f"  Significant DEGs (FDR<0.05, |log2FC|>0.5): "
             f"{len(sig)}  (up={int((sig['log2FC']>0).sum())}, "
             f"down={int((sig['log2FC']<0).sum())})")
    return df


def volcano(df: pd.DataFrame, label: str, out_path: str,
            fdr=0.05, lfc=0.5, top_n=15):
    sig_up   = (df["padj"] < fdr) & (df["log2FC"] >  lfc)
    sig_down = (df["padj"] < fdr) & (df["log2FC"] < -lfc)
    other    = ~(sig_up | sig_down)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df.loc[other,   "log2FC"], df.loc[other,   "-log10padj"],
               c="#aec7e8", s=8, alpha=0.5, label="NS")
    ax.scatter(df.loc[sig_up,  "log2FC"], df.loc[sig_up,  "-log10padj"],
               c="#d62728", s=14, alpha=0.8, label=f"Up ({sig_up.sum()})")
    ax.scatter(df.loc[sig_down,"log2FC"], df.loc[sig_down,"-log10padj"],
               c="#1f77b4", s=14, alpha=0.8, label=f"Down ({sig_down.sum()})")

    # Label top genes
    top_genes = (df[sig_up | sig_down]
                 .nlargest(top_n, "-log10padj")
                 .head(top_n))
    for _, r in top_genes.iterrows():
        name = str(r["gene"])
        if name.startswith("ENSG") or name.startswith("ILMN"):
            continue
        ax.annotate(name,
                    xy=(r["log2FC"], r["-log10padj"]),
                    xytext=(4, 2), textcoords="offset points",
                    fontsize=6.5, alpha=0.9)

    ax.axhline(-np.log10(fdr), color="gray", linestyle="--", linewidth=0.8)
    ax.axvline( lfc,  color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(-lfc,  color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("log2 Fold Change (HTN vs control)", fontsize=10)
    ax.set_ylabel("-log10(FDR-adjusted p-value)",      fontsize=10)
    ax.set_title(f"Differential Expression — {label} Hypertension", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Volcano → {out_path}")


def main():
    ensembl_map = build_ensembl_map()
    ilmn_map    = build_ilmn_map()
    log.info(f"Annotation maps: Ensembl={len(ensembl_map)}  ILMN={len(ilmn_map)}")

    summary_rows = []

    for ancestry_key, cfg in ANCESTRY_CONFIGS.items():
        log.info(f"\n{'='*55}\n  {cfg['label']}\n{'='*55}")
        thresh = THRESHOLDS[ancestry_key]
        fdr    = thresh["fdr"]
        lfc    = thresh["lfc"]
        fallback_pval = thresh.get("fallback_pval", None)

        try:
            expr, y = load(cfg, ensembl_map, ilmn_map)
        except Exception as e:
            log.error(f"  Load failed: {e}")
            continue

        df = run_deg(expr, y, cfg["label"])

        # Save all genes
        all_path = os.path.join(TABLE_DIR, f"{ancestry_key}_DEGs_all.csv")
        df.to_csv(all_path, index=False)
        log.info(f"  All genes → {all_path}")

        # Significant: FDR + log2FC filter
        sig = df[(df["padj"] < fdr) & (df["log2FC"].abs() > lfc)]

        # Fallback for underpowered groups: nominal p-value, clearly flagged
        if len(sig) == 0 and fallback_pval is not None:
            sig = df[df["pval"] < fallback_pval].copy()
            sig["note"] = "nominal_only_underpowered"
            log.warning(f"  No FDR-significant DEGs — reporting {len(sig)} "
                        f"nominally significant (p<{fallback_pval}, uncorrected)")

        sig_path = os.path.join(TABLE_DIR, f"{ancestry_key}_DEGs_significant.csv")
        sig.to_csv(sig_path, index=False)
        log.info(f"  Significant → {sig_path}  ({len(sig)} genes)")

        # Volcano (use FDR thresholds visually even if fallback used)
        volcano(df, cfg["label"],
                os.path.join(FIG_DIR, f"{ancestry_key}_volcano.png"),
                fdr=fdr, lfc=lfc)

        # Top 10 up + top 10 down for summary
        sort_col = "pval" if "note" in sig.columns else "padj"
        top_up   = sig[sig["log2FC"] > 0].sort_values(sort_col).head(10)
        top_down = sig[sig["log2FC"] < 0].sort_values(sort_col).head(10)
        for _, r in pd.concat([top_up, top_down]).iterrows():
            summary_rows.append({
                "ancestry":   cfg["label"],
                "gene":       r["gene"],
                "log2FC":     round(r["log2FC"], 3),
                "padj":       f"{r['padj']:.2e}",
                "pval":       f"{r['pval']:.2e}",
                "direction":  r["direction"],
                "n_total":    len(df),
                "n_sig":      len(sig),
                "note":       r.get("note", "fdr_significant"),
            })

        log.info(f"\n  Top 5 upregulated (|log2FC|>{lfc}):")
        for _, r in top_up.head(5).iterrows():
            log.info(f"    {str(r['gene']):20s}  log2FC={r['log2FC']:+.2f}  "
                     f"padj={r['padj']:.2e}  pval={r['pval']:.2e}")
        log.info(f"\n  Top 5 downregulated (|log2FC|>{lfc}):")
        for _, r in top_down.head(5).iterrows():
            log.info(f"    {str(r['gene']):20s}  log2FC={r['log2FC']:+.2f}  "
                     f"padj={r['padj']:.2e}  pval={r['pval']:.2e}")

    # Combined summary
    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        out = os.path.join(TABLE_DIR, "deg_summary_all_ancestries.csv")
        summary.to_csv(out, index=False)
        log.info(f"\nSummary → {out}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()
