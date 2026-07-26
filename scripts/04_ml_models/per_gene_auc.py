"""
Step 6: Per-gene diagnostic AUC for each ancestry's final biomarker panel.

For each panel gene, trains a single-feature logistic regression and computes
cross-validated AUROC. Shows which individual genes drive the most predictive signal.

Output:
  results/tables/per_gene_auc.csv
  results/figures/per_gene_auc.png
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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
        "label":  "African American",
        "expr":   "GENE_FORECAST_processed.csv",
        "meta":   "GENE_FORECAST_metadata.csv",
        "cond":   "hypertension",
        "color":  "#4e79a7",
        "evidence": "FDR-significant",
    },
    "Chinese": {
        "label":  "Chinese",
        "expr":   "GSE236442_processed.csv",
        "meta":   "GSE236442_metadata.csv",
        "cond":   "hypertension",
        "color":  "#e15759",
        "evidence": "FDR-significant",
    },
    "European": {
        "label":  "European",
        "expr":   "GSE74144_processed.csv",
        "meta":   "GSE74144_metadata.csv",
        "cond":   "hypertension_bin",
        "color":  "#59a14f",
        "evidence": "nominal (exploratory)",
    },
    "Caucasian": {
        "label":  "Caucasian",
        "expr":   "GSE75360_processed.csv",
        "meta":   "GSE75360_metadata.csv",
        "cond":   "hypertension_status",
        "color":  "#f28e2b",
        "evidence": "nominal (exploratory)",
    },
}


def build_symbol_to_id_maps():
    """Build reverse maps: gene_symbol → ensembl_id and gene_symbol → ILMN_probe."""
    sym2ensg, sym2ilmn = {}, {}

    # Ensembl → symbol (from DEG table)
    deg_path = os.path.join(TABLE_DIR, "GSE164196_DEGs_AA_vs_CA_unfiltered.csv")
    if os.path.exists(deg_path):
        df = pd.read_csv(deg_path)[["ensembl_gene_id", "external_gene_name"]].dropna()
        df = df[df["external_gene_name"].str.strip() != ""]
        for eid, sym in zip(df["ensembl_gene_id"], df["external_gene_name"]):
            sym2ensg.setdefault(sym, str(eid))
            sym2ensg.setdefault(sym, str(eid).split(".")[0])

    # ILMN probe → symbol (reverse from probe map)
    ann_path = os.path.join(BASE, "data", "raw", "GSE75360", "GPL10558_annotation.txt")
    if os.path.exists(ann_path):
        with open(ann_path) as f:
            lines = f.readlines()
        start = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
        end   = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
        from io import StringIO
        ann = pd.read_csv(StringIO("".join(lines[start:end])), sep="\t", low_memory=False)
        ann = ann[["ID", "Gene symbol"]].dropna()
        ann = ann[ann["Gene symbol"].str.strip() != ""]
        ann["Gene symbol"] = ann["Gene symbol"].str.split(";").str[0].str.strip()
        for probe, sym in zip(ann["ID"].astype(str), ann["Gene symbol"]):
            sym2ilmn.setdefault(sym, probe)

    return sym2ensg, sym2ilmn


def load_expr_y(cfg, sym2ensg, sym2ilmn):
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
    expr   = expr[~expr.index.duplicated(keep="first")]

    # Build a symbol→row lookup for non-symbol-indexed matrices
    idx0 = str(expr.index[0])
    sym_lookup = {}
    if idx0.startswith("ENSG"):
        # reverse: symbol → ensembl row
        for sym, eid in sym2ensg.items():
            if eid in expr.index:
                sym_lookup[sym] = eid
            # also try without version
            eid_base = eid.split(".")[0]
            if eid_base in expr.index:
                sym_lookup[sym] = eid_base
    elif idx0.startswith("ILMN"):
        for sym, probe in sym2ilmn.items():
            if probe in expr.index:
                sym_lookup[sym] = probe

    return expr, y, sym_lookup


def gene_auroc(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Cross-validated AUROC for a single gene as feature."""
    n_splits = max(2, min(5, int(np.bincount(y).min())))
    pipe = Pipeline([
        ("sc",  StandardScaler()),
        ("lr",  LogisticRegression(max_iter=1000, random_state=42)),
    ])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    try:
        probs = cross_val_predict(pipe, x.reshape(-1, 1), y,
                                  cv=skf, method="predict_proba")[:, 1]
        score = roc_auc_score(y, probs)
    except Exception:
        score = 0.5
    # mirror below 0.5 (direction doesn't matter for AUROC)
    return max(score, 1 - score)


def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    sym2ensg, sym2ilmn = build_symbol_to_id_maps()
    log.info(f"Reverse maps: symbol→ENSG={len(sym2ensg)}  symbol→ILMN={len(sym2ilmn)}")

    # Load final panel
    panel_path = os.path.join(TABLE_DIR, "final_biomarker_panel.csv")
    panel_df   = pd.read_csv(panel_path)

    rows = []
    for ancestry_key, cfg in ANCESTRY_CONFIGS.items():
        label  = cfg["label"]
        genes  = panel_df[panel_df["ancestry"] == label]["gene"].tolist()
        if not genes:
            log.warning(f"  No panel genes for {label}")
            continue

        log.info(f"\n{label}  ({len(genes)} panel genes)")
        try:
            expr, y, sym_lookup = load_expr_y(cfg, sym2ensg, sym2ilmn)
        except Exception as e:
            log.error(f"  Load failed: {e}")
            continue

        for gene in genes:
            # Try direct lookup first, then via ID mapping
            row_id = gene if gene in expr.index else sym_lookup.get(gene)
            if row_id is None:
                log.warning(f"  {gene} not found in expression matrix — skipping")
                continue
            x = expr.loc[row_id].values.astype(float)
            auroc = gene_auroc(x, y.values)
            log.info(f"  {gene:20s}  AUROC={auroc:.3f}")
            rows.append({
                "ancestry": label,
                "gene":     gene,
                "auroc":    round(auroc, 4),
                "n":        len(y),
                "evidence": cfg["evidence"],
                "color":    cfg["color"],
            })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(TABLE_DIR, "per_gene_auc.csv")
    df.to_csv(out_csv, index=False)
    log.info(f"\nTable → {out_csv}")

    # ── Figure ────────────────────────────────────────────────────────────────
    ancestries  = df["ancestry"].unique()
    n_anc       = len(ancestries)
    fig, axes   = plt.subplots(1, n_anc, figsize=(4.5 * n_anc, 6), sharey=False)
    if n_anc == 1:
        axes = [axes]

    for ax, anc in zip(axes, ancestries):
        sub   = df[df["ancestry"] == anc].sort_values("auroc", ascending=True)
        color = sub["color"].iloc[0]

        bars = ax.barh(sub["gene"], sub["auroc"],
                       color=color, alpha=0.80, edgecolor="white")
        ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.6)
        ax.set_xlim(0.4, 1.05)
        ax.set_xlabel("AUROC (single-gene, CV)", fontsize=9)
        ax.set_title(f"{anc}\n(n={sub['n'].iloc[0]})", fontsize=9)
        ax.grid(axis="x", alpha=0.25)

        for bar, val in zip(bars, sub["auroc"]):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=7.5)

        evidence = sub["evidence"].iloc[0]
        if "nominal" in evidence:
            ax.set_facecolor("#fff8f0")
            ax.text(0.98, 0.02, "exploratory\n(nominal DEGs)",
                    transform=ax.transAxes, ha="right", fontsize=7,
                    color="#cc5500", style="italic")

    fig.suptitle("Per-Gene Diagnostic AUROC — Final Biomarker Panels\n"
                 "(single-gene logistic regression, stratified K-fold CV)",
                 fontsize=10)
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "per_gene_auc.png")
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Figure → {out_fig}")

    # Print summary
    log.info(f"\n{'='*55}")
    log.info("TOP SINGLE-GENE BIOMARKERS PER ANCESTRY")
    log.info(f"{'='*55}")
    for anc in ancestries:
        sub = df[df["ancestry"] == anc].sort_values("auroc", ascending=False)
        log.info(f"\n  {anc}:")
        for _, r in sub.head(5).iterrows():
            log.info(f"    {r['gene']:20s}  AUROC={r['auroc']:.3f}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()
