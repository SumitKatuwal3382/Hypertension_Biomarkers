"""
Preprocess GENE-FORECAST dataset (African American whole blood RNA-seq).

Source: FigShare doi:10.6084/m9.figshare.26359405.v1
Samples: 491 African American women
         381 HYPERTENSION / 110 NO_HYPERTENSION
Platform: Illumina HiSeq RNA-seq (RSEM, TMM-normalized counts)

Steps:
  1. Load .rda expression + phenotype files
  2. Filter to protein-coding genes
  3. Log2(x+1) normalize
  4. Save processed expression + metadata

Output:
  data/processed/GENE_FORECAST_processed.csv
  data/metadata/GENE_FORECAST_metadata.csv

Usage:
    python preprocess_GENE_FORECAST.py
"""

import os
import logging
import numpy as np
import pandas as pd
import pyreadr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE     = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR  = os.path.join(BASE, "data", "raw", "GENE_FORECAST")
PROC_DIR = os.path.join(BASE, "data", "processed")
META_DIR = os.path.join(BASE, "data", "metadata")
FIG_DIR  = os.path.join(BASE, "results", "figures")


def main():
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,  exist_ok=True)

    # ── Load expression ──────────────────────────────────────────────────────
    log.info("Loading mrna_data.rda ...")
    expr_raw = pyreadr.read_r(os.path.join(RAW_DIR, "mrna_data.rda"))["g1"]
    log.info(f"Raw shape: {expr_raw.shape}")

    # ── Load phenotype ───────────────────────────────────────────────────────
    log.info("Loading phenotype_data.rda ...")
    pheno = pyreadr.read_r(os.path.join(RAW_DIR, "phenotype_data.rda"))["p1"]
    log.info(f"Phenotype shape: {pheno.shape}")
    log.info(f"HTN counts:\n{pheno['Hypertension_Status'].value_counts().to_string()}")

    # ── Extract sample columns ───────────────────────────────────────────────
    sample_cols = [c for c in expr_raw.columns if c.startswith("ID")]
    log.info(f"Sample columns: {len(sample_cols)}")

    # Keep only samples in phenotype
    valid = [s for s in sample_cols if s in pheno["ID"].values]
    log.info(f"Samples with phenotype: {len(valid)}")

    # ── Gene annotation ──────────────────────────────────────────────────────
    # Use hgnc.id (gene symbol) as index; filter to protein-coding
    ann_cols = ["ensembl.id.version", "hgnc.id", "gene.biotype"]
    ann = expr_raw[ann_cols].copy()

    protein_mask = ann["gene.biotype"] == "protein_coding"
    log.info(f"Protein-coding genes: {protein_mask.sum()} / {len(ann)}")

    expr = expr_raw.loc[protein_mask, valid].copy()
    symbols = ann.loc[protein_mask, "hgnc.id"].values
    expr.index = symbols

    # Remove empty / duplicate gene symbols (keep highest-variance)
    expr = expr[expr.index.astype(str) != ""]
    expr = expr[expr.index.notna()]
    expr = (expr.assign(_var=expr.var(axis=1))
               .sort_values("_var", ascending=False)
               [~expr.index.duplicated(keep="first")]
               .drop(columns="_var"))
    log.info(f"After dedup: {expr.shape[0]} genes × {expr.shape[1]} samples")

    # ── Normalize: log2(x+1) ─────────────────────────────────────────────────
    log.info("Applying log2(x+1) normalization ...")
    expr_log = np.log2(expr.astype(float) + 1)

    # ── QC plot: expression distribution ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    sample_medians = expr_log.median(axis=0)
    ax.hist(sample_medians, bins=40, color="#4e79a7", edgecolor="white")
    ax.set_xlabel("Median log2(x+1) expression per sample")
    ax.set_ylabel("Number of samples")
    ax.set_title("GENE-FORECAST — Sample expression distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "GENE_FORECAST_expr_distribution.png"), dpi=150)
    plt.close()

    # ── Build metadata ───────────────────────────────────────────────────────
    pheno_idx = pheno.set_index("ID").loc[valid]
    meta = pd.DataFrame({
        "sample_id":        valid,
        "hypertension":     (pheno_idx["Hypertension_Status"] == "HYPERTENSION").astype(int).values,
        "hypertension_label": pheno_idx["Hypertension_Status"].values,
        "age":              pheno_idx["Age"].values,
        "ancestry":         "African American",
        "sex":              pheno_idx["Sex"].values,
        "group":            pheno_idx["Group"].values,   # DISCOVERY / REPLICATION
        "dataset":          "GENE_FORECAST",
    })

    log.info(f"\nMetadata summary:")
    log.info(f"  HTN=1: {meta['hypertension'].sum()}  HTN=0: {(meta['hypertension']==0).sum()}")
    log.info(f"  Group: {meta['group'].value_counts().to_dict()}")

    # ── Save ─────────────────────────────────────────────────────────────────
    out_expr = os.path.join(PROC_DIR, "GENE_FORECAST_processed.csv")
    out_meta = os.path.join(META_DIR, "GENE_FORECAST_metadata.csv")

    expr_log.to_csv(out_expr)
    meta.to_csv(out_meta, index=False)

    log.info(f"\nExpression → {out_expr}  shape: {expr_log.shape}")
    log.info(f"Metadata   → {out_meta}  shape: {meta.shape}")
    log.info("Done.")


if __name__ == "__main__":
    main()
