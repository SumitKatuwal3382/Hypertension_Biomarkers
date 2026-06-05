"""
Preprocessing pipeline for Hypertension Biomarkers project.

Two modes:
  --already_normalized  Data is already normalized (e.g. FPKM/Cufflinks output).
                        Skips PyDESeq2. Applies log2(x+1) + gene filtering + PCA.
  (default)             Raw integer counts expected. Runs PyDESeq2 VST + optional ComBat.

Steps:
  1. Load expression matrix from data/raw/<GSE_ID>/
  2. Filter low-expression genes
  3. Normalize (PyDESeq2 VST) OR log2-transform if already normalized
  4. Batch-correct with ComBat (optional, if --batch_col provided)
  5. PCA QC plots saved to results/figures/
  6. Save processed matrix to data/processed/

Usage:
    # Already-normalized data (e.g. GSE164196 Cufflinks output):
    python preprocess.py --gse GSE164196 --already_normalized

    # Raw count data (needs PyDESeq2):
    python preprocess.py --gse GSE164196 --condition_col condition

    # With batch correction:
    python preprocess.py --gse GSE164196 --condition_col condition --batch_col batch
"""

import argparse
import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(BASE, "data", "raw")
META_DIR = os.path.join(BASE, "data", "metadata")
PROC_DIR = os.path.join(BASE, "data", "processed")
FIG_DIR = os.path.join(BASE, "results", "figures")

# File name patterns tried in order when searching data/raw/<GSE_ID>/
EXPR_PATTERNS = (
    "_expr_normalized.csv",
    "_counts.csv",
    "_matrix.csv",
    "_expression.csv",
)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_expression(gse_id: str) -> pd.DataFrame:
    gse_dir = os.path.join(RAW_DIR, gse_id)
    if not os.path.isdir(gse_dir):
        raise FileNotFoundError(
            f"{gse_dir} not found. Run scripts/01_download/ scripts first."
        )
    for fname in sorted(os.listdir(gse_dir)):
        for pattern in EXPR_PATTERNS:
            if fname.endswith(pattern):
                path = os.path.join(gse_dir, fname)
                log.info(f"Loading expression from {fname}")
                return pd.read_csv(path, index_col=0)

    try:
        import GEOparse
        gse = GEOparse.get_GEO(geo=gse_id, destdir=gse_dir, silent=True)
        pivot = gse.pivot_samples("VALUE")
        log.info(f"Loaded GEOparse VALUE pivot: {pivot.shape}")
        return pivot
    except Exception as e:
        raise RuntimeError(
            f"No expression file found in {gse_dir}.\n"
            f"Expected a file ending in one of: {EXPR_PATTERNS}\nError: {e}"
        )


def load_metadata(gse_id: str) -> pd.DataFrame:
    path = os.path.join(META_DIR, f"{gse_id}_metadata.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Metadata not found: {path}")
    return pd.read_csv(path, index_col="sample_id")


# ---------------------------------------------------------------------------
# Processing steps
# ---------------------------------------------------------------------------

def filter_genes(expr: pd.DataFrame, already_normalized: bool) -> pd.DataFrame:
    """
    Remove very low / unexpressed genes.
    - Normalized data: keep genes with mean expression >= 1 in >=3 samples
    - Raw counts:      keep genes with count >= 10 in >=3 samples
    """
    if already_normalized:
        max_val = expr.values.max()
        # For data already in log2 space (max < 25), use a low threshold
        threshold = 0.5 if max_val < 25 else 1.0
        mask = (expr >= threshold).sum(axis=1) >= 3
    else:
        mask = (expr >= 10).sum(axis=1) >= 3
    kept = expr.loc[mask]
    log.info(f"Gene filtering: {expr.shape[0]:,} → {kept.shape[0]:,} genes kept")
    return kept


def log2_transform(expr: pd.DataFrame) -> pd.DataFrame:
    """
    log2(x + 1) transform for already-normalized data.
    Auto-skipped if data appears to already be in log2 space (max < 25).
    """
    max_val = expr.values.max()
    if max_val < 25:
        log.info(
            f"Values appear already log2-transformed (max={max_val:.2f}) — skipping log2 step."
        )
        return expr
    log.info(f"Applying log2(x + 1) transform (max raw value = {max_val:.1f}) ...")
    return np.log2(expr + 1)


def normalize_pydeseq2(counts: pd.DataFrame, metadata: pd.DataFrame, condition_col: str) -> pd.DataFrame:
    """
    PyDESeq2 size-factor normalization + VST.
    Requires raw integer counts.
    Returns VST matrix (genes x samples).
    """
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.default_inference import DefaultInference
    except ImportError:
        raise ImportError(
            "pydeseq2 not installed.\n"
            "Run: conda activate hypertension_py  OR  pip install pydeseq2\n"
            "Or use --already_normalized if data is pre-normalized."
        )

    counts_T = counts.T.astype(int)
    shared = counts_T.index.intersection(metadata.index)
    if len(shared) == 0:
        raise ValueError("No shared sample IDs between count matrix and metadata.")
    counts_T = counts_T.loc[shared]
    meta_aligned = metadata.loc[shared].copy()

    if condition_col not in meta_aligned.columns:
        log.warning(f"'{condition_col}' not in metadata — using first column.")
        condition_col = meta_aligned.columns[0]

    le = LabelEncoder()
    meta_aligned[condition_col] = le.fit_transform(
        meta_aligned[condition_col].astype(str)
    ).astype("category")

    log.info("Running PyDESeq2 size-factor normalization + VST ...")
    inference = DefaultInference(n_cpus=4)
    dds = DeseqDataSet(
        counts=counts_T,
        metadata=meta_aligned[[condition_col]],
        design_factors=condition_col,
        inference=inference,
    )
    dds.fit_size_factors()
    dds.fit_dispersion_trend()
    dds.vst(use_design=False)

    vst_matrix = dds.layers["vst_counts"]
    vst_df = pd.DataFrame(
        vst_matrix.T,
        index=counts_T.columns,
        columns=counts_T.index,
    )
    log.info(f"VST matrix: {vst_df.shape} (genes x samples)")
    return vst_df


def batch_correct(expr: pd.DataFrame, metadata: pd.DataFrame, batch_col: str) -> pd.DataFrame:
    if batch_col not in metadata.columns:
        log.warning(f"Batch column '{batch_col}' not in metadata — skipping.")
        return expr
    shared = expr.columns.intersection(metadata.index)
    batches = metadata.loc[shared, batch_col].values
    if len(set(batches)) < 2:
        log.info("Only one batch — skipping ComBat.")
        return expr
    try:
        from combat.pycombat import pycombat
        log.info(f"Running ComBat ({len(set(batches))} batches) ...")
        corrected = pycombat(expr[shared], batches)
        log.info("ComBat complete.")
        return corrected
    except ImportError:
        log.warning("combat-seq not installed — skipping batch correction.")
        return expr


# ---------------------------------------------------------------------------
# PCA plots
# ---------------------------------------------------------------------------

def plot_pca(expr: pd.DataFrame, metadata: pd.DataFrame,
             gse_id: str, label: str, color_col: str):
    os.makedirs(FIG_DIR, exist_ok=True)

    shared = expr.columns.intersection(metadata.index)
    mat = expr[shared].T.values  # samples x genes

    pca = PCA(n_components=min(10, mat.shape[0], mat.shape[1]))
    coords = pca.fit_transform(mat)
    var = pca.explained_variance_ratio_ * 100

    groups = (
        metadata.loc[shared, color_col].astype(str)
        if color_col in metadata.columns
        else pd.Series(["unknown"] * len(shared), index=shared)
    )
    unique_groups = sorted(groups.unique())
    palette = plt.cm.tab10.colors
    color_map = {g: palette[i % 10] for i, g in enumerate(unique_groups)}
    colors = [color_map[g] for g in groups]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c=colors, s=70, alpha=0.85,
        edgecolors="white", linewidths=0.6,
    )
    for i, sid in enumerate(shared):
        ax.annotate(
            metadata.loc[sid, "title"] if "title" in metadata.columns else sid,
            (coords[i, 0], coords[i, 1]),
            fontsize=5, alpha=0.6,
        )
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=11)
    ax.set_title(f"{gse_id} — PCA coloured by {color_col} ({label})", fontsize=11)

    handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=color_map[g], markersize=9, label=g)
        for g in unique_groups
    ]
    ax.legend(handles=handles, title=color_col,
              bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"{gse_id}_PCA_{label}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"PCA plot saved → {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess a GEO dataset (normalization + PCA QC)."
    )
    parser.add_argument("--gse", required=True, help="GEO accession, e.g. GSE164196")
    parser.add_argument(
        "--already_normalized", action="store_true",
        help="Skip PyDESeq2; data is pre-normalized (e.g. Cufflinks FPKM). "
             "Applies log2(x+1) + gene filter instead."
    )
    parser.add_argument("--condition_col", default="hypertension",
                        help="Metadata column for condition (default: hypertension)")
    parser.add_argument("--ancestry_col", default="race",
                        help="Metadata column for ancestry/race (default: race)")
    parser.add_argument("--batch_col", default=None,
                        help="Metadata column for batch correction (optional)")
    args = parser.parse_args()

    gse_id = args.gse
    log.info(f"=== Preprocessing {gse_id} ===")

    # Load
    expr = load_expression(gse_id)
    metadata = load_metadata(gse_id)
    log.info(f"Expression matrix: {expr.shape[0]:,} genes × {expr.shape[1]} samples")
    log.info(f"Metadata: {len(metadata)} samples, columns: {list(metadata.columns)}")

    # Align samples
    shared = expr.columns.intersection(metadata.index)
    if len(shared) == 0:
        raise ValueError("No shared sample IDs between expression matrix and metadata.")
    log.info(f"Shared samples: {len(shared)}")
    expr = expr[shared]

    # Filter
    expr = filter_genes(expr, already_normalized=args.already_normalized)

    # Normalize
    if args.already_normalized:
        log.info("Pre-normalized data detected — skipping PyDESeq2.")
        processed = log2_transform(expr)
    else:
        processed = normalize_pydeseq2(expr, metadata, condition_col=args.condition_col)

    # PCA — coloured by race
    if args.ancestry_col in metadata.columns:
        plot_pca(processed, metadata, gse_id,
                 label=f"by_{args.ancestry_col}", color_col=args.ancestry_col)

    # PCA — coloured by hypertension
    if args.condition_col in metadata.columns:
        plot_pca(processed, metadata, gse_id,
                 label=f"by_{args.condition_col}", color_col=args.condition_col)

    # Batch correction
    if args.batch_col:
        processed = batch_correct(processed, metadata, batch_col=args.batch_col)
        plot_pca(processed, metadata, gse_id,
                 label="post_batch", color_col=args.ancestry_col)

    # Save
    os.makedirs(PROC_DIR, exist_ok=True)
    out_path = os.path.join(PROC_DIR, f"{gse_id}_processed.csv")
    processed.to_csv(out_path)
    log.info(f"Processed matrix saved → {out_path}")
    log.info(f"Shape: {processed.shape[0]:,} genes × {processed.shape[1]} samples")
    log.info("Done. Check PCA plots in results/figures/ before running DEG analysis.")


if __name__ == "__main__":
    main()
