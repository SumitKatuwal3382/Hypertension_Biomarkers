"""
Merge multiple blood-based hypertension datasets and apply ComBat batch correction.

Datasets merged:
  GSE236442    — Chinese blood RNA-seq              (10 healthy, 20 HTN)
  GSE75360     — AA/Caucasian PBMC microarray       (11 normotensive, 10 HTN)
  GENE_FORECAST — African American whole blood RNA-seq (110 normotensive, 381 HTN)
  GSE74144     — European WBC Agilent microarray    (8 controls, 28 HTN)

Steps:
  1. Map all datasets to gene symbols
  2. Find shared genes across all three
  3. Concatenate into a single matrix
  4. Apply ComBat with dataset-of-origin as batch variable
  5. Save merged expression + metadata to data/processed/

Output:
  data/processed/merged_v3_blood_HTN_expression.csv
  data/metadata/merged_v3_blood_HTN_metadata.csv

Usage:
    python merge_combat.py
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
RAW_DIR   = os.path.join(BASE, "data", "raw")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

MERGED_EXPR = os.path.join(PROC_DIR, "merged_v3_blood_HTN_expression.csv")
MERGED_META = os.path.join(META_DIR,  "merged_v3_blood_HTN_metadata.csv")


# ---------------------------------------------------------------------------
# Annotation helpers (shared with cross_dataset_validation.py)
# ---------------------------------------------------------------------------

def build_ensembl_map() -> dict:
    path = os.path.join(TABLE_DIR, "GSE164196_DEGs_AA_vs_CA_unfiltered.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)[["ensembl_gene_id", "external_gene_name"]].dropna()
    df = df[df["external_gene_name"].str.strip() != ""]
    mapping = {}
    for eid, sym in zip(df["ensembl_gene_id"], df["external_gene_name"]):
        mapping[str(eid)] = sym
        mapping[str(eid).split(".")[0]] = sym   # strip version
    return mapping


def build_probe_map() -> dict:
    path = os.path.join(RAW_DIR, "GSE75360", "GPL10558_annotation.txt")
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


def map_to_symbols(expr: pd.DataFrame, ensembl_map: dict, probe_map: dict) -> pd.DataFrame:
    idx = expr.index.astype(str)
    if idx[0].startswith("ENSG"):
        mapped = [ensembl_map.get(g, "") for g in idx]
    elif idx[0].startswith("ILMN"):
        mapped = [probe_map.get(g, "") for g in idx]
    else:
        mapped = list(idx)
    expr = expr.copy()
    expr.index = mapped
    expr = expr[expr.index != ""]
    expr = expr.assign(_var=expr.var(axis=1)).sort_values("_var", ascending=False)
    expr = expr[~expr.index.duplicated(keep="first")].drop(columns="_var")
    return expr


# ---------------------------------------------------------------------------
# PCA helper for QC plots
# ---------------------------------------------------------------------------

def pca_plot(expr: pd.DataFrame, meta: pd.DataFrame, color_col: str,
             title: str, out_path: str):
    shared = expr.columns.intersection(meta.index)
    mat = expr[shared].T.values
    n_comp = min(10, mat.shape[0], mat.shape[1])
    coords = PCA(n_components=n_comp).fit_transform(mat)
    var = PCA(n_components=n_comp).fit(mat).explained_variance_ratio_ * 100

    groups = meta.loc[shared, color_col].astype(str) if color_col in meta.columns \
             else pd.Series(["unknown"] * len(shared), index=shared)
    palette = plt.cm.tab10.colors
    unique_g = sorted(groups.unique())
    cmap = {g: palette[i % 10] for i, g in enumerate(unique_g)}
    colors = [cmap[g] for g in groups]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=70, alpha=0.85,
               edgecolors="white", linewidths=0.5)
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=11)
    ax.set_title(title, fontsize=11)
    handles = [plt.Line2D([0],[0], marker="o", color="w",
                           markerfacecolor=cmap[g], markersize=9, label=g)
               for g in unique_g]
    ax.legend(handles=handles, title=color_col,
              bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"PCA saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(META_DIR,  exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    ensembl_map = build_ensembl_map()
    probe_map   = build_probe_map()
    log.info(f"Ensembl map: {len(ensembl_map)} entries  |  Probe map: {len(probe_map)} entries")

    # ── Load + map ──────────────────────────────────────────────────────────
    # (cond_col, anc_col) — condition and ancestry column names per dataset
    datasets = {
        "GSE236442":     ("hypertension",        "ancestry"),
        "GSE75360":      ("hypertension_status",  "race"),
        "GENE_FORECAST": ("hypertension",         "ancestry"),
        "GSE74144":      ("hypertension",         "ancestry"),
    }

    exprs = {}
    metas = {}

    CMAP = {"Hypertensive": 1, "Normotensive": 0,
            "hypertensive patient": 1, "healthy": 0,
            "resistant hypertension": 1,
            "HYPERTENSION": 1, "NO_HYPERTENSION": 0,
            "hypertensive": 1, "control": 0,
            0: 0, 1: 1, "0": 0, "1": 1}

    for gse, (cond_col, anc_col) in datasets.items():
        log.info(f"\nLoading {gse} ...")
        expr = pd.read_csv(os.path.join(PROC_DIR, f"{gse}_processed.csv"), index_col=0)
        meta = pd.read_csv(os.path.join(META_DIR,  f"{gse}_metadata.csv"),  index_col="sample_id")

        expr = map_to_symbols(expr, ensembl_map, probe_map)
        log.info(f"  {gse}: {expr.shape[0]} genes × {expr.shape[1]} samples after mapping")

        # Standardise condition → binary 0/1
        meta["hypertension_bin"] = (
            meta[cond_col].map(CMAP).fillna(
                meta[cond_col].astype(str).map(
                    lambda v: 1 if "hypert" in v.lower()
                    else (0 if "norm" in v.lower() or "health" in v.lower() else np.nan)
                )
            )
        ).astype(float)

        # Standardise ancestry column
        meta["ancestry"] = meta[anc_col].astype(str) if anc_col in meta.columns else "Unknown"
        meta["dataset"]  = gse

        exprs[gse] = expr
        metas[gse] = meta[["hypertension_bin", "ancestry", "dataset"]]

    # ── Shared genes across ALL datasets ────────────────────────────────────
    shared = sorted(set.intersection(*[set(exprs[d].index) for d in datasets]))
    log.info(f"\nShared gene symbols across {len(datasets)} datasets: {len(shared)}")

    # ── Concatenate ─────────────────────────────────────────────────────────
    all_samples = []
    for gse in datasets:
        samp = exprs[gse].columns.intersection(metas[gse].index)
        all_samples.extend(samp.tolist())

    combined = pd.concat(
        [exprs[gse].loc[shared, exprs[gse].columns.intersection(metas[gse].index)]
         for gse in datasets],
        axis=1
    )
    meta_combined = pd.concat([metas[gse] for gse in datasets])
    meta_combined = meta_combined.loc[combined.columns]

    log.info(f"Combined matrix (pre-ComBat): {combined.shape}")
    log.info(f"  hypertension_bin: 0={int((meta_combined.hypertension_bin==0).sum())}  "
             f"1={int((meta_combined.hypertension_bin==1).sum())}")
    log.info(f"  ancestry: {meta_combined.ancestry.value_counts().to_dict()}")
    log.info(f"  dataset:  {meta_combined.dataset.value_counts().to_dict()}")

    # QC PCA before ComBat
    pca_plot(combined, meta_combined, "dataset",
             "Merged blood HTN — PCA by dataset (pre-ComBat)",
             os.path.join(FIG_DIR, "merged_PCA_pre_combat_dataset.png"))
    pca_plot(combined, meta_combined, "hypertension_bin",
             "Merged blood HTN — PCA by condition (pre-ComBat)",
             os.path.join(FIG_DIR, "merged_PCA_pre_combat_condition.png"))

    # ── ComBat ──────────────────────────────────────────────────────────────
    log.info("\nApplying ComBat (batch = dataset) ...")
    try:
        from neuroCombat import neuroCombat

        # neuroCombat API: dat=(genes×samples), covars=DataFrame(samples×cols), batch_col=str
        covars_df = pd.DataFrame({
            "dataset": meta_combined["dataset"].values,
        }, index=meta_combined.index)

        corrected_vals = neuroCombat(
            dat=combined,          # genes × samples (DataFrame OK)
            covars=covars_df,
            batch_col="dataset",
        )["data"]

        corrected = pd.DataFrame(corrected_vals,
                                 index=combined.index,
                                 columns=combined.columns)
        log.info("ComBat correction complete.")

    except Exception as e:
        log.warning(f"ComBat failed: {e} — saving uncorrected matrix.")
        corrected = combined

    # QC PCA after ComBat
    pca_plot(corrected, meta_combined, "dataset",
             "Merged blood HTN — PCA by dataset (post-ComBat)",
             os.path.join(FIG_DIR, "merged_PCA_post_combat_dataset.png"))
    pca_plot(corrected, meta_combined, "hypertension_bin",
             "Merged blood HTN — PCA by condition (post-ComBat)",
             os.path.join(FIG_DIR, "merged_PCA_post_combat_condition.png"))
    pca_plot(corrected, meta_combined, "ancestry",
             "Merged blood HTN — PCA by ancestry (post-ComBat)",
             os.path.join(FIG_DIR, "merged_PCA_post_combat_ancestry.png"))

    # ── Save ────────────────────────────────────────────────────────────────
    corrected.to_csv(MERGED_EXPR)
    log.info(f"Merged expression → {MERGED_EXPR}  shape: {corrected.shape}")

    meta_combined.reset_index().rename(columns={"index": "sample_id"}).to_csv(MERGED_META, index=False)
    log.info(f"Merged metadata  → {MERGED_META}")
    # Copy for train_models.py naming convention
    import shutil
    proc_copy = os.path.join(PROC_DIR, "merged_v3_blood_HTN_processed.csv")
    shutil.copy(MERGED_EXPR, proc_copy)
    log.info(f"Processed copy  → {proc_copy}")

    log.info("\nDone. Run train_models.py with --gse merged_v3_blood_HTN next.")


if __name__ == "__main__":
    main()
