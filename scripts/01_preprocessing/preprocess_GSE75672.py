"""
Preprocess GSE75672: Racial differences in gene expression in hypertensive women.

Cohort:
  - African American: 5 HTN + 6 normotensive (PBMC, Illumina HT-12 v4)
  - Caucasian:        5 HTN + 5 normotensive (PBMC, Illumina HT-12 v4)
  - HUVEC cell lines: ignored (not blood samples)

Outputs:
  data/metadata/GSE75672_metadata.csv
  data/processed/GSE75672_processed.csv   (genes x samples, log2 normalized)
"""

import os
import gzip
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR   = os.path.join(BASE, "data", "raw", "GSE75672")
META_DIR  = os.path.join(BASE, "data", "metadata")
PROC_DIR  = os.path.join(BASE, "data", "processed")
ANN_DIR   = os.path.join(BASE, "data", "raw", "GSE75360")  # reuse GPL10558 annotation
os.makedirs(META_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)

MATRIX_FILE = os.path.join(RAW_DIR, "GSE75672_mRNA_series_matrix.txt.gz")
ANN_FILE    = os.path.join(ANN_DIR, "GPL10558_annotation.txt")

# ── 1. Parse series matrix ────────────────────────────────────────────────────
print("Parsing series matrix ...")

meta_rows = []
expr_lines = []
in_table = False

with gzip.open(MATRIX_FILE, "rt") as f:
    for line in f:
        line = line.rstrip("\n")
        if line.startswith("!Sample_geo_accession"):
            sample_ids = line.split("\t")[1:]
            sample_ids = [s.strip('"') for s in sample_ids]
        elif line.startswith("!Sample_title"):
            titles = line.split("\t")[1:]
            titles = [s.strip('"') for s in titles]
        elif "hypertension status:" in line:
            htn_vals = line.split("\t")[1:]
            htn_vals = [s.strip('"').replace("hypertension status: ", "") for s in htn_vals]
        elif "race:" in line and "tissue:" not in line:
            race_vals = line.split("\t")[1:]
            race_vals = [s.strip('"').replace("race: ", "") for s in race_vals]
        elif "tissue:" in line:
            tissue_vals = line.split("\t")[1:]
            tissue_vals = [s.strip('"').replace("tissue: ", "") for s in tissue_vals]
        elif line == "!series_matrix_table_begin":
            in_table = True
        elif line == "!series_matrix_table_end":
            in_table = False
        elif in_table:
            expr_lines.append(line)

print(f"  Samples found: {len(sample_ids)}")

# ── 2. Build metadata (PBMC samples only, no HUVEC) ──────────────────────────
meta = pd.DataFrame({
    "sample_id": sample_ids,
    "title":     titles,
    "hypertension_status": htn_vals,
    "race":      race_vals,
    "tissue":    tissue_vals,
})

# Keep only PBMC samples (not HUVEC cell lines)
meta = meta[meta["tissue"] == "PBMC"].copy()
meta["hypertension"] = (meta["hypertension_status"] == "Hypertensive").astype(int)

print(f"\nPBMC samples: {len(meta)}")
print(meta.groupby(["race", "hypertension_status"]).size().to_string())

meta_path = os.path.join(META_DIR, "GSE75672_metadata.csv")
meta.to_csv(meta_path, index=False)
print(f"\nMetadata → {meta_path}")

# ── 3. Parse expression matrix ────────────────────────────────────────────────
print("\nParsing expression matrix ...")
expr_data = []
col_names = None

for line in expr_lines:
    parts = [p.strip('"') for p in line.split("\t")]  # strip quotes from all fields
    if col_names is None:
        col_names = parts  # "ID_REF", sample1, sample2, ...
        continue
    expr_data.append(parts)

expr_df = pd.DataFrame(expr_data, columns=col_names)
expr_df = expr_df.set_index("ID_REF")
expr_df = expr_df.apply(pd.to_numeric, errors="coerce")

# Keep only PBMC samples
pbmc_ids = meta["sample_id"].tolist()
expr_df = expr_df[[c for c in pbmc_ids if c in expr_df.columns]]
print(f"  Probes: {len(expr_df):,}  |  Samples: {len(expr_df.columns)}")

# ── 4. Log2 normalize (values are already log2 from Illumina pipeline) ────────
# Check if values look log2-scaled (median should be ~7-10 for Illumina arrays)
med = expr_df.median().median()
print(f"  Median expression value: {med:.2f}")
if med > 50:
    print("  Values appear linear — applying log2 transform")
    expr_df = np.log2(expr_df + 1)
else:
    print("  Values appear log2-scaled already — no transform needed")

# ── 5. Map probes to gene symbols via GPL10558 annotation ────────────────────
print("\nMapping probes to gene symbols ...")
ann = pd.read_csv(ANN_FILE, sep="\t", skiprows=28, low_memory=False)
probe_to_gene = ann.set_index("ID")["Gene symbol"].dropna().to_dict()

expr_df.index = expr_df.index.map(lambda x: probe_to_gene.get(str(x), ""))

# Remove unmapped probes
expr_df = expr_df[expr_df.index != ""]
expr_df = expr_df[expr_df.index.notna()]
expr_df.index.name = "gene"

# Collapse multi-mapped probes: keep highest-variance probe per gene
expr_df["_var"] = expr_df.var(axis=1)
expr_df = expr_df.sort_values("_var", ascending=False)
expr_df = expr_df[~expr_df.index.duplicated(keep="first")]
expr_df = expr_df.drop(columns="_var")

print(f"  Genes after mapping and deduplication: {len(expr_df):,}")

# ── 6. Filter low-expression genes ───────────────────────────────────────────
# Data is background-subtracted log2 — expressed probes cluster around 3-6,
# background probes are near 0 or negative. Keep genes with mean > 1.
keep = expr_df.mean(axis=1) > 1
expr_df = expr_df[keep]
print(f"  Genes after low-expression filter (mean > 1): {len(expr_df):,}")

# ── 7. Save ───────────────────────────────────────────────────────────────────
out_path = os.path.join(PROC_DIR, "GSE75672_processed.csv")
expr_df.to_csv(out_path)
print(f"\nProcessed expression matrix → {out_path}")
print(f"Shape: {expr_df.shape[0]:,} genes × {expr_df.shape[1]} samples")

# ── 8. Quick summary ─────────────────────────────────────────────────────────
print("\n" + "="*50)
print("GSE75672 PREPROCESSING SUMMARY")
print("="*50)
print(f"PBMC samples:  {len(meta)}")
for (race, htn), grp in meta.groupby(["race", "hypertension_status"]):
    print(f"  {race} {htn}: n={len(grp)}")
print(f"Genes:         {len(expr_df):,}")
print(f"Platform:      Illumina HumanHT-12 v4 (GPL10558)")
print("="*50)
