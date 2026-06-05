# Hypertension Biomarkers — Bias-Aware Bioinformatics Framework

Bias-aware machine-learning framework for identifying and experimentally validating ancestry-specific hypertension biomarkers across underrepresented populations (African American, Hispanic, Asian).

## Repository Structure

```
├── data/
│   ├── raw/            # GEO downloads (one folder per dataset)
│   ├── processed/      # normalized & batch-corrected matrices
│   └── metadata/       # sample metadata CSVs
├── scripts/
│   ├── 01_download/    # GEO data download (Python)
│   ├── 02_preprocessing/   # normalization, ComBat, PCA (R)
│   ├── 03_differential_expression/  # DESeq2 / edgeR, volcano plots (R)
│   ├── 04_ml_models/       # fairness-aware ML: RF, SVM, XGBoost, NN (Python)
│   ├── 05_mirna_integration/  # miRNA–mRNA regulatory networks (R/Python)
│   └── 06_validation/       # qPCR validation analysis (R)
├── results/
│   ├── figures/
│   └── tables/
├── notebooks/          # exploratory Jupyter / R notebooks
└── envs/               # conda environment files
    ├── r_env.yml
    └── python_env.yml
```

## Datasets

| GEO ID | Tissue | Platform | Samples | Race info | Notes |
|--------|--------|----------|---------|-----------|-------|
| GSE164196 | Cardiac left ventricle | RNA-seq | 29 | ✅ AA + CA | End-stage heart failure; hypertension as covariate |
| GSE75360  | PBMC | Microarray (Illumina HT-12 v4) | 21 | ✅ AA + Caucasian | HTN vs normotensive women; best race×HTN design |
| GSE74144  | White blood cells | Microarray (Agilent 44K) | 36 | — | HTN with/without LV remodeling |
| GSE71994  | PBMC | Microarray (Affymetrix Gene 1.0 ST) | 40 | — | Controlled vs uncontrolled HTN |
| GSE117261 | Lung | Microarray (Affymetrix Gene 1.0 ST) | 83 | — | Pulmonary arterial HTN (different disease — comparative only) |

**Dropped (not hypertension-related):** GSE303431 (scleroderma), GSE13015 (septicemia), GSE54083 (aneurysms), GSE97210 (atherosclerosis)

## Quickstart (Python-only pipeline)

### 1. Set up environment

```bash
conda env create -f envs/python_env.yml
conda activate hypertension_py
```

### 2. For each dataset — parse metadata, preprocess, DEGs, ML

```bash
# Step 1: Parse series matrix → metadata CSV
python scripts/01_download/parse_series_matrix.py \
  --matrix data/raw/<GSE_ID>/<GSE_ID>_series_matrix.txt

# Step 2: Preprocess (log2 + filter + PCA)
python scripts/02_preprocessing/preprocess.py \
  --gse <GSE_ID> --already_normalized \
  --condition_col hypertension --ancestry_col race

# Step 3: DEG analysis
python scripts/03_differential_expression/degs_pydeseq2.py \
  --gse <GSE_ID> --already_normalized \
  --condition_col hypertension --ancestry_col race

# Step 4: ML + SHAP + fairness audit
python scripts/04_ml_models/train_models.py \
  --gse <GSE_ID> --condition_col hypertension --ancestry_col race
```

Only move to the next dataset after PCA looks clean (no batch clusters remaining).

### GSE164196 — column names
`--condition_col hypertension  --ancestry_col race`

### GSE75360 — column names
`--condition_col hypertension_status  --ancestry_col race`

## Analysis Pipeline Overview

```
GEO Download → Normalize (PyDESeq2 VST) → Batch Correct (ComBat) → PCA QC
    → PyDESeq2 DEGs (ancestry-stratified) → Feature Selection
    → Fairness-Aware ML (RF / SVM / XGBoost / MLP)
    → SHAP Explanations + AI Fairness 360 Audit
    → miRNA–mRNA Network Integration
    → qPCR Validation (15–25 top biomarkers)
```

## Key Genes of Interest

AGT, NOS3, NR3C2, IL6, TNF-α; miRNAs: miR-21, miR-155, miR-126, miR-146a

## References

See research proposal for full citation list (DESeq2, ComBat/SVA, AI Fairness 360, FAIR principles).
