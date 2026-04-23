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

| GEO ID | Description |
|--------|-------------|
| GSE164196 | Start here — largest / cleanest |
| GSE303431 | |
| GSE13015  | |
| GSE54083  | |
| GSE97210  | |
| GSE117261 | |

## Quickstart

### 1. Set up environments

```bash
# R environment (DESeq2, edgeR, ComBat, GEOquery)
conda env create -f envs/r_env.yml
conda activate hypertension_r

# Python environment (ML, SHAP, AI Fairness 360)
conda env create -f envs/python_env.yml
conda activate hypertension_py
```

### 2. Download GSE164196 (start with one dataset)

```bash
conda activate hypertension_py
python scripts/01_download/download_geo.py --gse GSE164196
```

Check `data/raw/GSE164196/` and `data/metadata/GSE164196_metadata.csv`. Confirm sample count matches the paper.

### 3. Preprocess (normalize + batch-correct + PCA)

```bash
conda activate hypertension_r
Rscript scripts/02_preprocessing/01_preprocess_single_dataset.R GSE164196
```

Outputs: `data/processed/GSE164196_counts_normalized.csv` + PCA plots in `results/figures/`.

### 4. Differential expression

```bash
Rscript scripts/03_differential_expression/01_deseq2_degs.R GSE164196
```

Outputs: per-ancestry DEG tables in `results/tables/` + volcano plots in `results/figures/`.

### 5. Repeat for remaining datasets one at a time

Only move to the next dataset after the PCA looks clean (no batch clusters remaining).

## Analysis Pipeline Overview

```
GEO Download → Normalize (VST/DESeq2) → Batch Correct (ComBat/SVA) → PCA QC
    → DESeq2 DEGs (ancestry-stratified) → Feature Selection
    → Fairness-Aware ML (RF / SVM / XGBoost / NN)
    → SHAP Explanations + AI Fairness 360 Audit
    → miRNA–mRNA Network Integration
    → qPCR Validation (15–25 top biomarkers)
```

## Key Genes of Interest

AGT, NOS3, NR3C2, IL6, TNF-α; miRNAs: miR-21, miR-155, miR-126, miR-146a

## References

See research proposal for full citation list (DESeq2, ComBat/SVA, AI Fairness 360, FAIR principles).
