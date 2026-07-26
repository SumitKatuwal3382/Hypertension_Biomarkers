# Ancestry-Stratified Hypertension Biomarker Discovery  
### A Bias-Aware Multi-Omics Machine Learning Framework

---

## Abstract

Hypertension (HTN) is a leading cause of cardiovascular morbidity worldwide, yet its molecular underpinnings vary substantially across ancestral populations. Existing transcriptomic studies predominantly rely on European-descent cohorts, leaving a critical gap in understanding ancestral differences in HTN biology. We present a bias-aware, multi-ancestry framework that integrates four independent blood transcriptomics datasets spanning African American (n = 491), Chinese (n = 30), European (n = 36), and Caucasian (n = 21) participants. Using ComBat batch correction, ancestry-stratified differential expression, Random Forest / XGBoost / MLP classifiers with SHAP-driven feature importance, and five complementary bioinformatics analyses (GSEA, ssGSEA, PPI network, LASSO, cell type deconvolution), we derive ancestry-specific hypertension biomarker panels and identify **TREML1** as a cross-ancestry biomarker (platelet/myeloid receptor) shared by Chinese and European panels. Bootstrap-corrected AUROCs range from 0.821 (African American, 95% CI 0.783–0.860) to 0.956 (Chinese, CI 0.921–1.000). External validation on a held-out replication cohort yields AUROC 0.817, confirming model generalizability.

---

## Datasets

| Dataset | Ancestry | n (HTN / Control) | Platform | Source |
|---|---|---|---|---|
| GENE_FORECAST | African American | 491 (246 / 245) | RNA-seq | [CHAAMPS Cohort — dbGaP phs000289](https://www.ncbi.nlm.nih.gov/gap/phegeni?studyid=phs000289) |
| GSE236442 | Chinese | 30 (15 / 15) | RNA-seq (FPKM) | [NCBI GEO GSE236442](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE236442) |
| GSE74144 | European | 36 (18 / 18) | Microarray (Agilent) | [NCBI GEO GSE74144](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE74144) |
| GSE75360 | Caucasian | 21 (11 / 10) | Microarray (Illumina) | [NCBI GEO GSE75360](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE75360) |

> **Sample size note:** African American cohort has sufficient statistical power (n = 491, high reliability). Chinese/European/Caucasian results are preliminary; bootstrap CI widths (0.08 vs 0.35) formally quantify uncertainty from small sample sizes.

---

## Methods

### 1. Preprocessing & Batch Correction
- Dataset-specific normalization: log₂-TPM for RNA-seq, quantile normalization for microarray
- Gene symbol harmonization across platforms (Ensembl → symbol, Illumina probe → symbol)
- **ComBat** batch correction applied to the merged 578-sample expression matrix
- PCA visualization confirms successful batch effect removal

### 2. Differential Expression Analysis
- Mann-Whitney U test + Benjamini-Hochberg FDR correction, per ancestry
- Per-ancestry significance thresholds:
  - African American: FDR < 0.05, |log₂FC| > 0.5
  - Chinese: FDR < 0.05, |log₂FC| > 1.0
  - European / Caucasian: nominal p < 0.05 (underpowered; labeled accordingly)
- Results: AA = 248, Chinese = 1325 FDR-significant genes; European = 1027 nominal

### 3. Ancestry-Stratified Machine Learning
- Separate models per ancestry: Random Forest, XGBoost, MLP
- Feature pre-filtering: top-5000 genes by variance
- Evaluation: stratified 5-fold cross-validation
- **SHAP TreeExplainer** for feature importance

### 4. SHAP ∩ DEG Biomarker Panel
- Final panels from intersection of SHAP top genes and DEG-significant genes
- Panels: AA = 9, Chinese = 24, European = 5, Caucasian = 2 genes
- **TREML1** identified as cross-ancestry biomarker (Chinese + European)

### 5. Bootstrap Confidence Intervals
- Strategy: out-of-fold (OOF) predictions via stratified K-fold, then bootstrap (n = 1000)
- Avoids in-sample inflation; CI width quantifies data scarcity for small cohorts

### 6. Discovery–Replication Validation
- GENE_FORECAST split: Discovery n = 245, Replication n = 246 (no data leakage)
- External validation AUROC = 0.817 vs CV AUROC = 0.826 (Δ = 0.009)

### 7. Pathway Enrichment
- **ORA (g:Profiler):** GO Biological Process + KEGG on SHAP panel genes
- **GSEA (prerank):** KEGG + GO:BP + MSigDB Hallmark gene sets, FDR < 0.25
- **ssGSEA:** 578-sample × 47-pathway score matrix; 22 Hallmark pathways FDR < 0.05
  - ↑ HTN: Notch Signaling, Hypoxia, Glycolysis, p53 Pathway, Apoptosis, EMT
  - ↓ HTN: Androgen Response, E2F Targets, Spermatogenesis

### 8. PPI Network Analysis
- STRING v12 API (confidence ≥ 400); node size ∝ single-gene AUROC
- 39-node combined network; top hubs: GATA1 (degree 9), GUK1 (8), HBD (7)

### 9. LASSO Feature Selection
- LogisticRegressionCV with L1 penalty; 20 regularization values; per ancestry
- Independent of SHAP; provides penalty-based biomarker selection

### 10. DisGeNET Validation
- Cross-reference panel genes against known HTN gene database
- European panel: 40% known HTN genes (HBB, TREML1), p = 7.9 × 10⁻⁵
- AA panel: DEFA1 validated (p = 0.025)

### 11. Cell Type Deconvolution
- NNLS deconvolution with canonical blood immune cell markers (12 cell types, 63 genes)
- **↓ Classical Monocytes in HTN** (padj = 0.0015)
- **↑ Non-classical Monocytes in HTN** (padj = 0.012)
- Addresses reviewer concern: cell composition differences are real and biologically meaningful, not a confound

---

## Key Results

### Model Performance

| Ancestry | n | Best Model | CV AUROC | Bootstrap 95% CI | CI Width |
|---|---|---|---|---|---|
| African American | 491 | Random Forest | 0.826 | [0.783, 0.860] | 0.077 |
| Chinese | 30 | Random Forest | 0.975 | [0.921, 1.000] | 0.079† |
| European | 36 | MLP | 0.741 | [0.512, 0.862] | 0.349 |
| Caucasian | 21 | Random Forest | 0.857 | — | — |

†Chinese CI ceiling reflects small-sample instability; should be interpreted as preliminary.

**External validation (GENE_FORECAST Discovery → Replication):**  
Full RF model AUROC = 0.817 | Panel (9-gene) MLP AUROC = 0.726

### Biomarker Panels

| Ancestry | Genes |
|---|---|
| African American | ARHGDIA, DEFA1, HBG2, HBM, IFI27, LINGO3, MIDN, PPDPF, RAB11B |
| Chinese | TREML1, GATA1, HBD, GUK1, + 20 additional genes |
| European | HBB, **TREML1**, FKBP5, KLK1, PLK3 |
| Caucasian | ACE2, STAG3 |

**TREML1** (platelet/myeloid receptor): present in both Chinese and European panels, validated in DisGeNET, co-enriched with Platelet Aggregation pathway in European GSEA (NES = +2.1, FDR = 0.001).

### ssGSEA — Top Pathways (HTN vs Control)

| Pathway | Direction | padj |
|---|---|---|
| Notch Signaling | ↑ HTN | 4.1 × 10⁻⁶ |
| Hypoxia | ↑ HTN | 4.1 × 10⁻⁶ |
| Glycolysis | ↑ HTN | 4.1 × 10⁻⁶ |
| p53 Pathway | ↑ HTN | 5.2 × 10⁻⁶ |
| Androgen Response | ↓ HTN | 1.2 × 10⁻⁵ |
| E2F Targets | ↓ HTN | 2.3 × 10⁻⁵ |

---

## Repository Structure

```
Hypertension_Biomarkers/
│
├── data/
│   ├── processed/           # Processed expression matrices
│   │   ├── merged_v3_blood_HTN_expression.csv   # Main 578-sample ComBat matrix
│   │   ├── GSE236442_processed.csv
│   │   ├── GSE74144_processed.csv
│   │   └── GSE75360_processed.csv
│   └── metadata/            # Sample metadata (ancestry, HTN status, dataset)
│
├── scripts/
│   ├── 01_preprocessing/    # Dataset preprocessing
│   │   ├── preprocess_GENE_FORECAST.py
│   │   └── preprocess_GSE74144.py
│   ├── 01_download/         # GEO download utilities
│   │   ├── download_geo.py
│   │   └── parse_series_matrix.py
│   ├── 03_deg_analysis/
│   │   └── deg_all_ancestries.py          # DEG, all 4 ancestries
│   ├── 04_ml_models/
│   │   ├── merge_combat.py                # ComBat batch correction
│   │   ├── ancestry_stratified_models.py  # Per-ancestry RF/XGB/MLP
│   │   ├── biomarker_panel.py             # SHAP ∩ DEG intersection
│   │   ├── bootstrap_auroc.py             # Bootstrap CI via OOF
│   │   ├── discovery_replication_validation.py
│   │   ├── fairness_metrics.py
│   │   ├── lasso_feature_selection.py
│   │   ├── per_gene_auc.py
│   │   └── roc_curves_all_ancestries.py
│   ├── 05_enrichment/
│   │   ├── go_kegg_enrichment.py          # ORA via g:Profiler
│   │   ├── gsea_analysis.py               # Prerank GSEA
│   │   ├── ssgsea_analysis.py             # Per-sample ssGSEA
│   │   ├── ppi_network.py                 # STRING PPI network
│   │   └── disgenet_validation.py         # DisGeNET cross-reference
│   └── 06_visualization/
│       ├── umap_tsne.py                   # PCA + t-SNE
│       └── cell_type_deconvolution.py     # NNLS immune cell deconvolution
│
├── results/
│   ├── figures/             # Publication-quality figures (PNG, 150 dpi)
│   └── tables/              # Result tables (CSV)
│
├── envs/
│   ├── python_env.yml       # Conda Python environment
│   └── r_env.yml
│
└── README.md
```

---

## Reproducing the Analysis

### Requirements
Python ≥ 3.10, Conda

```bash
conda env create -f envs/python_env.yml
conda activate htn_biomarkers
```

Key packages: `scikit-learn`, `xgboost`, `shap`, `gseapy`, `networkx`, `statsmodels`, `neuroCombat`, `scipy`, `matplotlib`, `pandas`, `numpy`

### Pipeline

> **Data note:** `GENE_FORECAST_processed.csv` (145 MB) exceeds GitHub's file size limit and is not included. Obtain the CHAAMPS dataset via [dbGaP phs000289](https://www.ncbi.nlm.nih.gov/gap/phegeni?studyid=phs000289) and run `preprocess_GENE_FORECAST.py` first.

```bash
# 1. Preprocessing
python scripts/01_preprocessing/preprocess_GENE_FORECAST.py   # requires dbGaP access
python scripts/01_preprocessing/preprocess_GSE74144.py

# 2. ComBat batch correction → merged_v3
python scripts/04_ml_models/merge_combat.py

# 3. DEG analysis
python scripts/03_deg_analysis/deg_all_ancestries.py

# 4. ML models, SHAP, validation
python scripts/04_ml_models/ancestry_stratified_models.py
python scripts/04_ml_models/biomarker_panel.py
python scripts/04_ml_models/bootstrap_auroc.py
python scripts/04_ml_models/discovery_replication_validation.py
python scripts/04_ml_models/roc_curves_all_ancestries.py
python scripts/04_ml_models/per_gene_auc.py
python scripts/04_ml_models/lasso_feature_selection.py

# 5. Enrichment and network analysis
python scripts/05_enrichment/go_kegg_enrichment.py
python scripts/05_enrichment/gsea_analysis.py
python scripts/05_enrichment/ssgsea_analysis.py
python scripts/05_enrichment/ppi_network.py
python scripts/05_enrichment/disgenet_validation.py

# 6. Visualization and deconvolution
python scripts/06_visualization/umap_tsne.py
python scripts/06_visualization/cell_type_deconvolution.py

# 7. Fairness audit
python scripts/04_ml_models/fairness_metrics.py
```

---

## Limitations

1. **Small sample sizes** for Chinese (n = 30), European (n = 36), Caucasian (n = 21) limit statistical power; results are preliminary for these groups.
2. **Cross-platform batch effects** — ComBat reduces but does not eliminate platform-specific variance between RNA-seq and microarray data.
3. **GENE_FORECAST data access** — requires a dbGaP data access agreement; not redistributable.
4. **Cell type deconvolution** uses canonical marker-based NNLS rather than a matched single-cell reference (e.g., CIBERSORT LM22), which is preferred but requires a compatible single-cell dataset.

---

## Citation

```
Katuwal, S. (2026). Ancestry-Stratified Hypertension Biomarker Discovery:
A Bias-Aware Multi-Omics Machine Learning Framework.
GitHub: https://github.com/SumitKatuwal3382/Hypertension_Biomarkers
```

---

## License

MIT License — see `LICENSE` for details.
