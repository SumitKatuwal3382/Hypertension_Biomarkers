# Ancestry-Stratified Hypertension Biomarker Discovery
### A Bias-Aware Multi-Omics Machine Learning Framework

> **4 ancestry groups · 578 blood samples · 11 analysis methods · TREML1 cross-ancestry biomarker**

---

## Key Figures

### Sample Structure After Batch Correction

<table>
<tr>
<td><img src="results/figures/tsne_by_ancestry.png" width="420"/><br><sub>t-SNE colored by ancestry (ComBat-corrected)</sub></td>
<td><img src="results/figures/tsne_by_condition.png" width="420"/><br><sub>t-SNE colored by HTN status</sub></td>
</tr>
</table>

---

### Model Performance

<table>
<tr>
<td><img src="results/figures/roc_all_ancestries_best.png" width="420"/><br><sub>ROC curves — all ancestries (mean ± SD, 5-fold CV)</sub></td>
<td><img src="results/figures/bootstrap_auroc_ci.png" width="420"/><br><sub>Bootstrap 95% confidence intervals per ancestry</sub></td>
</tr>
<tr>
<td><img src="results/figures/discovery_replication_ROC.png" width="420"/><br><sub>Discovery → Replication external validation (AUROC 0.817)</sub></td>
<td><img src="results/figures/ancestry_stratified_AUROC.png" width="420"/><br><sub>Per-ancestry model comparison (RF / XGBoost / MLP)</sub></td>
</tr>
</table>

---

### Biomarker Panels

<table>
<tr>
<td><img src="results/figures/biomarker_heatmap.png" width="420"/><br><sub>Log₂FC heatmap — all panel genes across 4 ancestries</sub></td>
<td><img src="results/figures/biomarker_venn.png" width="420"/><br><sub>Venn diagram — cross-ancestry panel overlap (TREML1 shared)</sub></td>
</tr>
</table>

---

### Pathway Analysis

<table>
<tr>
<td><img src="results/figures/ssgsea_boxplots.png" width="420"/><br><sub>ssGSEA — top differential Hallmark pathways (HTN vs control)</sub></td>
<td><img src="results/figures/gsea_comparison_heatmap.png" width="420"/><br><sub>GSEA NES heatmap — cross-ancestry pathway comparison</sub></td>
</tr>
</table>

---

### PPI Network & Feature Selection

<table>
<tr>
<td><img src="results/figures/ppi_combined.png" width="420"/><br><sub>Protein–Protein Interaction network (39 nodes, 49 edges)<br>Node size = single-gene AUROC · Color = ancestry</sub></td>
<td><img src="results/figures/lasso_coefficients.png" width="420"/><br><sub>LASSO L1 selected genes per ancestry (|coefficient| ranked)</sub></td>
</tr>
</table>

---

### Cell Type Deconvolution & Validation

<table>
<tr>
<td><img src="results/figures/cell_type_htn_boxplot.png" width="420"/><br><sub>Immune cell proportions: HTN vs control<br>Classical Monocytes ↓ (padj = 0.0015 **)</sub></td>
<td><img src="results/figures/disgenet_overlap_bar.png" width="420"/><br><sub>DisGeNET validation — % panel genes known HTN genes<br>European: 40% overlap (p = 7.9×10⁻⁵)</sub></td>
</tr>
</table>

---

## Abstract

Hypertension (HTN) is a leading cause of cardiovascular morbidity worldwide, yet its molecular underpinnings vary substantially across ancestral populations. Existing transcriptomic studies predominantly rely on European-descent cohorts, leaving a critical gap in understanding ancestral differences in HTN biology. We present a bias-aware, multi-ancestry framework that integrates four independent blood transcriptomics datasets spanning African American (n = 491), Chinese (n = 30), European (n = 36), and Caucasian (n = 21) participants. Using ComBat batch correction, ancestry-stratified differential expression, Random Forest / XGBoost / MLP classifiers with SHAP-driven feature importance, and five complementary bioinformatics analyses (GSEA, ssGSEA, PPI network, LASSO, cell type deconvolution), we derive ancestry-specific hypertension biomarker panels and identify **TREML1** as a cross-ancestry biomarker shared by Chinese and European panels. Bootstrap-corrected AUROCs range from 0.821 (African American, 95% CI 0.783–0.860) to 0.956 (Chinese). External validation on a held-out replication cohort yields AUROC 0.817.

---

## Datasets

| Dataset | Ancestry | n (HTN / Control) | Platform | Source |
|---|---|---|---|---|
| GENE_FORECAST | African American | 491 (246 / 245) | RNA-seq | [CHAAMPS — dbGaP phs000289](https://www.ncbi.nlm.nih.gov/gap/phegeni?studyid=phs000289) |
| GSE236442 | Chinese | 30 (15 / 15) | RNA-seq (FPKM) | [NCBI GEO GSE236442](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE236442) |
| GSE74144 | European | 36 (18 / 18) | Microarray (Agilent) | [NCBI GEO GSE74144](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE74144) |
| GSE75360 | Caucasian | 21 (11 / 10) | Microarray (Illumina) | [NCBI GEO GSE75360](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE75360) |

---

## Key Results

### Model Performance (Bootstrap 95% CI)

| Ancestry | n | Best Model | CV AUROC | 95% CI | CI Width |
|---|---|---|---|---|---|
| African American | 491 | Random Forest | 0.826 | [0.783, 0.860] | 0.077 |
| Chinese | 30 | Random Forest | 0.975 | [0.921, 1.000] | 0.079 † |
| European | 36 | MLP | 0.741 | [0.512, 0.862] | 0.349 |
| Caucasian | 21 | Random Forest | 0.857 | — | — |

† Chinese CI ceiling reflects small-sample instability; interpret as preliminary.  
**External validation:** Discovery → Replication AUROC = **0.817** (Δ = 0.009 vs CV)

### Biomarker Panels (SHAP ∩ DEG)

| Ancestry | Genes |
|---|---|
| African American | ARHGDIA, DEFA1, HBG2, HBM, IFI27, LINGO3, MIDN, PPDPF, RAB11B |
| Chinese | TREML1, GATA1, HBD, GUK1 + 20 others |
| European | HBB, **TREML1**, FKBP5, KLK1, PLK3 |
| Caucasian | ACE2, STAG3 |

**TREML1** (platelet/myeloid receptor) — shared by Chinese and European panels, validated in DisGeNET, co-enriched with Platelet Aggregation in European GSEA (NES = +2.1).

### ssGSEA — Top Hallmark Pathways (HTN vs Control, FDR < 0.05)

| Pathway | Direction | padj |
|---|---|---|
| Notch Signaling | ↑ HTN | 4.1 × 10⁻⁶ |
| Hypoxia | ↑ HTN | 4.1 × 10⁻⁶ |
| Glycolysis | ↑ HTN | 4.1 × 10⁻⁶ |
| p53 Pathway | ↑ HTN | 5.2 × 10⁻⁶ |
| Androgen Response | ↓ HTN | 1.2 × 10⁻⁵ |
| E2F Targets | ↓ HTN | 2.3 × 10⁻⁵ |

### Cell Type Deconvolution

| Cell Type | Direction | padj |
|---|---|---|
| Classical Monocytes | ↓ in HTN | 0.0015 ** |
| Non-classical Monocytes | ↑ in HTN | 0.012 * |

Monocyte polarization (classical → non-classical) is consistent with chronic low-grade inflammation in HTN and was not confounded by cell type composition differences.

---

## Methods

| Step | Method | Tool |
|---|---|---|
| Batch correction | ComBat | neuroCombat |
| Differential expression | Mann-Whitney U + BH FDR | scipy / statsmodels |
| ML classification | Random Forest, XGBoost, MLP | scikit-learn, xgboost |
| Feature importance | SHAP TreeExplainer | shap |
| Feature selection | LASSO (L1 logistic, CV) | scikit-learn |
| Bootstrap CI | OOF predictions + bootstrap (n=1000) | scikit-learn |
| ORA enrichment | g:Profiler (GO + KEGG) | gprofiler-official |
| GSEA | Prerank (KEGG + GO:BP + Hallmark) | gseapy |
| ssGSEA | Per-sample Hallmark scores | gseapy |
| PPI network | STRING v12 API | networkx |
| DisGeNET | Gene-disease association lookup | REST API |
| Cell type deconvolution | NNLS (12 immune cell types) | scipy.optimize |
| Dimensionality reduction | PCA + t-SNE | scikit-learn |
| Fairness audit | SPD / AUROC disparity | custom |

---

## Repository Structure

```
scripts/
  01_preprocessing/      dataset-specific normalization
  01_download/           GEO download utilities
  03_deg_analysis/       ancestry-stratified DEG
  04_ml_models/          ML, SHAP, LASSO, bootstrap, validation
  05_enrichment/         GSEA, ssGSEA, ORA, PPI, DisGeNET
  06_visualization/      t-SNE/PCA, cell type deconvolution

results/
  figures/               55 publication-quality figures (PNG 150 dpi)
  tables/                30 result tables (CSV)

data/
  processed/             ComBat-corrected expression matrices
  metadata/              sample metadata (ancestry, HTN status)

envs/
  python_env.yml         conda environment
```

---

## Reproducing the Analysis

```bash
conda env create -f envs/python_env.yml
conda activate htn_biomarkers

# 1. Preprocessing → ComBat
python scripts/01_preprocessing/preprocess_GENE_FORECAST.py  # requires dbGaP access
python scripts/04_ml_models/merge_combat.py

# 2. DEG + ML + biomarker panel
python scripts/03_deg_analysis/deg_all_ancestries.py
python scripts/04_ml_models/ancestry_stratified_models.py
python scripts/04_ml_models/biomarker_panel.py
python scripts/04_ml_models/bootstrap_auroc.py
python scripts/04_ml_models/discovery_replication_validation.py

# 3. Enrichment + network
python scripts/05_enrichment/gsea_analysis.py
python scripts/05_enrichment/ssgsea_analysis.py
python scripts/05_enrichment/ppi_network.py
python scripts/05_enrichment/disgenet_validation.py

# 4. Visualization + deconvolution
python scripts/06_visualization/umap_tsne.py
python scripts/06_visualization/cell_type_deconvolution.py
```

> **Note:** `GENE_FORECAST_processed.csv` (145 MB) is excluded from git. Obtain raw data via [dbGaP phs000289](https://www.ncbi.nlm.nih.gov/gap/phegeni?studyid=phs000289) and run the preprocessing script to generate it.

---

## Citation

```
Katuwal, S. (2026). Ancestry-Stratified Hypertension Biomarker Discovery:
A Bias-Aware Multi-Omics Machine Learning Framework.
GitHub: https://github.com/SumitKatuwal3382/Hypertension_Biomarkers
```

---

## License

MIT License
