# Hypertension Biomarker Discovery in African Americans
### A Blood Transcriptomics Machine Learning Framework

> **491 samples · GENE_FORECAST cohort · AUROC 0.826 · External validation 0.817**

---

## Key Figures

### Sample Structure

<table>
<tr>
<td><img src="results/figures/pca_by_condition.png" width="420"/><br><sub>PCA — HTN vs Control (n = 491)</sub></td>
<td><img src="results/figures/tsne_by_condition.png" width="420"/><br><sub>t-SNE — HTN vs Control (n = 491)</sub></td>
</tr>
</table>

---

### Model Performance

<table>
<tr>
<td><img src="results/figures/roc_per_ancestry_African_American.png" width="420"/><br><sub>ROC curve — 5-fold CV (mean ± SD)</sub></td>
<td><img src="results/figures/bootstrap_auroc_ci.png" width="420"/><br><sub>Bootstrap 95% CI — AUROC 0.821 [0.783, 0.860]</sub></td>
</tr>
<tr>
<td><img src="results/figures/discovery_replication_ROC.png" width="420"/><br><sub>Discovery → Replication external validation (AUROC 0.817)</sub></td>
<td><img src="results/figures/African_American_SHAP.png" width="420"/><br><sub>SHAP feature importance — top biomarker genes</sub></td>
</tr>
</table>

---

### Biomarker Panel

<table>
<tr>
<td><img src="results/figures/African_American_volcano.png" width="420"/><br><sub>Volcano plot — DEGs (248 FDR-significant genes)</sub></td>
<td><img src="results/figures/per_gene_auc.png" width="420"/><br><sub>Single-gene AUROC — top panel genes</sub></td>
</tr>
<tr>
<td><img src="results/figures/biomarker_heatmap.png" width="420"/><br><sub>Log₂FC heatmap — final 9-gene panel</sub></td>
<td><img src="results/figures/lasso_coefficients.png" width="420"/><br><sub>LASSO L1 selected genes (ranked by |coefficient|)</sub></td>
</tr>
</table>

---

### Pathway Analysis

<table>
<tr>
<td><img src="results/figures/gsea_African_American_dotplot.png" width="420"/><br><sub>GSEA — enriched pathways (KEGG + GO + Hallmark)</sub></td>
<td><img src="results/figures/ssgsea_boxplots.png" width="420"/><br><sub>ssGSEA — top differential Hallmark pathways</sub></td>
</tr>
<tr>
<td><img src="results/figures/enrichment_African_American_dotplot.png" width="420"/><br><sub>ORA (g:Profiler) — GO/KEGG enrichment</sub></td>
<td><img src="results/figures/ssgsea_heatmap.png" width="420"/><br><sub>ssGSEA pathway × sample heatmap (491 samples)</sub></td>
</tr>
</table>

---

### Network & Validation

<table>
<tr>
<td><img src="results/figures/ppi_African_American.png" width="420"/><br><sub>PPI network — STRING v12 (panel gene interactions)</sub></td>
<td><img src="results/figures/disgenet_overlap_bar.png" width="420"/><br><sub>DisGeNET validation — known HTN gene overlap</sub></td>
</tr>
</table>

---

### Cell Type Deconvolution

<table>
<tr>
<td><img src="results/figures/cell_type_barplot.png" width="420"/><br><sub>Immune cell proportions per sample (HTN | Control)</sub></td>
<td><img src="results/figures/cell_type_htn_boxplot.png" width="420"/><br><sub>Classical Monocytes ↓ in HTN (padj = 0.0015 **)</sub></td>
</tr>
</table>

---

## Abstract

Hypertension (HTN) remains disproportionately prevalent in African Americans, yet the molecular mechanisms driving this disparity are undercharacterized. We apply a comprehensive blood transcriptomics machine learning framework to the GENE_FORECAST cohort — 491 African American adults (246 HTN / 245 normotensive controls) — to identify HTN-associated gene expression biomarkers. Using Random Forest, XGBoost, and MLP classifiers with SHAP-driven feature selection, we achieve AUROC 0.826 (bootstrap 95% CI 0.783–0.860). A SHAP ∩ DEG intersection yields a **9-gene biomarker panel** (ARHGDIA, DEFA1, HBG2, HBM, IFI27, LINGO3, MIDN, PPDPF, RAB11B). External validation on a held-out replication split yields AUROC 0.817. Pathway analysis reveals p53 signaling, TNF-α/NF-κB, and IFN-γ response are activated in HTN. Cell type deconvolution confirms a classical → non-classical monocyte shift (padj = 0.0015), consistent with chronic low-grade inflammation.

---

## Dataset

| Feature | Value |
|---|---|
| Cohort | GENE_FORECAST (CHAAMPS study) |
| Ancestry | African American |
| Total samples | 491 |
| HTN / Control | 246 / 245 |
| Data type | Blood RNA-seq |
| Access | [dbGaP phs000289](https://www.ncbi.nlm.nih.gov/gap/phegeni?studyid=phs000289) |

---

## Results

### Model Performance

| Model | CV AUROC | Bootstrap 95% CI |
|---|---|---|
| Random Forest | **0.826** | [0.783, 0.860] |
| XGBoost | 0.811 | — |
| MLP | 0.798 | — |
| **External Replication** | **0.817** | Δ = 0.009 vs CV |

### Biomarker Panel (SHAP ∩ DEG)

| Gene | Role | log₂FC | Single-gene AUROC |
|---|---|---|---|
| HBM | Hemoglobin subunit | +0.61 | 0.660 |
| DEFA1 | Defensin, neutrophil | +0.55 | 0.653 |
| ARHGDIA | Rho GDP dissociation inhibitor | −0.48 | 0.639 |
| HBG2 | Fetal hemoglobin | +0.58 | 0.631 |
| IFI27 | Interferon-induced | +0.52 | 0.628 |
| PPDPF | Pancreatic progenitor | −0.41 | 0.614 |
| RAB11B | Vesicle trafficking GTPase | −0.39 | 0.608 |
| MIDN | Midnolin | −0.37 | 0.601 |
| LINGO3 | Leucine-rich repeat | +0.33 | 0.592 |

### Top GSEA Pathways (HTN-activated)

| Pathway | NES | FDR |
|---|---|---|
| p53 Pathway | +2.19 | < 0.001 |
| TNF-α Signaling via NF-κB | +2.02 | < 0.001 |
| Interferon Gamma Response | +1.77 | 0.005 |
| Apoptosis | +1.67 | 0.008 |

### ssGSEA (22 significant Hallmark pathways, FDR < 0.05)

| Direction | Top Pathways |
|---|---|
| ↑ HTN | Notch Signaling, Hypoxia, Glycolysis, p53 Pathway, Apoptosis, EMT |
| ↓ HTN | Androgen Response, E2F Targets, Spermatogenesis |

### Cell Type Deconvolution

| Cell Type | Direction | padj |
|---|---|---|
| Classical Monocytes | ↓ in HTN | 0.0015 ** |
| Non-classical Monocytes | ↑ in HTN | 0.012 * |

---

## Methods

| Step | Tool |
|---|---|
| DEG analysis | Mann-Whitney U + BH FDR |
| ML models | scikit-learn (RF, MLP), xgboost |
| Feature importance | SHAP TreeExplainer |
| Bootstrap CI (n=1000) | OOF cross-validation |
| External validation | Discovery/Replication split (245/246) |
| ORA enrichment | g:Profiler (GO + KEGG) |
| GSEA (prerank) | gseapy (KEGG, GO:BP, MSigDB Hallmark) |
| ssGSEA | gseapy (per-sample Hallmark scores) |
| PPI network | STRING v12 API + NetworkX |
| LASSO selection | LogisticRegressionCV (L1, 20 Cs) |
| DisGeNET validation | Curated HTN gene database |
| Cell type deconvolution | NNLS (12 immune cell types) |
| Dimensionality reduction | PCA + t-SNE (scikit-learn) |

---

## Repository Structure

```
scripts/
  01_preprocessing/        GENE_FORECAST data preprocessing
  01_download/             GEO download utilities
  03_deg_analysis/         Differential expression (Mann-Whitney + BH FDR)
  04_ml_models/            RF / XGBoost / MLP, SHAP, bootstrap, LASSO, validation
  05_enrichment/           GSEA, ssGSEA, ORA, PPI network, DisGeNET
  06_visualization/        t-SNE / PCA, cell type deconvolution

results/
  figures/                 All figures (PNG, 150 dpi)
  tables/                  All result tables (CSV)

data/
  processed/               Preprocessed expression matrix
  metadata/                Sample metadata (HTN status, sex, age, group)
```

---

## Reproducing the Analysis

```bash
conda env create -f envs/python_env.yml
conda activate htn_biomarkers

# 1. Preprocess (requires dbGaP access to GENE_FORECAST)
python scripts/01_preprocessing/preprocess_GENE_FORECAST.py

# 2. DEG + ML + biomarker panel
python scripts/03_deg_analysis/deg_all_ancestries.py
python scripts/04_ml_models/ancestry_stratified_models.py
python scripts/04_ml_models/biomarker_panel.py
python scripts/04_ml_models/bootstrap_auroc.py
python scripts/04_ml_models/discovery_replication_validation.py
python scripts/04_ml_models/lasso_feature_selection.py
python scripts/04_ml_models/per_gene_auc.py
python scripts/04_ml_models/roc_curves_all_ancestries.py

# 3. Enrichment + network
python scripts/05_enrichment/gsea_analysis.py
python scripts/05_enrichment/ssgsea_analysis.py
python scripts/05_enrichment/go_kegg_enrichment.py
python scripts/05_enrichment/ppi_network.py
python scripts/05_enrichment/disgenet_validation.py

# 4. Visualization + deconvolution
python scripts/06_visualization/umap_tsne.py
python scripts/06_visualization/cell_type_deconvolution.py
```

> **Data access:** Raw data requires a dbGaP data access agreement ([phs000289](https://www.ncbi.nlm.nih.gov/gap/phegeni?studyid=phs000289)). The preprocessed expression matrix (`GENE_FORECAST_processed.csv`, 145 MB) is excluded from git due to file size.

---

## Citation

```
Katuwal, S. (2026). Hypertension Biomarker Discovery in African Americans:
A Blood Transcriptomics Machine Learning Framework.
GitHub: https://github.com/SumitKatuwal3382/Hypertension_Biomarkers
```

---

## License

MIT License
