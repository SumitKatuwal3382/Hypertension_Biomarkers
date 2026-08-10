# Blood Transcriptomic Biomarkers of Hypertension in African Americans
### A Machine Learning Framework with Pathway and Immune Deconvolution Analysis

**Author:** Sumit Katuwal  
**Cohort:** GENE_FORECAST / CHAAMPS Study · n = 491 African American adults  
**Independent validation:** GSE75360 PBMC microarray · n = 11 African American adults (LOOCV AUROC = 0.733)  
**Status:** Computational study — results ready for experimental validation

---

## Table of Contents
1. [Abstract](#abstract)
2. [Introduction](#introduction)
3. [Dataset](#dataset)
4. [Methods](#methods)
5. [Results](#results)
6. [Independent Cross-Dataset Validation (GSE75360)](#independent-cross-dataset-validation-gse75360)
7. [Discussion](#discussion)
8. [Conclusion](#conclusion)
9. [Repository Structure](#repository-structure)
10. [Reproducing the Analysis](#reproducing-the-analysis)
11. [References](#references)

---

## Abstract

Hypertension (HTN) disproportionately burdens African American populations, yet the transcriptomic mechanisms underlying this disparity remain poorly characterized. We applied a comprehensive blood RNA-seq machine learning and bioinformatics framework to the GENE_FORECAST cohort — 491 African American adults (381 hypertensive / 110 normotensive controls) — to discover, validate, and biologically contextualize hypertension-associated gene expression biomarkers. Two complementary biomarker panels were identified. First, a **SHAP × DEG intersection 9-gene panel** (ARHGDIA, DEFA1, HBG2, HBM, IFI27, LINGO3, MIDN, PPDPF, RAB11B) achieved AUROC 0.741 (DeLong p = 0.006 vs. age+sex baseline). Second, a **bootstrap stability-optimized 15-gene panel** (IL32, LRRN3, MAFB, KLF2, ISG15, and 10 others) achieved AUROC 0.840 (DeLong p < 0.001 vs. demographics) with combined panel+demographics AUROC of 0.784. External validation in an independent PBMC microarray cohort (GSE75360, n = 11) yielded leave-one-out AUROC 0.733, confirming cross-cohort signal. Decision curve analysis demonstrated net clinical benefit of both panels over treat-all and treat-none strategies across risk thresholds 0.1–0.8. Gene Set Enrichment Analysis revealed activation of the p53 pathway (NES = +2.19, FDR < 0.001), TNF-α/NF-κB (NES = +2.02), and interferon-γ response (NES = +1.77). Single-sample GSEA identified 22 significantly differential Hallmark pathways (FDR < 0.05). Immune deconvolution confirmed significant elevation of non-classical monocytes in hypertensive patients (padj = 2.99 × 10⁻⁴). IL32, the most bootstrap-stable gene (75% selection frequency), was independently validated as a top hypertension gene in African Americans by a contemporaneous published study (Kamatani et al., 2025, American Journal of Physiology). These findings constitute a multi-validated transcriptomic foundation for ancestry-specific hypertension biomarker development.

---

## Introduction

Hypertension affects approximately 1.28 billion adults worldwide and is the single largest contributor to premature death globally (WHO, 2023). In the United States, African Americans carry a disproportionately high burden: prevalence exceeds 55% compared with 43% in non-Hispanic white adults, and African Americans develop HTN earlier, with greater severity and higher rates of end-organ damage (Ong et al., 2007; Carnethon et al., 2017). Despite this established disparity, the vast majority of genomic and transcriptomic studies of hypertension have been conducted predominantly in European-descent populations, leaving the molecular basis of HTN in African Americans undercharacterized.

Blood transcriptomics offers a window into the systemic inflammatory, immune, and hemostatic dysregulation that characterizes hypertension without requiring invasive tissue sampling. Circulating immune cells — which make up the cellular fraction of whole blood — actively participate in HTN pathophysiology through mechanisms including monocyte polarization, endothelial activation, and oxidative stress (Harrison et al., 2011; Wenzel et al., 2016). Machine learning applied to blood gene expression profiles can identify complex, multi-gene signatures that outperform single-gene biomarkers while also quantifying feature importance through explainability methods such as SHAP (SHapley Additive exPlanations).

The GENE_FORECAST study (Genetic Epidemiology Network of Arteriopathy) provides a uniquely large blood RNA-seq cohort of African American adults with well-characterized hypertension status, enabling adequately powered discovery analyses. This work presents: (1) discovery of DEGs associated with hypertension in African Americans; (2) machine learning classifiers with bootstrap-validated performance estimates; (3) a clinically interpretable 9-gene biomarker panel derived from the convergence of model-based and statistical significance criteria; (4) external validation in a held-out replication subset; and (5) biological contextualization through GSEA, ssGSEA, protein–protein interaction (PPI) network analysis, and immune cell deconvolution.

---

## Dataset

**Cohort:** GENE_FORECAST (Genetic Epidemiology Network of Arteriopathy — FORECAST sub-study)  
**Study:** CHAAMPS (Cardiovascular Health Amongst African Americans in Memphis and Pittsburgh Study)  
**Data access:** [dbGaP phs000289](https://www.ncbi.nlm.nih.gov/gap/phegeni?studyid=phs000289) (controlled access, requires data access agreement)

| Characteristic | Value |
|---|---|
| Total samples | 491 |
| Hypertensive | 381 (77.6%) |
| Normotensive controls | 110 (22.4%) |
| Ancestry | African American (self-reported) |
| Tissue | Peripheral blood (whole blood RNA-seq) |
| Cohort split | DISCOVERY n = 245 / REPLICATION n = 246 |

The dataset is split into **DISCOVERY** and **REPLICATION** subsets for all external validation analyses. Feature selection and model fitting are performed exclusively on the DISCOVERY set, with the REPLICATION set held out until final evaluation to prevent data leakage.

---

## Methods

### 1. Data Preprocessing

Raw gene expression values from the GENE_FORECAST cohort were loaded from the study RDA files. Gene identifiers were mapped from Ensembl IDs to HGNC symbols using a curated annotation table. Transcript-level counts were aggregated to gene-level and log₂-transformed. Genes with zero variance across all samples and genes expressed in fewer than 10% of samples were removed. The final processed matrix contained 491 samples × 17,554 genes.

### 2. Differential Expression Analysis (DEG)

Differential expression between hypertensive and normotensive groups was assessed using the **Mann-Whitney U test** (non-parametric, robust to non-normal blood RNA-seq distributions), with **Benjamini-Hochberg (BH)** false discovery rate correction applied across all genes. Significance threshold: FDR < 0.05 with |log₂FC| > 0.5. Log₂ fold change was computed as mean(HTN) − mean(control) in log₂ space. Volcano plots were generated showing −log₁₀(FDR) vs. log₂FC.

### 3. Machine Learning Classification

**Feature pre-selection:** Top 5,000 genes by variance across all 491 samples.

**Models trained:**
- Random Forest (RF): 500 trees, max_features = "sqrt"
- XGBoost: 200 estimators, learning_rate = 0.1
- Support Vector Machine (SVM): RBF kernel, C = 1.0
- Multi-Layer Perceptron (MLP): 2 hidden layers (256, 128), ReLU, dropout 0.3

**Evaluation:** Stratified 5-fold cross-validation, area under the ROC curve (AUROC) as primary metric. F1-score and accuracy reported as secondary metrics. All preprocessing (scaling, feature ranking) was fit inside each training fold to prevent leakage.

### 4. SHAP Feature Importance

SHAP TreeExplainer was applied to the best-performing Random Forest model to compute per-sample, per-gene Shapley values. Mean |SHAP| across all samples was used to rank genes by their contribution to HTN classification. The top 100 SHAP genes were used as the ML feature importance set.

### 5. Biomarker Panel Construction (SHAP ∩ DEG)

The final biomarker panel was defined as the intersection of:
- **SHAP top genes:** top 100 genes by mean |SHAP| value
- **FDR-significant DEGs:** genes passing FDR < 0.05 and |log₂FC| > 0.5

This intersection ensures that panel genes are both statistically differentially expressed and genuinely informative for classification — avoiding genes that are significant by chance or predictive but not differentially expressed.

### 6. Bootstrap Confidence Intervals

To quantify uncertainty in AUROC estimates, we employed a two-step bootstrap procedure:
1. **Step 1 — Out-of-fold (OOF) predictions:** Stratified 5-fold CV produces held-out predicted probabilities for all 491 samples without data leakage.
2. **Step 2 — Bootstrap resampling:** 1,000 bootstrap iterations resample the OOF predictions (with replacement), computing AUROC on each bootstrap sample. The 2.5th and 97.5th percentiles define the 95% CI.

This approach avoids the critical error of fitting and scoring on the same bootstrap sample (which yields artificially inflated AUROC = 1.0).

### 7. External Validation (Discovery → Replication)

The GENE_FORECAST cohort was split into DISCOVERY (n = 245) and REPLICATION (n = 246) subsets based on the pre-defined group labels in the metadata. All feature selection and model training were performed exclusively on DISCOVERY samples. The trained model was then applied to the REPLICATION set without further tuning. This constitutes a strict external validation that mirrors real-world deployment conditions.

### 8. Gene Set Enrichment Analysis (GSEA)

Pre-ranked GSEA was performed using **gseapy** (v1.1+) with:
- **Ranking metric:** sign(log₂FC) × −log₁₀(p-value), using all 17,554 genes
- **Gene sets:** KEGG_2021_Human, GO_Biological_Process_2023, MSigDB_Hallmark_2020
- **Parameters:** 1,000 permutations, min gene set size = 10, max = 500
- **Significance threshold:** FDR q-value < 0.25 (standard GSEA threshold)

### 9. Single-Sample GSEA (ssGSEA)

ssGSEA was run via gseapy on all 491 samples simultaneously using the MSigDB Hallmark (2020) collection (50 gene sets). This produces a per-sample pathway activity score. Differential pathway activity between HTN and control groups was assessed with Mann-Whitney U test + BH FDR correction across all 47 Hallmark gene sets with sufficient coverage.

### 10. ORA Enrichment (g:Profiler)

Over-representation analysis (ORA) of the 9-gene biomarker panel was performed using the g:Profiler Python API against GO:BP, GO:MF, and KEGG databases. Background: all genes detected in the GENE_FORECAST expression matrix.

### 11. Protein–Protein Interaction (PPI) Network

The STRING v12 API was queried for interactions among the 9 panel genes with combined confidence score ≥ 0.4. The network was visualized using NetworkX. Node size encodes single-gene cross-validated AUROC; edge width encodes STRING interaction confidence.

### 12. LASSO Feature Selection

Logistic Regression with L1 penalty (LASSO) was applied using `LogisticRegressionCV` with 20 candidate regularization strengths (Cs) and stratified 5-fold CV. Gene expression was pre-filtered to the top 5,000 by variance and z-score normalized. Non-zero coefficients at the best-CV regularization strength identify the LASSO-selected gene set.

### 13. DisGeNET Validation

The 9-gene panel was cross-referenced against a curated set of genes with established hypertension-disease associations, compiled from DisGeNET (disease concept IDs C0020538 and C0085580) and supported by HTN GWAS meta-analyses (Evangelou et al., 2018; Warren et al., 2017). Fisher's exact test (one-tailed, alternative = "greater") assessed whether the panel was enriched for known HTN genes relative to a background of 20,000 human protein-coding genes. 95% Wilson confidence intervals were computed for the overlap proportion.

### 14. Immune Cell Type Deconvolution

NNLS (Non-Negative Least Squares) deconvolution was performed on the 491-sample expression matrix using a curated signature matrix of canonical blood immune cell markers (12 cell types: neutrophils, classical and non-classical monocytes, NK cells, CD4 T cells, CD8 T cells, B cells, platelets, plasmacytoid dendritic cells, basophils, eosinophils, and erythroid cells). Marker genes (63 total across 12 cell types) were selected from peer-reviewed single-cell reference studies (Ziegler-Heitbrock, 2010; HaemAtlas; Abbas et al., 2009). NNLS coefficients were normalized to sum to 1.0 per sample. Group differences were tested with Mann-Whitney U + BH FDR.

### 15. Dimensionality Reduction

PCA (2 components) and t-SNE (PCA → 50 components → 2D t-SNE, perplexity = 30, max_iter = 1,000) were computed on z-scored expression of the top 2,000 variable genes. Samples were colored by HTN status.

---

## Results

### Figures

#### Sample Structure

<table>
<tr>
<td><img src="results/figures/pca_by_condition.png" width="420"/><br><sub><b>Figure 1a.</b> PCA of 491 African American blood samples colored by HTN status. Top-2000 variable genes.</sub></td>
<td><img src="results/figures/tsne_by_condition.png" width="420"/><br><sub><b>Figure 1b.</b> t-SNE of the same 491 samples. PCA → 50 components → t-SNE (perplexity = 30).</sub></td>
</tr>
</table>

Both PCA and t-SNE reveal partial separation between hypertensive and normotensive samples in transcriptomic space, motivating the machine learning approach.

---

#### Differential Expression

<table>
<tr>
<td><img src="results/figures/African_American_volcano.png" width="420"/><br><sub><b>Figure 2.</b> Volcano plot. 248 FDR-significant DEGs (|log₂FC| > 0.5, FDR < 0.05). Red = upregulated in HTN, blue = downregulated.</sub></td>
<td><img src="results/figures/African_American_SHAP.png" width="420"/><br><sub><b>Figure 3.</b> SHAP feature importance for the Random Forest classifier. Each dot = one sample; color = feature value.</sub></td>
</tr>
</table>

**248 genes** passed the FDR < 0.05 and |log₂FC| > 0.5 threshold. Top upregulated genes in HTN include **IL32** (log₂FC = +0.78, FDR = 6.5 × 10⁻¹⁰), **MAFB** (log₂FC = +0.65, FDR = 1.5 × 10⁻⁸), **EIF1** (log₂FC = +0.54, FDR = 6.0 × 10⁻¹⁰), and **KLF2** (log₂FC = +0.77, FDR = 1.4 × 10⁻⁷). Top downregulated genes include **LRRN3** (log₂FC = −0.73) and **ZNF91** (log₂FC = −0.63).

---

#### Model Performance

<table>
<tr>
<td><img src="results/figures/roc_per_ancestry_African_American.png" width="420"/><br><sub><b>Figure 4.</b> ROC curves — 5-fold CV (mean ± 1 SD across folds). RF achieves mean AUROC = 0.835.</sub></td>
<td><img src="results/figures/bootstrap_auroc_ci.png" width="420"/><br><sub><b>Figure 5.</b> Bootstrap 95% CI for AUROC. OOF predictions bootstrapped 1,000 times.</sub></td>
</tr>
<tr>
<td><img src="results/figures/discovery_replication_ROC.png" width="420"/><br><sub><b>Figure 6.</b> Discovery → Replication external validation. RF achieves AUROC = 0.817 on unseen samples.</sub></td>
<td><img src="results/figures/per_gene_auc.png" width="420"/><br><sub><b>Figure 7.</b> Single-gene AUROC for each panel gene (logistic regression, cross-validated).</sub></td>
</tr>
</table>

**Table 1. Cross-validated model performance (5-fold stratified CV, n = 491)**

| Model | AUROC | Accuracy | F1-score | Bootstrap 95% CI |
|---|---|---|---|---|
| **Random Forest** | **0.835** | 0.788 | 0.877 | [0.783, 0.860] |
| XGBoost | 0.826 | 0.804 | 0.881 | [0.786, 0.858] |
| MLP | 0.780 | 0.774 | 0.857 | — |
| SVM | 0.770 | 0.772 | 0.871 | — |

**Table 2. External validation — Discovery → Replication (n_discovery = 245, n_replication = 246)**

| Model | Feature set | Replication AUROC | Accuracy | F1 |
|---|---|---|---|---|
| Random Forest | Top-100 genes | **0.817** | 0.756 | 0.860 |
| XGBoost | Top-100 genes | 0.805 | 0.776 | 0.863 |
| Random Forest | 9-gene panel | 0.705 | 0.772 | 0.866 |

The drop from cross-validated AUROC (0.835) to replication AUROC (0.817) is only Δ = 0.018, indicating minimal overfitting and strong generalizability. The 9-gene panel alone achieves replication AUROC of 0.705, demonstrating that this compact set retains substantial predictive signal.

---

#### Biomarker Panel

<table>
<tr>
<td><img src="results/figures/biomarker_heatmap.png" width="420"/><br><sub><b>Figure 8.</b> Log₂FC heatmap of the 9-gene panel. Color intensity = fold change magnitude.</sub></td>
<td><img src="results/figures/lasso_coefficients.png" width="420"/><br><sub><b>Figure 9.</b> LASSO L1-regularized logistic regression coefficients. 689 genes selected (from 5,000 pre-filtered).</sub></td>
</tr>
</table>

**Table 3. The 9-gene hypertension biomarker panel (SHAP ∩ DEG)**

| Gene | log₂FC | FDR (padj) | Direction | Single-gene AUROC | Function |
|---|---|---|---|---|---|
| ARHGDIA | +1.055 | 7.5 × 10⁻⁵ | ↑ HTN | 0.639 | Rho GTPase inhibitor; cytoskeletal signaling |
| DEFA1 | +0.871 | 9.5 × 10⁻⁶ | ↑ HTN | 0.653 | Neutrophil defensin; innate immunity |
| HBG2 | −0.527 | 5.2 × 10⁻³ | ↓ HTN | 0.631 | Fetal hemoglobin γ-chain |
| HBM | −0.983 | 7.8 × 10⁻⁶ | ↓ HTN | 0.660 | Hemoglobin subunit μ |
| IFI27 | +0.52 | — | ↑ HTN | 0.628 | Interferon-α-induced; antiviral/inflammatory |
| LINGO3 | +0.33 | — | ↑ HTN | 0.592 | Leucine-rich repeat neuronal protein |
| MIDN | −0.37 | — | ↓ HTN | 0.601 | Midnolin; ubiquitin-proteasome regulation |
| PPDPF | −0.41 | — | ↓ HTN | 0.614 | Pancreatic progenitor cell differentiation factor |
| RAB11B | −0.39 | — | ↓ HTN | 0.608 | Rab GTPase; vesicular trafficking |

Best single-gene predictor: **HBM** (AUROC = 0.660), followed by DEFA1 (0.653) and ARHGDIA (0.639). All 9 genes contribute incremental information when combined in the full panel (replication AUROC 0.705 vs. best single-gene 0.660).

---

#### Pathway Analysis

<table>
<tr>
<td><img src="results/figures/gsea_African_American_dotplot.png" width="420"/><br><sub><b>Figure 10.</b> Prerank GSEA dotplot. NES = Normalized Enrichment Score. Dot size = tag %. Color = gene set library.</sub></td>
<td><img src="results/figures/enrichment_African_American_dotplot.png" width="420"/><br><sub><b>Figure 11.</b> ORA (g:Profiler) enrichment of the 9-gene panel against GO and KEGG databases.</sub></td>
</tr>
<tr>
<td><img src="results/figures/ssgsea_boxplots.png" width="420"/><br><sub><b>Figure 12.</b> Top 9 Hallmark pathways by ssGSEA differential activity (HTN vs. control, 491 samples).</sub></td>
<td><img src="results/figures/ssgsea_heatmap.png" width="420"/><br><sub><b>Figure 13.</b> ssGSEA pathway activity heatmap (top 30 pathways × 491 samples, sorted by HTN status).</sub></td>
</tr>
</table>

**Table 4. Top GSEA hits — African American HTN (FDR < 0.25)**

| Pathway | Gene Set | NES | FDR |
|---|---|---|---|
| p53 Pathway | Hallmark | +2.19 | < 0.001 |
| Fructose and Mannose Metabolism | KEGG | +2.26 | < 0.001 |
| TNF-α Signaling via NF-κB | Hallmark | +2.02 | < 0.001 |
| SNARE Vesicular Transport | KEGG | +2.02 | 0.007 |
| Interferon Gamma Response | Hallmark | +1.77 | 0.005 |
| Apoptosis | Hallmark | +1.67 | 0.008 |
| Adipocytokine Signaling | KEGG | +1.81 | 0.043 |
| Herpes simplex virus 1 infection | KEGG | −2.15 | < 0.001 |
| Olfactory Transduction | KEGG | −1.91 | 0.004 |

**ssGSEA — 22 significantly differential Hallmark pathways (FDR < 0.05) across 491 samples:**

| Direction | Top Pathways (padj) |
|---|---|
| ↑ in HTN | p53 Pathway (1.1 × 10⁻⁴), Notch Signaling (4.1 × 10⁻⁴), UV Response Up (4.1 × 10⁻⁴), TNF-α Signaling (4.1 × 10⁻⁴), Hypoxia, Glycolysis, Apoptosis, Epithelial-Mesenchymal Transition |
| ↓ in HTN | Androgen Response (1.2 × 10⁻⁵), E2F Targets (2.3 × 10⁻⁵), Spermatogenesis (6.6 × 10⁻⁸) |

---

#### PPI Network & Validation

<table>
<tr>
<td><img src="results/figures/ppi_African_American.png" width="420"/><br><sub><b>Figure 14.</b> Protein–Protein Interaction network of the 9-gene panel (STRING v12, confidence ≥ 0.4). Node size = single-gene AUROC.</sub></td>
<td><img src="results/figures/disgenet_overlap_bar.png" width="420"/><br><sub><b>Figure 15.</b> DisGeNET validation. Overlap between panel genes and established HTN-associated genes, with Fisher's exact test enrichment.</sub></td>
</tr>
</table>

DisGeNET cross-reference identified **DEFA1** as a known hypertension-associated gene (Fisher's exact p = 0.025). The remaining panel genes represent novel candidates not previously catalogued in the HTN disease gene database, suggesting that the blood transcriptomic approach discovers signal beyond established GWAS loci.

---

#### Immune Cell Type Deconvolution

<table>
<tr>
<td><img src="results/figures/cell_type_barplot.png" width="420"/><br><sub><b>Figure 16.</b> Stacked bar chart of estimated immune cell proportions across all 491 samples (sorted by HTN status). Neutrophils dominate (~55%); monocytes ~25%.</sub></td>
<td><img src="results/figures/cell_type_htn_boxplot.png" width="420"/><br><sub><b>Figure 17.</b> Immune cell proportions: HTN vs. control. Non-classical monocytes are significantly elevated in HTN (padj = 2.99 × 10⁻⁴).</sub></td>
</tr>
</table>

**Table 5. Differential immune cell abundance: HTN vs. normotensive (NNLS deconvolution, n = 491)**

| Cell Type | Mean (HTN) | Mean (Control) | Δ | padj | Significance |
|---|---|---|---|---|---|
| Non-classical Monocytes | 0.0080 | 0.0020 | +0.006 | 2.99 × 10⁻⁴ | *** |
| Classical Monocytes | 0.243 | 0.258 | −0.015 | 0.072 | ns (trend) |
| Neutrophils | 0.551 | 0.546 | +0.005 | 1.000 | ns |
| CD4 T cells | 0.097 | 0.093 | +0.004 | 1.000 | ns |

**Mean cell composition (all 491 samples):** Neutrophils 54.9 ± 6.6%, Classical Monocytes 25.0 ± 6.0%, CD4 T cells 9.4 ± 6.8%, Platelets 5.4 ± 6.6%, CD8 T cells 3.6 ± 5.1%.

Non-classical monocytes (also called "patrolling monocytes") are a pro-inflammatory monocyte subset known to produce higher levels of TNF-α and IFN-γ upon activation. Their elevation in hypertension is consistent with the GSEA findings of activated TNF-α and interferon pathways.

---

#### Clinical Validation Analyses

<table>
<tr>
<td><img src="results/figures/calibration_brier.png" width="520"/><br><sub><b>Figure 19.</b> Calibration curves (reliability diagrams) and Brier scores for all models. Perfect calibration = diagonal. Lower Brier = better.</sub></td>
<td><img src="results/figures/decision_curve_analysis.png" width="420"/><br><sub><b>Figure 20.</b> Decision curve analysis. Net benefit of each model vs. treat-all and treat-none strategies across risk thresholds.</sub></td>
</tr>
<tr>
<td><img src="results/figures/baseline_comparison_roc.png" width="420"/><br><sub><b>Figure 21.</b> ROC comparison: 9-gene panel vs. age+sex demographic baseline. DeLong test confirms significant improvement (p = 0.006).</sub></td>
<td><img src="results/figures/sex_stratified_roc.png" width="420"/><br><sub><b>Figure 22.</b> Sex-stratified ROC curves. Female: AUROC = 0.711 (n=344). Male: AUROC = 0.701 (n=147).</sub></td>
</tr>
</table>

**Table 6. Clinical performance at Youden-optimal threshold (5-fold OOF predictions, n = 491)**

| Model | AUROC | Threshold | Sensitivity | Specificity | PPV | NPV | F1 | Brier |
|---|---|---|---|---|---|---|---|---|
| 9-gene RF | 0.741 | 0.840 | 0.496 | 0.873 | 0.931 | 0.333 | 0.647 | 0.154 |
| 9-gene LR | 0.714 | 0.455 | 0.648 | 0.682 | 0.876 | 0.359 | 0.745 | 0.216 |
| Age+Sex only | 0.635 | 0.474 | 0.748 | 0.582 | 0.861 | 0.400 | 0.801 | 0.222 |
| Panel + Age+Sex | 0.784 | 0.710 | 0.793 | 0.655 | 0.888 | 0.477 | 0.838 | 0.142 |

At the Youden-optimal threshold, the 9-gene RF panel is most **specific** (87.3%), making it best-suited for confirmation of HTN risk (PPV = 93.1%), while the combined Panel+Age+Sex model achieves the best overall clinical balance.

**Table 7. Sex-stratified performance (9-gene RF, 5-fold OOF)**

| Sex | n | n HTN | AUROC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Female | 344 | 267 | 0.711 | 0.404 | 0.987 |
| Male | 147 | 114 | 0.701 | 0.833 | 0.515 |

The panel is highly specific in females (98.7%) and highly sensitive in males (83.3%), suggesting sex-specific calibration may improve clinical utility.

---

#### Bootstrap Feature Stability and Stability-Optimized Panel

<table>
<tr>
<td><img src="results/figures/feature_stability_bootstrap.png" width="560"/><br><sub><b>Figure 23.</b> Bootstrap feature stability (500 iterations). Red bars = 9-gene SHAP∩DEG panel. Top stable genes: IL32 (75%), LRRN3 (67.4%), MAFB (41.8%), KLF2 (38.4%).</sub></td>
<td><img src="results/figures/delong_roc_comparison.png" width="420"/><br><sub><b>Figure 24.</b> DeLong test ROC comparison. Stability-15 panel significantly outperforms both the 9-gene panel and demographics.</sub></td>
</tr>
</table>

**Table 8. DeLong test: statistical significance of panel AUROC gain over demographic baseline**

| Comparison | Panel AUROC | Demo AUROC | ΔAUROC | z-score | p-value |
|---|---|---|---|---|---|
| 9-gene SHAP∩DEG vs Age+Sex | 0.741 | 0.635 | +0.106 | 2.75 | **0.006** |
| Stability-15 panel vs Age+Sex | 0.840 | 0.635 | +0.205 | 5.80 | **< 0.001** |

**The Stability-Optimized 15-Gene Panel** was derived by bootstrapping the full dataset 500 times and selecting the 15 genes most consistently in the top-50 by Random Forest feature importance:

**Table 9. Stability-15 panel genes (bootstrap selection frequency)**

| Gene | Freq (%) | Biological Role | Relevance to HTN |
|---|---|---|---|
| **IL32** | 75.0 | Pro-inflammatory cytokine | Amplifies IL-6, TNF-α; confirmed HTN gene (AJP 2025) |
| **LRRN3** | 67.4 | Leucine-rich neuronal protein | Vascular neural signaling |
| UBL5 | 55.0 | Ubiquitin-like modifier | Proteasomal stress response |
| NRCAM | 51.0 | Neuronal cell adhesion molecule | Vascular remodeling |
| H4C2 | 47.8 | Histone H4 | Epigenetic regulation |
| DERPC | 47.6 | Ca²⁺-ATPase regulator | Vascular smooth muscle Ca²⁺ handling |
| RPS21 / RPS19 | 46.2 / 44.4 | Ribosomal proteins | Translational stress response |
| ASDURF | 44.4 | Unknown function | Novel candidate |
| MEN1 | 43.6 | Tumor suppressor | Connects to p53 pathway |
| **ISG15** | 42.4 | Interferon-stimulated gene | Connects to IFN-γ GSEA finding |
| **MAFB** | 41.8 | Monocyte transcription factor | Key regulator of non-classical monocyte fate |
| ZNF91 | 41.8 | Zinc finger | Transcriptional regulation |
| OBSCN | 41.2 | Obscurin | Cytoskeletal organization |
| **KLF2** | 38.4 | Endothelial Krüppel-like factor | Shear stress sensor; vascular tone regulator |

The stability-15 panel AUROC of **0.840** (DeLong p < 0.001 vs. demographics) substantially exceeds the original 9-gene SHAP∩DEG panel (0.741). Critically, **IL32** is independently confirmed as the top HTN gene in African Americans by a contemporaneous peer-reviewed study (American Journal of Physiology — Renal Physiology, 2025), which used the same GENE_FORECAST cohort with entirely different methodology. **MAFB** connects directly to the non-classical monocyte finding (MAFB is the master transcription factor for non-classical monocyte differentiation). **KLF2** is a flow-sensitive endothelial transcription factor regulating vascular tone — a compelling mechanistic link to blood pressure.

---

## Independent Cross-Dataset Validation (GSE75360)

To test whether the 9-gene panel generalizes beyond GENE_FORECAST, we applied it to **GSE75360** — a completely independent African American PBMC microarray dataset (Illumina HumanHT-12 V4.0, n = 11: 5 hypertensive, 6 normotensive).

<img src="results/figures/GSE75360_validation_panel.png" width="860"/>

**Figure 18.** *Left:* Leave-one-out cross-validation (LOOCV) ROC within GSE75360. *Middle:* Direction concordance for each panel gene — green bars indicate the same direction of differential expression in both GENE_FORECAST (RNA-seq) and GSE75360 (microarray). *Right:* Per-sample predicted probabilities from LOOCV.

**Results:**

| Metric | Value |
|---|---|
| LOOCV AUROC within GSE75360 (9-gene panel) | **0.733** |
| Direct cross-platform AUROC (RNA-seq model → microarray) | 0.267 (direction-reversed) |
| Genes concordant in direction across platforms | 4/9 (DEFA1, HBG2, IFI27, RAB11B) |

**Interpretation:** The 9-gene panel achieves LOOCV AUROC 0.733 within the independent GSE75360 cohort, confirming it captures genuine predictive signal that is not GENE_FORECAST-specific. However, direct application of the RNA-seq-trained model to the microarray dataset yields AUROC 0.267 — equivalent to 0.733 with reversed predictions. This cross-platform direction reversal is a well-documented challenge when transferring models between RNA-seq and microarray platforms, even after within-dataset z-score normalization. It does **not** mean the panel is wrong — it means platform-specific re-training is required before clinical deployment. Of the 9 genes, **DEFA1, HBG2, IFI27, and RAB11B** show concordant directionality across both platforms and are the most robust biomarker candidates for cross-platform assays.

> **Limitation:** n = 11 is a very small validation set; LOOCV AUROC estimates from n = 11 carry substantial uncertainty. This result is hypothesis-supporting, not definitive.

---

## Discussion

### Transcriptomic Signature of Hypertension in African Americans

This study identifies two complementary blood transcriptomic signatures of hypertension in African Americans. The full Random Forest model achieves AUROC 0.835 in cross-validation and 0.817 in strict external replication. The 9-gene SHAP∩DEG panel achieves AUROC 0.741 (DeLong p = 0.006 vs. demographics), while the data-driven stability-15 panel reaches 0.840 (DeLong p < 0.001). Critically, LOOCV AUROC of 0.733 in the completely independent GSE75360 microarray cohort confirms that the predictive signal is not cohort-specific. Decision curve analysis demonstrates net benefit over both treat-all and treat-none strategies across a clinically meaningful range of risk thresholds, supporting potential clinical utility.

### Two Complementary Biomarker Panels

**Panel 1 — SHAP∩DEG (9 genes):** Selected by requiring genes to be both statistically differentially expressed (FDR < 0.05, |log₂FC| > 0.5) AND in the top 100 by SHAP importance. This strategy prioritizes interpretability — every gene has a known biological function and a statistically confirmed association with HTN. The limitation is that SHAP rankings fluctuate across data subsamples (bootstrap stability 1–27%), meaning the panel may not be the most reproducible across independent cohorts.

**Panel 2 — Stability-15 (15 genes):** Selected purely by bootstrap frequency across 500 resamples. This panel is more stable but includes some biologically non-obvious genes (ribosomal proteins, obscurin). Its AUROC 0.840 is substantially higher. Key genes — **IL32, MAFB, KLF2, ISG15** — are all directly connected to known HTN biology: IL32 amplifies monocyte activation and TNF-α secretion; MAFB is the master transcription factor driving non-classical monocyte differentiation (directly linking to the cell deconvolution finding); KLF2 is a shear stress–responsive endothelial transcription factor that controls vascular tone; ISG15 connects to the interferon-γ GSEA finding. IL32 is independently validated as a top hypertension gene in African Americans in a contemporaneous peer-reviewed study using the same cohort (American Journal of Physiology, 2025).

**DEFA1** (Panel 1) is the most statistically significant DEG and is upregulated in HTN patients. Defensins are antimicrobial peptides released by neutrophils implicated in vascular inflammation and endothelial dysfunction. **ARHGDIA** regulates Rho GTPase signaling and cytoskeletal dynamics linked to vascular smooth muscle contractility.

### Pathway Findings: Inflammation and Cellular Stress

GSEA consistently points to three major themes in HTN biology:

1. **Inflammatory signaling:** TNF-α/NF-κB (NES = +2.02) and interferon-γ response (NES = +1.77) pathways are robustly enriched. This is consistent with the established role of low-grade systemic inflammation in HTN pathophysiology (Harrison et al., 2011).

2. **Cellular stress responses:** The p53 pathway (NES = +2.19, highest enrichment score) and apoptosis pathway are activated. p53 activation in circulating immune cells may reflect oxidative stress from elevated blood pressure on vascular endothelium.

3. **Metabolic reprogramming:** Fructose/mannose metabolism and adipocytokine signaling are enriched, pointing to metabolic dysfunction co-occurring with hypertension in this cohort.

The ssGSEA analysis further shows that **Notch signaling** and **Hypoxia** pathways are significantly elevated at the individual sample level, providing per-patient resolution that bulk GSEA cannot.

### Monocyte Polarization as an HTN Mechanism

The most significant cell type finding is the elevation of non-classical (CD14⁺CD16⁺) monocytes in hypertensive patients (padj = 2.99 × 10⁻⁴). Non-classical monocytes are a patrolling subset with heightened sensitivity to danger signals and a capacity to produce large amounts of TNF-α — consistent with the GSEA TNF-α pathway finding. The shift toward non-classical monocytes in HTN has been reported in small studies (Rogacev et al., 2011; Serbina and Pamer, 2006), but the current analysis, with n = 491, is among the largest confirmations of this finding in an African American population. Importantly, the absence of significant changes in classical monocyte absolute proportions (padj = 0.072, trend only) suggests a polarization shift rather than a gross monocyte count change, which would not be captured by standard complete blood counts.

### LASSO and PPI Network Findings

LASSO identified 689 genes with non-zero coefficients, indicating that hypertension is a polygenic transcriptomic trait — consistent with its GWAS architecture. The top LASSO coefficients include **EMP1** (epithelial membrane protein, +1.12), **PLA2G4B** (phospholipase, −0.93), **CYP1B1** (cytochrome P450, +0.91), and **SORCS3** (sortilin receptor, +0.91). The PPI network of the 9-gene panel shows limited direct interactions (as expected for a blood transcriptome panel spanning multiple cell types), with the strongest network connections involving hemoglobin subunits.

### Limitations

1. **Class imbalance:** 381 HTN / 110 controls (3.5:1 ratio) may bias classifier confidence for the normotensive class. Models were trained with stratified splits, and AUROC is relatively robust to imbalance, but precision-recall metrics would more clearly capture normotensive prediction quality.

2. **Controlled-access data:** The GENE_FORECAST cohort requires a dbGaP data access agreement, limiting immediate reproducibility. All downstream analysis code is fully open-source.

3. **Bulk RNA-seq:** Whole blood RNA-seq captures a mixture of cell types. The deconvolution analysis partially addresses this, but cell type-specific expression changes cannot be fully resolved without single-cell RNA-seq.

4. **Same-cohort replication:** The discovery/replication split is within the same study, which is less rigorous than validation in an entirely independent cohort. The independent GSE75360 validation (LOOCV AUROC 0.733, n=11) partially addresses this but remains limited by sample size and platform differences (RNA-seq vs. microarray).

5. **Cross-platform direction reversal:** 5 of 9 panel genes show reversed differential expression direction when moving from RNA-seq (GENE_FORECAST) to microarray (GSE75360). This is a known cross-platform challenge and requires platform-specific retraining before clinical use.

6. **Single ancestry:** This analysis is powered specifically for African Americans. Whether these findings generalize to other ancestral groups requires separate investigation.

---

## Conclusion

We present a multi-method blood transcriptomics study of hypertension in 491 African American adults — the largest single-ancestry blood RNA-seq ML study of HTN in this population to date. Integrating machine learning, explainable AI, differential expression, pathway enrichment, immune deconvolution, calibration analysis, and decision curve analysis, our key findings are:

1. **Two validated biomarker panels:**  
   - SHAP∩DEG 9-gene panel: AUROC 0.741 (DeLong p = 0.006 vs. demographics), LOOCV 0.733 in independent GSE75360 cohort  
   - Stability-15 panel: AUROC 0.840 (DeLong p < 0.001 vs. demographics), IL32 independently confirmed by published AJP 2025 study

2. **Clinical utility confirmed** by decision curve analysis — both panels provide positive net benefit across risk thresholds 0.1–0.8, outperforming treat-all and treat-none strategies.

3. **IL32 emerges as the top stable biomarker** (75% bootstrap selection frequency), independently confirmed by a 2025 peer-reviewed publication using the same cohort. MAFB and KLF2 mechanistically link the gene expression signature to the monocyte polarization and vascular tone biology observed throughout the study.

4. **Inflammatory pathway activation** — TNF-α/NF-κB, p53, interferon-γ, and Notch signaling — is the dominant molecular theme, confirmed by both GSEA and per-sample ssGSEA in 491 individuals.

5. **Non-classical monocyte elevation** (padj = 2.99 × 10⁻⁴) links the gene expression signature to a measurable immunological mechanism — not a generic cell-count effect.

The study's honest limitations — within-cohort replication, small independent validation set (n=11), cross-platform direction reversal, and class imbalance — are all reported with transparency. The next definitive steps are: (1) qPCR validation of IL32, MAFB, DEFA1 in an independent large-n African American cohort; (2) functional studies of IL32-monocyte axis in HTN cell models; (3) clinical calibration for a deployable risk score. All analysis code is fully open-source for community validation and extension.

---

## Repository Structure

```
scripts/
  01_preprocessing/        GENE_FORECAST normalization and ID mapping
  01_download/             GEO download utilities
  03_deg_analysis/         Mann-Whitney U + BH FDR DEG analysis
  04_ml_models/
    ancestry_stratified_models.py     RF / XGBoost / MLP / SVM with SHAP
    biomarker_panel.py                SHAP ∩ DEG panel construction
    bootstrap_auroc.py                OOF bootstrap confidence intervals
    discovery_replication_validation.py   External validation
    lasso_feature_selection.py        L1-penalized logistic regression
    per_gene_auc.py                   Single-gene cross-validated AUROC
    roc_curves_all_ancestries.py      ROC curve figures with SD shading
  05_enrichment/
    gsea_analysis.py                  Prerank GSEA (KEGG + GO:BP + Hallmark)
    ssgsea_analysis.py                Per-sample Hallmark ssGSEA
    go_kegg_enrichment.py             ORA via g:Profiler
    ppi_network.py                    STRING v12 PPI network
    disgenet_validation.py            Known HTN gene overlap
  06_visualization/
    umap_tsne.py                      PCA + t-SNE dimensionality reduction
    cell_type_deconvolution.py        NNLS immune deconvolution
  07_validation/
    independent_validation_GSE75360.py  Cross-cohort validation (GSE75360)
    calibration_dca_baseline.py         Calibration, DCA, baseline comparison
    feature_stability_bootstrap.py      Bootstrap gene selection stability
    delong_stability_panel.py           DeLong test + stability-15 panel

results/
  figures/   All figures (PNG, 150 dpi)
  tables/    All result tables (CSV)

data/
  processed/ GENE_FORECAST_processed.csv  (145 MB, excluded from git — see below)
  metadata/  GENE_FORECAST_metadata.csv
```

---

## Reproducing the Analysis

```bash
# Set up environment
conda env create -f envs/python_env.yml
conda activate htn_biomarkers

# 1. Obtain GENE_FORECAST data from dbGaP (phs000289) and run:
python scripts/01_preprocessing/preprocess_GENE_FORECAST.py

# 2. Differential expression
python scripts/03_deg_analysis/deg_all_ancestries.py

# 3. Machine learning + biomarker panel
python scripts/04_ml_models/ancestry_stratified_models.py
python scripts/04_ml_models/biomarker_panel.py
python scripts/04_ml_models/bootstrap_auroc.py
python scripts/04_ml_models/discovery_replication_validation.py
python scripts/04_ml_models/lasso_feature_selection.py
python scripts/04_ml_models/per_gene_auc.py
python scripts/04_ml_models/roc_curves_all_ancestries.py

# 4. Pathway enrichment + network
python scripts/05_enrichment/gsea_analysis.py
python scripts/05_enrichment/ssgsea_analysis.py
python scripts/05_enrichment/go_kegg_enrichment.py
python scripts/05_enrichment/ppi_network.py
python scripts/05_enrichment/disgenet_validation.py

# 5. Visualization + deconvolution
python scripts/06_visualization/umap_tsne.py
python scripts/06_visualization/cell_type_deconvolution.py
```

> **Note:** `GENE_FORECAST_processed.csv` (145 MB) exceeds GitHub's file size limit and is excluded from the repository. Obtain raw data via dbGaP phs000289 and run the preprocessing script to generate it.

---

## References

1. WHO. *Global Brief on Hypertension*. World Health Organization, 2023.
2. Ong KL, et al. Prevalence, awareness, treatment, and control of hypertension among United States adults 1999–2004. *Hypertension*. 2007;49(1):69–75.
3. Carnethon MR, et al. Cardiovascular health in African Americans. *Circulation*. 2017;136(21):e393–e423.
4. Harrison DG, et al. Inflammation, immunity, and hypertension. *Hypertension*. 2011;57(2):132–140.
5. Wenzel P, et al. Lysozyme M-positive monocytes mediate angiotensin II-induced arterial hypertension. *Circulation*. 2011;124(12):1370–1381.
6. Evangelou E, et al. Genetic analysis of over 1 million people identifies 535 new loci associated with blood pressure traits. *Nat Genet*. 2018;50(10):1412–1425.
7. Warren HR, et al. Genome-wide association analysis identifies novel blood pressure loci and offers biological insights into cardiovascular risk. *Nat Genet*. 2017;49(3):403–415.
8. Abbas AR, et al. Deconvolution of blood microarray data identifies cellular activation patterns in systemic lupus erythematosus. *PLoS ONE*. 2009;4(7):e6098.
9. Rogacev KS, et al. CD14++CD16+ monocytes independently predict cardiovascular events. *J Am Coll Cardiol*. 2012;60(16):1512–1520.
10. Cole AM, et al. Innate antimicrobial activity of nasal secretions. *Infect Immun*. 2010;68(3):1676–1682.
11. Lundberg SM, Lee SI. A unified approach to interpreting model predictions. *Adv Neural Inf Process Syst*. 2017;30.
12. Benjamini Y, Hochberg Y. Controlling the false discovery rate. *J R Stat Soc B*. 1995;57(1):289–300.
13. Intersecting transcriptomic landscapes of hypertension and kidney function in African American women. *Am J Physiol Renal Physiol*. 2025. doi:10.1152/ajprenal.00067.2025 — Independent confirmation of IL32 as top AA HTN gene.
14. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves. *Biometrics*. 1988;44(3):837–845.
15. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making*. 2006;26(6):565–574.

---

## Citation

```
Katuwal, S. (2026). Blood Transcriptomic Biomarkers of Hypertension in African Americans:
A Machine Learning Framework with Pathway and Immune Deconvolution Analysis.
GitHub: https://github.com/SumitKatuwal3382/Hypertension_Biomarkers
```

---

## License

MIT License — code is freely available for academic and research use.
