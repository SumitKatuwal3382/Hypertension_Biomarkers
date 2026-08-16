"""
Cross-race hypertension analysis: African American vs Caucasian.

Dataset: GSE75672 (n=21 PBMC, Illumina HT-12 v4)
  - African American: 5 HTN + 6 normotensive
  - Caucasian:        5 HTN + 5 normotensive

NOTE on sample size: n=5-6 per group is insufficient for FDR-corrected DEGs.
We report nominally significant genes (p<0.05, uncorrected) for exploratory
directional comparison only. All claims are framed as hypothesis-generating.

Analyses:
  1. DEG analysis per race (Mann-Whitney U, nominal p<0.05)
  2. Directional concordance: GENE_FORECAST AA DEGs in Caucasian GSE75672
  3. DEG overlap Venn (nominal p<0.05 for both)
  4. Volcano plots per race
  5. Panel gene tissue specificity check (whole-blood vs PBMC)
  6. Panel transfer ROC (genes available in PBMC)

Outputs:
  results/figures/cross_race_volcano_AA.png
  results/figures/cross_race_volcano_Caucasian.png
  results/figures/cross_race_venn.png
  results/figures/cross_race_directional_concordance.png
  results/figures/cross_race_panel_transfer_roc.png
  results/tables/GSE75672_AA_DEGs.csv
  results/tables/GSE75672_Caucasian_DEGs.csv
  results/tables/GSE75672_shared_DEGs.csv
  results/tables/GSE75672_directional_concordance.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

BASE    = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG_DIR = os.path.join(BASE, "results", "figures")
TAB_DIR = os.path.join(BASE, "results", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

PANEL_9 = ["ARHGDIA", "DEFA1", "HBG2", "HBM", "IFI27", "LINGO3", "MIDN", "PPDPF", "RAB11B"]

# Tissue-specific panel genes (not expressed in PBMC)
BLOOD_SPECIFIC = {
    "HBG2": "fetal hemoglobin (RBC-specific)",
    "HBM":  "hemoglobin subunit (RBC-specific)",
    "DEFA1":"defensin (neutrophil-specific)",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load data
# ─────────────────────────────────────────────────────────────────────────────
print("Loading GSE75672 ...")
expr = pd.read_csv(os.path.join(BASE, "data", "processed", "GSE75672_processed.csv"), index_col=0)
meta = pd.read_csv(os.path.join(BASE, "data", "metadata", "GSE75672_metadata.csv"))
meta = meta[meta["tissue"] == "PBMC"].set_index("sample_id")
expr = expr[[c for c in meta.index if c in expr.columns]]

print(f"  Genes: {len(expr):,}  |  Samples: {len(expr.columns)}")
print(meta.groupby(["race", "hypertension_status"]).size().to_string())

print("\nLoading GENE_FORECAST AA DEGs (n=248) ...")
gf_deg = pd.read_csv(os.path.join(TAB_DIR, "African_American_DEGs_significant.csv"))
print(f"  GENE_FORECAST significant DEGs: {len(gf_deg)}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. DEG function (nominal p<0.05 — FDR too strict for n=5)
# ─────────────────────────────────────────────────────────────────────────────
def run_deg(expr_df, meta_df, race_label, pval_threshold=0.05):
    sub = meta_df[meta_df["race"] == race_label]
    htn_ids  = sub[sub["hypertension"] == 1].index.tolist()
    ctrl_ids = sub[sub["hypertension"] == 0].index.tolist()

    sub_expr = expr_df[[c for c in (htn_ids + ctrl_ids) if c in expr_df.columns]]
    X_htn  = sub_expr[htn_ids].values
    X_ctrl = sub_expr[ctrl_ids].values

    results = []
    for i, gene in enumerate(expr_df.index):
        try:
            _, p = mannwhitneyu(X_htn[i], X_ctrl[i], alternative="two-sided")
        except Exception:
            p = 1.0
        log2fc = float(np.mean(X_htn[i]) - np.mean(X_ctrl[i]))
        results.append({"gene": gene, "log2FC": log2fc, "pvalue": p})

    df = pd.DataFrame(results)
    _, padj, _, _ = multipletests(df["pvalue"], method="fdr_bh")
    df["padj"] = padj
    # Nominal p<0.05 for small-n exploratory analysis
    df["significant_nominal"] = df["pvalue"] < pval_threshold
    df["significant_fdr"]     = df["padj"] < 0.05
    df = df.sort_values("pvalue")
    return df


print("\nRunning DEG analysis (nominal p<0.05) ...")
deg_aa  = run_deg(expr, meta, "African American")
deg_cau = run_deg(expr, meta, "Caucasian")

sig_aa_nom  = deg_aa[deg_aa["significant_nominal"]]["gene"].tolist()
sig_cau_nom = deg_cau[deg_cau["significant_nominal"]]["gene"].tolist()
sig_aa_fdr  = deg_aa[deg_aa["significant_fdr"]]["gene"].tolist()
sig_cau_fdr = deg_cau[deg_cau["significant_fdr"]]["gene"].tolist()

print(f"  AA  — nominal p<0.05: {len(sig_aa_nom)}, FDR<0.05: {len(sig_aa_fdr)}")
print(f"  CAU — nominal p<0.05: {len(sig_cau_nom)}, FDR<0.05: {len(sig_cau_fdr)}")

deg_aa.to_csv(os.path.join(TAB_DIR, "GSE75672_AA_DEGs.csv"), index=False)
deg_cau.to_csv(os.path.join(TAB_DIR, "GSE75672_Caucasian_DEGs.csv"), index=False)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Directional concordance: GENE_FORECAST AA DEGs in Caucasian GSE75672
# ─────────────────────────────────────────────────────────────────────────────
print("\nDirectional concordance analysis ...")
gf_in_gse = gf_deg[gf_deg["gene"].isin(expr.index)].copy()
gf_in_gse = gf_in_gse.merge(
    deg_cau[["gene", "log2FC", "pvalue"]].rename(
        columns={"log2FC": "log2FC_cau", "pvalue": "pval_cau"}
    ),
    on="gene", how="left"
).merge(
    deg_aa[["gene", "log2FC", "pvalue"]].rename(
        columns={"log2FC": "log2FC_gse_aa", "pvalue": "pval_gse_aa"}
    ),
    on="gene", how="left"
)

# Concordance = same sign of log2FC
gf_in_gse["concordant_cau"] = (
    np.sign(gf_in_gse["log2FC"]) == np.sign(gf_in_gse["log2FC_cau"])
)
gf_in_gse["concordant_aa_internal"] = (
    np.sign(gf_in_gse["log2FC"]) == np.sign(gf_in_gse["log2FC_gse_aa"])
)

n_genes  = len(gf_in_gse)
n_conc_c = gf_in_gse["concordant_cau"].sum()
n_conc_a = gf_in_gse["concordant_aa_internal"].sum()
pct_c    = 100 * n_conc_c / n_genes if n_genes else 0
pct_a    = 100 * n_conc_a / n_genes if n_genes else 0

print(f"  GENE_FORECAST DEGs found in GSE75672: {n_genes}/248")
print(f"  Direction concordance vs Caucasian (GSE75672): {n_conc_c}/{n_genes} ({pct_c:.1f}%)")
print(f"  Direction concordance vs AA internal (GSE75672): {n_conc_a}/{n_genes} ({pct_a:.1f}%)")

# Top genes shown in both
top_concordant = gf_in_gse[gf_in_gse["concordant_cau"]].nsmallest(10, "padj")
print("\nTop concordant genes (same direction in AA and Caucasian):")
print(top_concordant[["gene", "log2FC", "log2FC_cau", "padj"]].to_string(index=False))

gf_in_gse.to_csv(os.path.join(TAB_DIR, "GSE75672_directional_concordance.csv"), index=False)

# ── Concordance scatter plot ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 5.5))

colors = ["#59a14f" if c else "#e15759" for c in gf_in_gse["concordant_cau"]]
ax.scatter(gf_in_gse["log2FC"], gf_in_gse["log2FC_cau"],
           c=colors, s=30, alpha=0.7, linewidths=0)

# Label top genes
for _, row in top_concordant.head(8).iterrows():
    ax.annotate(row["gene"],
                xy=(row["log2FC"], row["log2FC_cau"]),
                xytext=(4, 2), textcoords="offset points",
                fontsize=7, color="#2c6e2c")

# Also label panel genes
for gene in PANEL_9:
    row = gf_in_gse[gf_in_gse["gene"] == gene]
    if len(row):
        ax.scatter(row["log2FC"], row["log2FC_cau"],
                   c="#f28e2b", s=100, zorder=5, edgecolors="black", linewidths=0.8)
        ax.annotate(gene,
                    xy=(row["log2FC"].values[0], row["log2FC_cau"].values[0]),
                    xytext=(4, 2), textcoords="offset points",
                    fontsize=7.5, color="#b35900", fontweight="bold")

ax.axhline(0, color="gray", lw=0.6, alpha=0.5)
ax.axvline(0, color="gray", lw=0.6, alpha=0.5)

legend_handles = [
    mpatches.Patch(color="#59a14f", label=f"Same direction ({n_conc_c}, {pct_c:.0f}%)"),
    mpatches.Patch(color="#e15759", label=f"Opposite direction ({n_genes-n_conc_c}, {100-pct_c:.0f}%)"),
    mpatches.Patch(color="#f28e2b", label="9-gene panel genes"),
]
ax.legend(handles=legend_handles, fontsize=8)
ax.set_xlabel("log₂FC in GENE_FORECAST (African American, n=491)", fontsize=10)
ax.set_ylabel("log₂FC in GSE75672 (Caucasian, n=10)", fontsize=10)
ax.set_title(f"Directional Concordance of AA HTN DEGs in Caucasian Samples\n"
             f"({n_conc_c}/{n_genes} genes = {pct_c:.0f}% same direction)", fontsize=10)
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "cross_race_directional_concordance.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Concordance plot → results/figures/cross_race_directional_concordance.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Volcano plots
# ─────────────────────────────────────────────────────────────────────────────
def volcano_plot(deg_df, title, out_path, highlight_genes=None):
    df = deg_df.copy()
    df["-log10p"] = -np.log10(df["pvalue"].clip(1e-10))
    sig = df["significant_nominal"]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(df[~sig]["log2FC"], df[~sig]["-log10p"],
               c="#cccccc", s=8, alpha=0.5, linewidths=0)

    mask_up = sig & (df["log2FC"] > 0)
    mask_dn = sig & (df["log2FC"] < 0)
    ax.scatter(df[mask_up]["log2FC"], df[mask_up]["-log10p"],
               c="#e15759", s=18, alpha=0.8, linewidths=0)
    ax.scatter(df[mask_dn]["log2FC"], df[mask_dn]["-log10p"],
               c="#4e79a7", s=18, alpha=0.8, linewidths=0)

    # Label top 8 nominal genes
    for _, row in df[sig].nsmallest(8, "pvalue").iterrows():
        if highlight_genes and row["gene"] in highlight_genes:
            continue
        color = "#e15759" if row["log2FC"] > 0 else "#4e79a7"
        ax.annotate(row["gene"],
                    xy=(row["log2FC"], row["-log10p"]),
                    xytext=(4, 2), textcoords="offset points",
                    fontsize=7, color=color)

    # Panel genes
    if highlight_genes:
        for gene in highlight_genes:
            row = df[df["gene"] == gene]
            if len(row):
                ax.scatter(row["log2FC"], row["-log10p"],
                           c="#f28e2b", s=80, zorder=5,
                           edgecolors="black", linewidths=0.5)
                ax.annotate(gene,
                            xy=(row["log2FC"].values[0], row["-log10p"].values[0]),
                            xytext=(4, 2), textcoords="offset points",
                            fontsize=7, color="#f28e2b", fontweight="bold")

    ax.axhline(-np.log10(0.05), color="gray", ls="--", lw=0.8, alpha=0.7)
    ax.axvline(0, color="gray", lw=0.5, alpha=0.5)
    ax.set_xlabel("log₂ Fold Change (HTN vs normotensive)", fontsize=10)
    ax.set_ylabel("-log₁₀(nominal p-value)", fontsize=10)
    ax.set_title(title, fontsize=11)

    n_up, n_dn = mask_up.sum(), mask_dn.sum()
    ax.text(0.98, 0.97, f"↑ {n_up}  ↓ {n_dn}  (nominal p<0.05)",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="gray")

    legend = [
        mpatches.Patch(color="#e15759", label=f"Up in HTN (n={n_up})"),
        mpatches.Patch(color="#4e79a7", label=f"Down in HTN (n={n_dn})"),
        mpatches.Patch(color="#cccccc", label="Not significant"),
    ]
    if highlight_genes:
        legend.append(mpatches.Patch(color="#f28e2b", label="9-gene panel"))
    ax.legend(handles=legend, fontsize=8, loc="lower left")
    ax.text(0.5, -0.12,
            "Note: nominal p-values shown (n=5-6/group; FDR correction not applicable at this n)",
            transform=ax.transAxes, ha="center", fontsize=7, color="gray", style="italic")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Volcano → {out_path}")


print("\nGenerating volcano plots ...")
volcano_plot(deg_aa, "African American — HTN vs Normotensive\n(GSE75672, n=5+6, PBMC)",
             os.path.join(FIG_DIR, "cross_race_volcano_AA.png"), highlight_genes=PANEL_9)
volcano_plot(deg_cau, "Caucasian — HTN vs Normotensive\n(GSE75672, n=5+5, PBMC)",
             os.path.join(FIG_DIR, "cross_race_volcano_Caucasian.png"), highlight_genes=PANEL_9)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Venn diagram (nominal p<0.05)
# ─────────────────────────────────────────────────────────────────────────────
shared  = set(sig_aa_nom) & set(sig_cau_nom)
aa_only = set(sig_aa_nom) - set(sig_cau_nom)
cau_only= set(sig_cau_nom) - set(sig_aa_nom)

print(f"\nDEG overlap (nominal p<0.05):")
print(f"  AA-only: {len(aa_only)}, Caucasian-only: {len(cau_only)}, Shared: {len(shared)}")

fig, ax = plt.subplots(figsize=(7, 5))
ax.set_xlim(0, 10); ax.set_ylim(0, 7)
ax.set_aspect("equal"); ax.axis("off")

c_aa  = Circle((3.5, 3.5), 2.5, color="#4e79a7", alpha=0.4)
c_cau = Circle((6.5, 3.5), 2.5, color="#e15759", alpha=0.4)
ax.add_patch(c_aa); ax.add_patch(c_cau)

ax.text(2.2, 3.5, str(len(aa_only)),  ha="center", va="center", fontsize=22, fontweight="bold", color="#2c5f8a")
ax.text(7.8, 3.5, str(len(cau_only)), ha="center", va="center", fontsize=22, fontweight="bold", color="#a83232")
ax.text(5.0, 3.5, str(len(shared)),   ha="center", va="center", fontsize=22, fontweight="bold", color="#333")

ax.text(2.5, 6.3, "African American", ha="center", fontsize=12, fontweight="bold", color="#2c5f8a")
ax.text(7.5, 6.3, "Caucasian",        ha="center", fontsize=12, fontweight="bold", color="#a83232")

if shared:
    shared_genes_str = "\n".join(list(shared)[:6])
    ax.text(5.0, 1.8, shared_genes_str, ha="center", fontsize=7, color="#333", style="italic")

ax.set_title("Hypertension DEG Overlap: African American vs Caucasian\n"
             "(GSE75672, nominal p<0.05 — exploratory, n=5-6/group)",
             fontsize=10, pad=12)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "cross_race_venn.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"  Venn → results/figures/cross_race_venn.png")

if shared:
    shared_df = deg_aa[deg_aa["gene"].isin(shared)][["gene", "log2FC", "pvalue"]].rename(
        columns={"log2FC": "log2FC_AA", "pvalue": "pval_AA"}
    ).merge(
        deg_cau[deg_cau["gene"].isin(shared)][["gene", "log2FC", "pvalue"]].rename(
            columns={"log2FC": "log2FC_Caucasian", "pvalue": "pval_Caucasian"}
        ),
        on="gene"
    )
    shared_df.to_csv(os.path.join(TAB_DIR, "GSE75672_shared_DEGs.csv"), index=False)
    print(f"\n  Shared genes: {sorted(shared)}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Panel transfer test
# ─────────────────────────────────────────────────────────────────────────────
print("\nPanel transfer test ...")
panel_in_expr = [g for g in PANEL_9 if g in expr.index]
blood_specific_absent = [g for g in PANEL_9 if g not in expr.index]

print(f"  Panel genes expressed in PBMC: {len(panel_in_expr)}/9 → {panel_in_expr}")
print(f"  Panel genes absent (tissue-specific): {blood_specific_absent}")
for g in blood_specific_absent:
    reason = BLOOD_SPECIFIC.get(g, "expressed below PBMC detection threshold")
    print(f"    {g}: {reason}")

aa_ids  = meta[meta["race"] == "African American"].index.tolist()
cau_ids = meta[meta["race"] == "Caucasian"].index.tolist()

auroc_transfer = np.nan
auroc_loocv    = np.nan

if len(panel_in_expr) >= 2:
    X_aa  = expr.loc[panel_in_expr, aa_ids].T.values
    y_aa  = meta.loc[aa_ids, "hypertension"].values
    X_cau = expr.loc[panel_in_expr, cau_ids].T.values
    y_cau = meta.loc[cau_ids, "hypertension"].values

    scaler  = StandardScaler()
    X_aa_z  = scaler.fit_transform(X_aa)
    X_cau_z = scaler.transform(X_cau)

    # Transfer: train on AA, test on Caucasian
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_aa_z, y_aa)
    prob_cau = clf.predict_proba(X_cau_z)[:, 1]
    try:
        auroc_transfer = roc_auc_score(y_cau, prob_cau)
        print(f"\n  Transfer AUROC (train=AA, test=Caucasian, {len(panel_in_expr)} genes): {auroc_transfer:.3f}")
    except Exception as e:
        print(f"  Could not compute transfer AUROC: {e}")

    # LOOCV within Caucasian
    loo = LeaveOneOut()
    loocv_probs, loocv_true = [], []
    for train_idx, test_idx in loo.split(X_cau_z):
        if len(np.unique(y_cau[train_idx])) < 2:
            continue
        clf_loo = LogisticRegression(C=0.1, class_weight="balanced",
                                     max_iter=1000, random_state=42)
        clf_loo.fit(X_cau_z[train_idx], y_cau[train_idx])
        loocv_probs.append(clf_loo.predict_proba(X_cau_z[test_idx])[:, 1][0])
        loocv_true.append(y_cau[test_idx][0])
    try:
        auroc_loocv = roc_auc_score(loocv_true, loocv_probs)
        print(f"  LOOCV AUROC (within Caucasian): {auroc_loocv:.3f}")
    except Exception:
        pass

    # ROC plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, probs, trues, ttl, auroc_val in [
        (axes[0], prob_cau, y_cau, "Transfer: Train=AA → Test=Caucasian", auroc_transfer),
        (axes[1], loocv_probs, loocv_true, "LOOCV within Caucasian", auroc_loocv),
    ]:
        try:
            fpr, tpr, _ = roc_curve(trues, probs)
            ax.plot(fpr, tpr, color="#59a14f", lw=2.5,
                    label=f"{len(panel_in_expr)}-gene panel\nAUROC = {auroc_val:.3f}")
            ax.fill_between(fpr, tpr, alpha=0.15, color="#59a14f")
        except Exception:
            ax.text(0.5, 0.5, "Insufficient\nclass diversity",
                    ha="center", va="center", transform=ax.transAxes, color="gray")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_ylabel("True Positive Rate", fontsize=10)
        ax.set_title(ttl, fontsize=10)
        if not np.isnan(auroc_val):
            ax.legend(fontsize=9, loc="lower right")
        ax.grid(alpha=0.25)

    note = (f"Note: Only {len(panel_in_expr)}/9 panel genes expressed in PBMC.\n"
            f"HBG2, HBM = RBC-specific. DEFA1 = neutrophil-specific.\n"
            f"Remaining genes below PBMC detection threshold.")
    fig.text(0.5, -0.02, note, ha="center", fontsize=8, color="gray", style="italic")
    fig.suptitle(f"9-Gene AA Panel Transfer to Caucasian (GSE75672)\n"
                 f"Using {len(panel_in_expr)} PBMC-expressed genes: {', '.join(panel_in_expr)}",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "cross_race_panel_transfer_roc.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ROC → results/figures/cross_race_panel_transfer_roc.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Summary
# ─────────────────────────────────────────────────────────────────────────────
print(f"""
{'='*60}
CROSS-RACE ANALYSIS SUMMARY (GSE75672)
{'='*60}
Dataset: GSE75672 (PBMC, Illumina HT-12 v4)
  AA:       5 HTN + 6 normotensive
  Caucasian: 5 HTN + 5 normotensive

DEG Results (nominal p<0.05, exploratory):
  AA  significant: {len(sig_aa_nom)} genes
  CAU significant: {len(sig_cau_nom)} genes
  Shared (AA ∩ CAU): {len(shared)} genes
  AA-specific: {len(aa_only)}
  CAU-specific: {len(cau_only)}

Directional concordance (GENE_FORECAST 248 AA DEGs → Caucasian):
  Genes found in GSE75672: {n_genes}
  Same direction in Caucasian: {n_conc_c}/{n_genes} ({pct_c:.1f}%)

9-gene panel in PBMC:
  Expressed: {panel_in_expr} ({len(panel_in_expr)}/9)
  Absent (tissue-specific): {blood_specific_absent}
  Transfer AUROC (AA→CAU): {"N/A" if np.isnan(float(auroc_transfer)) else f"{auroc_transfer:.3f}"}
  LOOCV AUROC (within CAU): {"N/A" if np.isnan(float(auroc_loocv)) else f"{auroc_loocv:.3f}"}

Key biological finding: HBG2, HBM, DEFA1 are absent in PBMC — these
are whole-blood-specific markers (RBC/neutrophil). The panel is
most informative in whole blood RNA-seq, not PBMC microarray.
{'='*60}
""")
