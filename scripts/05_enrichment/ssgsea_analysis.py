"""
3. Single-Sample GSEA (ssGSEA) — per-sample pathway activity scores.

Assigns a pathway enrichment score to every individual sample.
Compares pathway scores between HTN vs control, and across ancestries.

Gene sets: MSigDB Hallmark (50 well-curated pathways)

Output:
  results/tables/ssgsea_scores.csv          — score per sample per pathway
  results/tables/ssgsea_htn_vs_ctrl.csv     — pathway comparison HTN vs ctrl
  results/figures/ssgsea_heatmap.png        — pathway × sample heatmap
  results/figures/ssgsea_boxplots.png       — top differential pathways
"""

import os, logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
import gseapy as gp

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

CMAP_HTN = {
    "Hypertensive": 1, "Normotensive": 0,
    "hypertensive patient": 1, "healthy": 0,
    "resistant hypertension": 1,
    "HYPERTENSION": 1, "NO_HYPERTENSION": 0,
    "hypertensive": 1, "control": 0,
    0: 0, 1: 1, "0": 0, "1": 1,
}

ANCESTRY_COLORS = {
    "African American": "#4e79a7",
    "Chinese":          "#e15759",
    "European":         "#59a14f",
    "Caucasian":        "#f28e2b",
}


def load_merged():
    expr = pd.read_csv(os.path.join(PROC_DIR, "merged_v3_blood_HTN_expression.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(META_DIR,  "merged_v3_blood_HTN_metadata.csv"))
    if "sample_id" in meta.columns:
        meta = meta.set_index("sample_id")
    shared = expr.columns.intersection(meta.index)
    return expr[shared], meta.loc[shared]


def resolve_htn(meta):
    y = meta["hypertension_bin"].map(CMAP_HTN).fillna(
        meta["hypertension_bin"].astype(str).map(
            lambda v: 1 if "hypert" in v.lower()
            else (0 if any(k in v.lower() for k in ["norm","health","control"]) else np.nan)
        )
    )
    return y


def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    log.info("Loading merged expression ...")
    expr, meta = load_merged()
    log.info(f"Expression: {expr.shape}")

    # Drop rows with non-gene-symbol index
    expr = expr[~expr.index.astype(str).str.startswith("ENSG")]
    expr = expr[~expr.index.astype(str).str.startswith("ILMN")]
    expr = expr[~expr.index.duplicated(keep="first")]
    log.info(f"After filtering: {expr.shape[0]} genes")

    # ── ssGSEA ────────────────────────────────────────────────────────────────
    log.info("Running ssGSEA (MSigDB Hallmark) ...")
    ss = gp.ssgsea(
        data       = expr,
        gene_sets  = "MSigDB_Hallmark_2020",
        outdir     = None,
        no_plot    = True,
        threads    = 4,
        verbose    = False,
    )
    raw = ss.res2d   # long-format in gseapy ≥1.1: cols = Name, Term, ES, NES (or similar)

    # Normalise column names (gseapy versions differ)
    raw.columns = [c.strip() for c in raw.columns]
    name_col  = next((c for c in raw.columns if c.lower() in ("name", "sample")), raw.columns[0])
    term_col  = next((c for c in raw.columns if c.lower() == "term"),              raw.columns[1])
    score_col = next((c for c in raw.columns if c.lower() in ("nes", "es")),       raw.columns[2])

    # Pivot to samples × pathways matrix
    scores_T = raw.pivot_table(index=name_col, columns=term_col,
                                values=score_col, aggfunc="mean")
    scores_T.index.name = "sample_id"

    out_scores = os.path.join(TABLE_DIR, "ssgsea_scores.csv")
    scores_T.to_csv(out_scores)
    log.info(f"Scores → {out_scores}  shape: {scores_T.shape}")

    # ── Statistical comparison: HTN vs ctrl ───────────────────────────────────
    htn = resolve_htn(meta)
    valid = htn.dropna().index
    htn_valid = htn.loc[valid]
    scores_valid = scores_T.loc[scores_T.index.intersection(valid)]

    htn_idx  = htn_valid[htn_valid == 1].index
    ctrl_idx = htn_valid[htn_valid == 0].index

    rows = []
    for pathway in scores_valid.columns:
        htn_s  = scores_valid.loc[scores_valid.index.intersection(htn_idx),  pathway].dropna()
        ctrl_s = scores_valid.loc[scores_valid.index.intersection(ctrl_idx), pathway].dropna()
        if len(htn_s) < 3 or len(ctrl_s) < 3:
            continue
        stat, pval = stats.mannwhitneyu(htn_s, ctrl_s, alternative="two-sided")
        diff = htn_s.mean() - ctrl_s.mean()
        rows.append({
            "pathway":    pathway,
            "mean_HTN":   round(htn_s.mean(), 4),
            "mean_ctrl":  round(ctrl_s.mean(), 4),
            "diff":       round(diff, 4),
            "pval":       pval,
        })

    df_stat = pd.DataFrame(rows)
    _, padj, _, _ = multipletests(df_stat["pval"], method="fdr_bh")
    df_stat["padj"] = padj
    df_stat["-log10padj"] = -np.log10(df_stat["padj"].clip(1e-10, 1))
    df_stat = df_stat.sort_values("padj")

    out_stat = os.path.join(TABLE_DIR, "ssgsea_htn_vs_ctrl.csv")
    df_stat.to_csv(out_stat, index=False)
    log.info(f"Comparison → {out_stat}")

    sig = df_stat[df_stat["padj"] < 0.05]
    log.info(f"\nSignificant pathways (FDR<0.05): {len(sig)}")
    log.info(f"\nTop 10 pathways:")
    for _, r in df_stat.head(10).iterrows():
        direction = "↑HTN" if r["diff"] > 0 else "↓HTN"
        log.info(f"  {direction}  {r['pathway'][:55]:55s}  "
                 f"padj={r['padj']:.3e}  diff={r['diff']:+.3f}")

    # ── Heatmap: top pathways × samples ───────────────────────────────────────
    top_paths = df_stat.head(30)["pathway"].tolist()
    heat_data = scores_T[top_paths]

    # Sort samples by ancestry then HTN
    meta_aligned = meta.loc[heat_data.index.intersection(meta.index)]
    meta_aligned = meta_aligned.sort_values(["ancestry", "hypertension_bin"])
    heat_data    = heat_data.loc[meta_aligned.index]

    fig, ax = plt.subplots(figsize=(max(12, len(heat_data) * 0.06), 10))
    vmax = heat_data.abs().quantile(0.95).max()
    im = ax.imshow(heat_data.T.values, cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_yticks(range(len(top_paths)))
    ax.set_yticklabels([p[:50] for p in top_paths], fontsize=7)
    ax.set_xticks([])
    ax.set_xlabel(f"Samples (n={len(heat_data)}, sorted by ancestry → HTN status)", fontsize=8)
    ax.set_title("ssGSEA Pathway Activity — MSigDB Hallmark\n"
                 "(top 30 pathways by HTN vs control FDR, red=high activity)", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.01, pad=0.02, label="ssGSEA score")

    # Ancestry color bar at top
    anc_colors = [ANCESTRY_COLORS.get(a, "#aaaaaa")
                  for a in meta_aligned["ancestry"].fillna("Unknown")]
    ax2 = ax.inset_axes([0, 1.01, 1, 0.025])
    ax2.imshow([[(int(c[1:3],16)/255, int(c[3:5],16)/255, int(c[5:7],16)/255)
                 for c in anc_colors]], aspect="auto")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("Ancestry", fontsize=7, pad=2)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "ssgsea_heatmap.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Heatmap → {FIG_DIR}/ssgsea_heatmap.png")

    # ── Boxplots: top 9 differential pathways ─────────────────────────────────
    top9 = df_stat.head(9)["pathway"].tolist()
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, path in zip(axes.flat, top9):
        htn_s  = scores_valid.loc[scores_valid.index.intersection(htn_idx),  path].dropna()
        ctrl_s = scores_valid.loc[scores_valid.index.intersection(ctrl_idx), path].dropna()
        ax.boxplot([ctrl_s, htn_s], labels=["Control", "HTN"],
                   patch_artist=True,
                   boxprops=dict(facecolor="#aec7e8", alpha=0.7),
                   medianprops=dict(color="black", linewidth=2))
        stat_row = df_stat[df_stat["pathway"] == path].iloc[0]
        ax.set_title(f"{path[:40]}\npadj={stat_row['padj']:.3e}", fontsize=7.5)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("ssGSEA — Top Differential Hallmark Pathways\n"
                 "HTN vs Control (all ancestries combined)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "ssgsea_boxplots.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Boxplots → {FIG_DIR}/ssgsea_boxplots.png")
    log.info("\nDone.")


if __name__ == "__main__":
    main()
