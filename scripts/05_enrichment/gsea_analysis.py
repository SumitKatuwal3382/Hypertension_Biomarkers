"""
GSEA (Gene Set Enrichment Analysis) using pre-ranked gene lists.

Unlike g:Profiler (ORA), GSEA uses ALL genes ranked by their differential
expression score — not just the significant ones. This gives more statistical
power and avoids arbitrary p-value cutoffs.

Ranking metric: sign(log2FC) × -log10(p-value)
  → positive = upregulated in HTN
  → negative = downregulated in HTN

Gene sets used:
  - KEGG_2021_Human
  - GO_Biological_Process_2023
  - MSigDB Hallmark (h.all)

Output per ancestry:
  results/tables/gsea_{ancestry}_results.csv
  results/figures/gsea_{ancestry}_dotplot.png
  results/figures/gsea_{ancestry}_enrichment_plot.png  (top hit)

Combined:
  results/tables/gsea_summary.csv
  results/figures/gsea_comparison_heatmap.png
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gseapy as gp

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR,   exist_ok=True)

GENE_SETS  = ["KEGG_2021_Human", "GO_Biological_Process_2023", "MSigDB_Hallmark_2020"]
FDR_THRESH = 0.25     # standard GSEA threshold (more lenient than ORA's 0.05)

ANCESTRY_CONFIGS = {
    "African_American": {
        "label": "African American",
        "deg":   "African_American_DEGs_all.csv",
        "color": "#4e79a7",
        "reliable": True,
    },
    "Chinese": {
        "label": "Chinese",
        "deg":   "Chinese_DEGs_all.csv",
        "color": "#e15759",
        "reliable": False,
    },
    "European": {
        "label": "European",
        "deg":   "European_DEGs_all.csv",
        "color": "#59a14f",
        "reliable": False,
    },
    "Caucasian": {
        "label": "Caucasian",
        "deg":   "Caucasian_DEGs_all.csv",
        "color": "#f28e2b",
        "reliable": False,
    },
}


def build_rnk(ancestry_key: str, cfg: dict) -> pd.Series:
    """Build pre-ranked gene list: score = sign(log2FC) × -log10(pval)."""
    path = os.path.join(TABLE_DIR, cfg["deg"])
    df   = pd.read_csv(path)

    # Drop Ensembl/probe IDs and empty names
    df = df[df["gene"].notna()]
    df = df[~df["gene"].astype(str).str.startswith("ENSG")]
    df = df[~df["gene"].astype(str).str.startswith("ILMN")]
    df = df[df["gene"].astype(str).str.len() > 1]

    # Ranking metric
    df["score"] = (np.sign(df["log2FC"]) *
                   -np.log10(df["pval"].clip(1e-300, 1)))

    # Deduplicate — keep highest |score| per gene symbol
    df = (df.sort_values("score", key=abs, ascending=False)
            .drop_duplicates("gene"))

    rnk = df.set_index("gene")["score"].sort_values(ascending=False)
    log.info(f"  Ranked list: {len(rnk)} genes  "
             f"top={rnk.index[0]} ({rnk.iloc[0]:.2f})  "
             f"bottom={rnk.index[-1]} ({rnk.iloc[-1]:.2f})")
    return rnk


def run_gsea(rnk: pd.Series, label: str) -> pd.DataFrame:
    all_results = []
    for gs in GENE_SETS:
        log.info(f"  Running prerank GSEA: {gs} ...")
        try:
            pre = gp.prerank(
                rnk            = rnk,
                gene_sets      = gs,
                threads        = 4,
                min_size       = 10,
                max_size       = 500,
                permutation_num= 1000,
                outdir         = None,
                seed           = 42,
                verbose        = False,
            )
            res = pre.res2d.copy()
            res["gene_set_library"] = gs
            all_results.append(res)
            sig = res[res["FDR q-val"] < FDR_THRESH]
            log.info(f"    FDR<{FDR_THRESH}: {len(sig)} terms")
        except Exception as e:
            log.warning(f"    Failed ({gs}): {e}")

    if not all_results:
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)
    combined["ancestry"] = label
    combined["-log10FDR"] = -np.log10(combined["FDR q-val"].clip(1e-10, 1))
    return combined


def gsea_dotplot(df: pd.DataFrame, label: str, color: str,
                 out_path: str, top_n: int = 20):
    if df.empty:
        return

    sig = df[df["FDR q-val"] < FDR_THRESH].copy()
    if sig.empty:
        sig = df.nsmallest(min(10, len(df)), "FDR q-val")
        sig["_note"] = "no FDR-sig terms"

    # Top terms by NES absolute value, one per library
    top = (sig.sort_values("NES", key=abs, ascending=False)
              .drop_duplicates("Term")
              .head(top_n))

    fig, ax = plt.subplots(figsize=(10, max(5, len(top) * 0.42 + 1.5)))

    lib_colors = {
        "KEGG_2021_Human":                "#e15759",
        "GO_Biological_Process_2023":     "#4e79a7",
        "MSigDB_Hallmark_2020":           "#59a14f",
    }
    c_list = [lib_colors.get(l, "#999") for l in top["gene_set_library"]]

    def parse_tag(v):
        v = str(v).strip().rstrip("%")
        if "/" in v:          # e.g. "18/31"
            a, b = v.split("/")
            return float(a) / float(b) * 100
        try:
            return float(v)
        except Exception:
            return 20.0

    dot_sizes = top["Tag %"].apply(parse_tag) * 8

    sc = ax.scatter(
        top["NES"],
        range(len(top)),
        s=dot_sizes,
        c=c_list,
        alpha=0.85, edgecolors="white", linewidths=0.5
    )

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(
        [t[:65] + "…" if len(t) > 65 else t for t in top["Term"]],
        fontsize=7.5
    )
    ax.axvline(0, color="gray", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Normalized Enrichment Score (NES)", fontsize=9)
    ax.set_title(f"GSEA — {label} Hypertension\n"
                 f"(FDR<{FDR_THRESH}, ranked by |NES|)", fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)

    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(color=v, label=k.split("_")[0])
               for k, v in lib_colors.items()]
    ax.legend(handles=handles, title="Gene set", fontsize=8,
              bbox_to_anchor=(1.01, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  GSEA dot plot → {out_path}")


def comparison_heatmap(all_results: dict, out_path: str, top_n: int = 25):
    """NES heatmap for terms appearing in ≥2 ancestries."""
    top_terms = set()
    for label, df in all_results.items():
        if df.empty:
            continue
        sig = df[df["FDR q-val"] < FDR_THRESH]
        if sig.empty:
            sig = df.nsmallest(5, "FDR q-val")
        top_terms.update(sig.nlargest(top_n, "-log10FDR")["Term"].tolist())

    if not top_terms:
        return

    mat = {}
    for label, df in all_results.items():
        row = {}
        for t in top_terms:
            m = df[df["Term"] == t]
            row[t] = m["NES"].values[0] if len(m) else 0.0
        mat[label] = row

    heat = pd.DataFrame(mat).T.fillna(0)
    heat = heat.loc[:, (heat != 0).sum() >= 2]
    if heat.empty:
        return
    heat = heat[heat.abs().max(axis=0).nlargest(min(top_n, len(heat.columns))).index]

    fig, ax = plt.subplots(figsize=(max(10, len(heat.columns) * 0.7),
                                    max(4, len(heat) * 0.8)))
    vmax = max(2.0, heat.abs().max().max())
    im = ax.imshow(heat.values.astype(float), cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels([t[:50] + "…" if len(t) > 50 else t
                        for t in heat.columns],
                       rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels(heat.index, fontsize=9)
    ax.set_title("GSEA — Cross-Ancestry NES Heatmap\n"
                 "(red = enriched in HTN, blue = depleted)", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label="NES")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Comparison heatmap → {out_path}")


def main():
    all_results = {}
    all_rows    = []

    for ancestry_key, cfg in ANCESTRY_CONFIGS.items():
        log.info(f"\n{'='*55}\n  {cfg['label']}\n{'='*55}")

        try:
            rnk = build_rnk(ancestry_key, cfg)
        except Exception as e:
            log.error(f"  Failed to build ranked list: {e}")
            continue

        df = run_gsea(rnk, cfg["label"])
        all_results[cfg["label"]] = df

        if not df.empty:
            out_csv = os.path.join(TABLE_DIR, f"gsea_{ancestry_key}_results.csv")
            df.to_csv(out_csv, index=False)
            log.info(f"  Full table → {out_csv}")

            # Top hits per library
            for lib in GENE_SETS:
                sub = df[(df["gene_set_library"] == lib) &
                         (df["FDR q-val"] < FDR_THRESH)].nlargest(5, "-log10FDR")
                if not sub.empty:
                    log.info(f"\n  Top {lib.split('_')[0]}:")
                    for _, r in sub.iterrows():
                        log.info(f"    NES={r['NES']:+.2f}  FDR={r['FDR q-val']:.3f}"
                                 f"  {r['Term'][:60]}")

            gsea_dotplot(df, cfg["label"], cfg["color"],
                         os.path.join(FIG_DIR, f"gsea_{ancestry_key}_dotplot.png"))
            all_rows.append(df)

    if all_rows:
        summary = pd.concat(all_rows, ignore_index=True)
        summary.to_csv(os.path.join(TABLE_DIR, "gsea_summary.csv"), index=False)
        comparison_heatmap(all_results,
                           os.path.join(FIG_DIR, "gsea_comparison_heatmap.png"))

    log.info("\nDone.")


if __name__ == "__main__":
    main()
