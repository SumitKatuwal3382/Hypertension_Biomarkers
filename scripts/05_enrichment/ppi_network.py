"""
Protein-Protein Interaction (PPI) network for final biomarker panel genes.

Queries STRING database API (v12) for interaction scores between panel genes,
builds a network with NetworkX, and visualizes:
  - Node size  = per-gene AUROC (diagnostic value)
  - Node color = ancestry
  - Edge width = STRING interaction confidence score
  - Hub genes  = labeled prominently

Also builds a cross-ancestry network combining all panel genes to show
how genes from different ancestry panels connect to each other.

Output:
  results/figures/ppi_{ancestry}.png          — per-ancestry network
  results/figures/ppi_combined.png            — all panel genes together
  results/tables/ppi_interactions.csv         — raw STRING interactions
"""

import os
import time
import logging
import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import urllib.request
import urllib.parse

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")

STRING_API   = "https://string-db.org/api/json/network"
STRING_SCORE = 400    # minimum combined interaction score (0–1000)
SPECIES      = 9606   # Homo sapiens

ANCESTRY_COLORS = {
    "African American": "#4e79a7",
    "Chinese":          "#e15759",
    "European":         "#59a14f",
    "Caucasian":        "#f28e2b",
    "shared":           "#9467bd",
}


def query_string(genes: list[str], score: int = STRING_SCORE) -> pd.DataFrame:
    """Query STRING API and return interaction table."""
    if not genes:
        return pd.DataFrame()

    params = urllib.parse.urlencode({
        "identifiers":    "%0d".join(genes),
        "species":        SPECIES,
        "required_score": score,
        "caller_identity": "hypertension_biomarker_study",
    })
    url = f"{STRING_API}?{params}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        if not data:
            return pd.DataFrame()
        return pd.DataFrame(data)
    except Exception as e:
        log.warning(f"  STRING API error: {e}")
        return pd.DataFrame()


def build_graph(interactions: pd.DataFrame,
                gene_auroc: dict,
                gene_ancestry: dict) -> nx.Graph:
    G = nx.Graph()

    if interactions.empty:
        # Add isolated nodes so genes still appear
        for g, anc in gene_ancestry.items():
            G.add_node(g, ancestry=anc, auroc=gene_auroc.get(g, 0.55))
        return G

    for _, row in interactions.iterrows():
        g1 = row.get("preferredName_A", row.get("stringId_A", "?"))
        g2 = row.get("preferredName_B", row.get("stringId_B", "?"))
        score = float(row.get("score", 0))

        for g in [g1, g2]:
            if g not in G:
                G.add_node(g,
                           ancestry=gene_ancestry.get(g, "unknown"),
                           auroc=gene_auroc.get(g, 0.55))
        G.add_edge(g1, g2, weight=score)

    # Add panel genes that STRING didn't return (isolated)
    for g, anc in gene_ancestry.items():
        if g not in G:
            G.add_node(g, ancestry=anc, auroc=gene_auroc.get(g, 0.55))

    return G


def draw_network(G: nx.Graph, title: str, out_path: str,
                 min_edge_weight: float = 0.4):
    if len(G.nodes) == 0:
        log.warning(f"  Empty graph — skipping {out_path}")
        return

    fig, ax = plt.subplots(figsize=(12, 10))

    # Filter weak edges for layout clarity
    edges   = [(u, v) for u, v, d in G.edges(data=True)
                if d.get("weight", 0) >= min_edge_weight]
    weights = [G[u][v]["weight"] for u, v in edges]

    # Layout
    if len(edges) > 0:
        layout = nx.spring_layout(G, weight="weight", seed=42, k=2.0)
    else:
        layout = nx.circular_layout(G)

    # Node properties
    node_colors = [ANCESTRY_COLORS.get(G.nodes[n].get("ancestry", "unknown"), "#aec7e8")
                   for n in G.nodes]
    node_sizes  = [max(200, G.nodes[n].get("auroc", 0.55) * 1200)
                   for n in G.nodes]
    node_degrees = dict(G.degree())

    # Draw edges
    if edges:
        nx.draw_networkx_edges(
            G, layout, edgelist=edges, ax=ax,
            width=[w * 3 for w in weights],
            alpha=0.45, edge_color="#aaaaaa"
        )

    # Draw nodes
    nx.draw_networkx_nodes(
        G, layout, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.90
    )

    # Labels — always show all, larger font for hubs
    hub_degree = sorted(node_degrees.values(), reverse=True)
    hub_thresh = hub_degree[min(4, len(hub_degree)-1)] if hub_degree else 0

    for node, (x, y) in layout.items():
        is_hub = node_degrees[node] >= hub_thresh and hub_thresh > 0
        ax.text(x, y, node,
                fontsize=9 if is_hub else 7,
                fontweight="bold" if is_hub else "normal",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15",
                          facecolor="white", alpha=0.6, linewidth=0))

    # Legend: ancestry colors
    handles = [mpatches.Patch(color=v, label=k)
               for k, v in ANCESTRY_COLORS.items()
               if k in nx.get_node_attributes(G, "ancestry").values()]
    ax.legend(handles=handles, title="Ancestry", fontsize=8,
              bbox_to_anchor=(1.01, 1), loc="upper left")

    ax.set_title(title, fontsize=10, pad=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Network → {out_path}")


def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    # Load panel and per-gene AUROC
    panel_df = pd.read_csv(os.path.join(TABLE_DIR, "final_biomarker_panel.csv"))

    auroc_path = os.path.join(TABLE_DIR, "per_gene_auc.csv")
    if os.path.exists(auroc_path):
        auroc_df = pd.read_csv(auroc_path).set_index("gene")["auroc"].to_dict()
    else:
        auroc_df = {}

    all_interactions = []

    # ── Per-ancestry networks ─────────────────────────────────────────────────
    for ancestry_label in panel_df["ancestry"].unique():
        log.info(f"\n{'='*55}\n  {ancestry_label}\n{'='*55}")

        genes = panel_df[panel_df["ancestry"] == ancestry_label]["gene"].tolist()
        log.info(f"  Panel genes ({len(genes)}): {genes}")

        if len(genes) < 2:
            log.warning("  Too few genes for network")
            continue

        time.sleep(1)   # be polite to STRING API
        idf = query_string(genes)

        if not idf.empty:
            idf["ancestry"] = ancestry_label
            all_interactions.append(idf)
            log.info(f"  STRING interactions: {len(idf)}")
        else:
            log.warning("  No interactions returned from STRING")

        gene_ancestry = {g: ancestry_label for g in genes}
        G = build_graph(idf, auroc_df, gene_ancestry)
        log.info(f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

        draw_network(
            G,
            title=(f"PPI Network — {ancestry_label} Hypertension Biomarker Panel\n"
                   f"(STRING confidence ≥ {STRING_SCORE}/1000, "
                   f"node size = diagnostic AUROC)"),
            out_path=os.path.join(FIG_DIR,
                                  f"ppi_{ancestry_label.replace(' ', '_')}.png")
        )

    # ── Combined cross-ancestry network ───────────────────────────────────────
    log.info(f"\n{'='*55}\n  COMBINED cross-ancestry network\n{'='*55}")

    all_panel_genes = panel_df["gene"].unique().tolist()
    log.info(f"  All panel genes: {len(all_panel_genes)}")

    # Ancestry label per gene (use first occurrence)
    gene_anc = {}
    for _, row in panel_df.iterrows():
        gene = row["gene"]
        if gene not in gene_anc:
            gene_anc[gene] = row["ancestry"]

    # Mark TREML1 as shared
    shared = panel_df.groupby("gene")["ancestry"].nunique()
    for g in shared[shared > 1].index:
        gene_anc[g] = "shared"

    time.sleep(1)
    idf_all = query_string(all_panel_genes, score=300)   # lower threshold for combined

    if not idf_all.empty:
        all_interactions.append(idf_all)

    G_all = build_graph(idf_all, auroc_df, gene_anc)
    log.info(f"  Combined graph: {G_all.number_of_nodes()} nodes, "
             f"{G_all.number_of_edges()} edges")

    draw_network(
        G_all,
        title=("Combined PPI Network — All Ancestry Biomarker Panel Genes\n"
               f"(STRING confidence ≥ 300/1000, node color = ancestry panel, "
               f"node size = diagnostic AUROC)"),
        out_path=os.path.join(FIG_DIR, "ppi_combined.png")
    )

    # Save all interactions
    if all_interactions:
        out_df = pd.concat(all_interactions, ignore_index=True)
        out_df.to_csv(os.path.join(TABLE_DIR, "ppi_interactions.csv"), index=False)
        log.info(f"\nInteractions table → {TABLE_DIR}/ppi_interactions.csv")

    # Hub genes
    if G_all.number_of_edges() > 0:
        log.info("\nTop hub genes by degree (combined network):")
        deg = sorted(G_all.degree(), key=lambda x: x[1], reverse=True)
        for g, d in deg[:10]:
            anc = gene_anc.get(g, "?")
            au  = auroc_df.get(g, np.nan)
            log.info(f"  {g:20s}  degree={d}  ancestry={anc}  AUROC={au:.3f}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()
