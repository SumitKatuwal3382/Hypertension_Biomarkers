"""
Preprocess GSE74144 (European WBC Agilent microarray — HTN vs controls).

Samples: 36 white blood cell samples
         14 HTN + normal LV, 14 HTN + LV remodeling, 8 normotensive controls
Platform: Agilent-026652 Whole Human Genome 4x44K v2 (GPL13497)
Ancestry: European (inferred — study from European institution, not annotated)

Steps:
  1. Map Agilent probe IDs → gene symbols via GPL13497
  2. Deduplicate by max variance
  3. Values already log2 normalized — use as-is
  4. Build standardized metadata

Output:
  data/processed/GSE74144_processed.csv   (gene symbols × samples)
  data/metadata/GSE74144_metadata.csv     (updated with ancestry column)

Usage:
    python preprocess_GSE74144.py
"""

import os
import logging
import json
import numpy as np
import pandas as pd
import GEOparse

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE     = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR  = os.path.join(BASE, "data", "raw", "GSE74144")
PROC_DIR = os.path.join(BASE, "data", "processed")
META_DIR = os.path.join(BASE, "data", "metadata")


def build_agilent_map() -> dict:
    log.info("Fetching GPL13497 probe annotation ...")
    gpl = GEOparse.get_GEO("GPL13497", destdir="/tmp/", silent=True)
    sym = gpl.table[["ID", "GENE_SYMBOL"]].dropna()
    sym = sym[sym["GENE_SYMBOL"].str.strip() != ""]
    mapping = dict(zip(sym["ID"].astype(str), sym["GENE_SYMBOL"].astype(str)))
    log.info(f"Probe map: {len(mapping)} entries")
    return mapping


def main():
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)

    probe_map = build_agilent_map()

    # ── Load expression ──────────────────────────────────────────────────────
    log.info("Loading GSE74144 expression ...")
    expr = pd.read_csv(os.path.join(RAW_DIR, "GSE74144_expr_normalized.csv"), index_col=0)
    log.info(f"Raw: {expr.shape[0]} probes × {expr.shape[1]} samples")

    # ── Map probes → gene symbols ────────────────────────────────────────────
    mapped = [probe_map.get(str(p), "") for p in expr.index]
    expr.index = mapped
    expr = expr[expr.index != ""]
    expr = (expr.assign(_var=expr.var(axis=1))
               .sort_values("_var", ascending=False)
               [~expr.index.duplicated(keep="first")]
               .drop(columns="_var"))
    log.info(f"After mapping: {expr.shape[0]} genes × {expr.shape[1]} samples")

    # ── Load + update metadata ───────────────────────────────────────────────
    meta_path = os.path.join(META_DIR, "GSE74144_metadata.csv")
    if os.path.exists(meta_path):
        meta = pd.read_csv(meta_path)
    else:
        # Build from series matrix if metadata doesn't exist
        raise FileNotFoundError(f"Metadata not found: {meta_path}")

    # Standardise columns
    meta["hypertension_bin"] = (meta["hypertension"]
                                .map({"hypertensive": 1, "control": 0})
                                .fillna(meta["hypertension"].apply(
                                    lambda v: 1 if "hypert" in str(v).lower() else
                                             (0 if "control" in str(v).lower() else np.nan)
                                )))
    meta["ancestry"] = "European"   # inferred; not explicitly annotated
    meta["dataset"]  = "GSE74144"

    log.info(f"HTN=1: {int(meta['hypertension_bin'].sum())}  "
             f"HTN=0: {int((meta['hypertension_bin']==0).sum())}")

    # ── Save ─────────────────────────────────────────────────────────────────
    out_expr = os.path.join(PROC_DIR, "GSE74144_processed.csv")
    out_meta = os.path.join(META_DIR,  "GSE74144_metadata.csv")

    expr.to_csv(out_expr)
    meta.to_csv(out_meta, index=False)

    log.info(f"Expression → {out_expr}  shape: {expr.shape}")
    log.info(f"Metadata   → {out_meta}")
    log.info("Done.")


if __name__ == "__main__":
    main()
