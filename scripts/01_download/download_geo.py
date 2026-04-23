"""
Download GEO datasets for the Hypertension Biomarkers project.

Usage:
    python download_geo.py                  # download all six datasets
    python download_geo.py --gse GSE164196  # download one dataset only

Outputs:
    data/raw/<GSE_ID>/          - soft files, matrix files, etc.
    data/metadata/<GSE_ID>_metadata.csv  - sample metadata table
"""

import argparse
import os
import logging
import pandas as pd
import GEOparse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DATASETS = [
    "GSE164196",
    "GSE303431",
    "GSE13015",
    "GSE54083",
    "GSE97210",
    "GSE117261",
]

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
META_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "metadata")


def download_gse(gse_id: str) -> None:
    out_dir = os.path.join(RAW_DIR, gse_id)
    os.makedirs(out_dir, exist_ok=True)
    meta_dir = os.path.abspath(META_DIR)
    os.makedirs(meta_dir, exist_ok=True)

    log.info(f"Downloading {gse_id} ...")
    gse = GEOparse.get_GEO(geo=gse_id, destdir=out_dir, silent=False)

    # --- sanity check ---
    n_samples = len(gse.gsms)
    log.info(f"{gse_id}: {n_samples} samples found")

    # --- extract metadata ---
    rows = []
    for gsm_id, gsm in gse.gsms.items():
        meta = gsm.metadata
        row = {
            "sample_id": gsm_id,
            "title": meta.get("title", [""])[0],
            "source": meta.get("source_name_ch1", [""])[0],
            "organism": meta.get("organism_ch1", [""])[0],
            "characteristics": "; ".join(
                [v for vals in meta.get("characteristics_ch1", []) for v in ([vals] if isinstance(vals, str) else vals)]
            ),
        }
        rows.append(row)

    meta_df = pd.DataFrame(rows)
    meta_path = os.path.join(meta_dir, f"{gse_id}_metadata.csv")
    meta_df.to_csv(meta_path, index=False)
    log.info(f"Metadata saved → {meta_path}")
    log.info(f"Preview:\n{meta_df.head(3).to_string()}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gse", default=None, help="Single GSE ID to download (default: all)")
    args = parser.parse_args()

    targets = [args.gse] if args.gse else DATASETS
    for gse_id in targets:
        try:
            download_gse(gse_id)
        except Exception as e:
            log.error(f"Failed to download {gse_id}: {e}")


if __name__ == "__main__":
    main()
