"""
Download GEO datasets for the Hypertension Biomarkers project.

For each dataset:
  1. Download SOFT file via GEOparse
  2. Parse per-sample characteristics into structured columns (not one big blob)
  3. Download any supplementary files (Excel count matrices, etc.)
  4. Save metadata to data/metadata/<GSE_ID>_metadata.csv

Usage:
    python download_geo.py                  # download all six datasets
    python download_geo.py --gse GSE164196  # download one dataset only
"""

import argparse
import os
import urllib.request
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

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(BASE, "data", "raw")
META_DIR = os.path.join(BASE, "data", "metadata")


def parse_characteristics(gsm) -> dict:
    """
    Convert GEO 'key: value' characteristic strings into a flat dict.
    e.g. ['race: African American', 'age: 48', 'hypertension: 1']
         → {'race': 'African American', 'age': '48', 'hypertension': '1'}
    """
    chars = {}
    for item in gsm.metadata.get("characteristics_ch1", []):
        if ": " in item:
            key, val = item.split(": ", 1)
            # Normalize key: lowercase, spaces → underscores
            clean_key = key.strip().lower().replace(" ", "_")
            chars[clean_key] = val.strip()
    return chars


def download_supplementary(gse, out_dir: str) -> list:
    """
    Download all supplementary files listed in the series metadata.
    Returns list of local paths that were downloaded.
    """
    suppl_files = gse.metadata.get("supplementary_file", [])
    downloaded = []
    for url in suppl_files:
        url = url.strip()
        if not url or url.upper() == "NONE":
            continue
        fname = url.split("/")[-1]
        local_path = os.path.join(out_dir, fname)
        if os.path.exists(local_path):
            log.info(f"Supplementary already exists: {fname}")
            downloaded.append(local_path)
            continue
        log.info(f"Downloading supplementary file: {fname}")
        try:
            # GEO FTP sometimes needs http instead of ftp
            http_url = url.replace("ftp://ftp.ncbi.nlm.nih.gov", "https://ftp.ncbi.nlm.nih.gov")
            urllib.request.urlretrieve(http_url, local_path)
            log.info(f"Saved → {local_path}")
            downloaded.append(local_path)
        except Exception as e:
            log.warning(f"Could not download {url}: {e}")
    return downloaded


def download_gse(gse_id: str) -> None:
    out_dir = os.path.abspath(os.path.join(RAW_DIR, gse_id))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.abspath(META_DIR), exist_ok=True)

    log.info(f"=== Downloading {gse_id} ===")
    gse = GEOparse.get_GEO(geo=gse_id, destdir=out_dir, silent=False)

    n_samples = len(gse.gsms)
    log.info(f"{gse_id}: {n_samples} samples")

    # Build metadata table with structured characteristics
    rows = []
    for gsm_id, gsm in gse.gsms.items():
        meta = gsm.metadata
        row = {
            "sample_id": gsm_id,
            "title": meta.get("title", [""])[0],
            "source": meta.get("source_name_ch1", [""])[0],
            "organism": meta.get("organism_ch1", [""])[0],
        }
        row.update(parse_characteristics(gsm))
        rows.append(row)

    meta_df = pd.DataFrame(rows)
    meta_path = os.path.join(META_DIR, f"{gse_id}_metadata.csv")
    meta_df.to_csv(meta_path, index=False)
    log.info(f"Metadata saved → {meta_path}")
    log.info(f"Columns: {list(meta_df.columns)}")
    log.info(f"Preview:\n{meta_df.head(3).to_string()}\n")

    # Download supplementary files (count matrices, etc.)
    suppl = download_supplementary(gse, out_dir)
    if suppl:
        log.info(f"Supplementary files: {[os.path.basename(p) for p in suppl]}")
        _try_parse_excel_counts(suppl, meta_df, gse_id, out_dir)
    else:
        log.info("No supplementary files found (check SRA for raw reads).")


def _try_parse_excel_counts(suppl_paths: list, meta_df: pd.DataFrame, gse_id: str, out_dir: str):
    """
    If a supplementary .xlsx is found, try to parse it as a count matrix
    and save as <gse_id>_counts.csv in the same directory.
    Matches sample columns by title (e.g. LVAD001) → GSM ID.
    """
    for path in suppl_paths:
        if not path.endswith(".xlsx") and not path.endswith(".xls"):
            continue
        log.info(f"Parsing Excel count matrix: {os.path.basename(path)}")
        try:
            xl = pd.ExcelFile(path)
            log.info(f"Sheets: {xl.sheet_names}")

            # Use first sheet or one containing 'count'/'expr'/'fpkm'/'tpm' in name
            target_sheet = xl.sheet_names[0]
            for sheet in xl.sheet_names:
                if any(k in sheet.lower() for k in ("count", "expr", "fpkm", "tpm", "rna")):
                    target_sheet = sheet
                    break

            df = xl.parse(target_sheet, index_col=0)
            df.index = df.index.astype(str)
            log.info(f"Raw Excel shape: {df.shape}  (first 3 columns: {list(df.columns[:3])})")

            # Build title → sample_id mapping
            title_to_id = dict(zip(meta_df["title"].str.strip(), meta_df["sample_id"].str.strip()))

            # Rename columns from titles to GSM IDs where possible
            renamed = {}
            for col in df.columns:
                col_str = str(col).strip()
                if col_str in title_to_id:
                    renamed[col] = title_to_id[col_str]
                else:
                    renamed[col] = col_str
            df = df.rename(columns=renamed)

            # Keep only columns that are GSM IDs
            gsm_cols = [c for c in df.columns if str(c).startswith("GSM")]
            if gsm_cols:
                df = df[gsm_cols]
                log.info(f"Matched {len(gsm_cols)} / {meta_df.shape[0]} samples by title.")
            else:
                log.warning("Could not map any columns to GSM IDs — saving with original column names.")

            out_path = os.path.join(out_dir, f"{gse_id}_counts.csv")
            df.to_csv(out_path)
            log.info(f"Count matrix saved → {out_path}  shape: {df.shape}")

        except Exception as e:
            log.warning(f"Could not parse {path} as count matrix: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gse", default=None, help="Single GSE ID (default: all)")
    args = parser.parse_args()

    targets = [args.gse] if args.gse else DATASETS
    for gse_id in targets:
        try:
            download_gse(gse_id)
        except Exception as e:
            log.error(f"Failed to process {gse_id}: {e}")


if __name__ == "__main__":
    main()
