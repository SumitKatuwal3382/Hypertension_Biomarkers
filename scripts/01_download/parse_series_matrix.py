"""
Parse a locally downloaded GEO series matrix file into a structured metadata CSV.
Use this when you already have the *_series_matrix.txt file on disk.

Also attempts to download the supplementary count Excel from NCBI FTP
if --download_suppl is set.

Usage:
    # Parse metadata only
    python parse_series_matrix.py --matrix data/raw/GSE164196/GSE164196_series_matrix.txt

    # Also download supplementary Excel count file
    python parse_series_matrix.py --matrix data/raw/GSE164196/GSE164196_series_matrix.txt --download_suppl
"""

import argparse
import os
import re
import urllib.request
import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
META_DIR = os.path.join(BASE, "data", "metadata")


def parse_series_matrix(filepath: str) -> tuple[pd.DataFrame, dict]:
    """
    Parse a GEO *_series_matrix.txt file.
    Returns:
        metadata_df  — DataFrame indexed by sample_id, one column per characteristic
        series_meta  — dict of series-level fields (title, accession, suppl files, etc.)
    """
    sample_ids: list[str] = []
    sample_titles: list[str] = []
    characteristics: dict[str, list[str]] = {}  # key → per-sample values
    series_meta: dict[str, list[str]] = {}

    with open(filepath, encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n")
            if not line.startswith("!"):
                continue

            parts = line.split("\t")
            field = parts[0]
            values = [v.strip('"') for v in parts[1:]]

            # Series-level fields
            if field.startswith("!Series_"):
                key = field[len("!Series_"):]
                series_meta.setdefault(key, []).extend(values)

            # Sample accessions
            elif field == "!Sample_geo_accession":
                sample_ids = values

            elif field == "!Sample_title":
                sample_titles = values

            # Characteristics: each row has the form "key: value" per sample
            elif field == "!Sample_characteristics_ch1":
                # Determine the key from the first non-empty cell
                key_name = None
                for v in values:
                    if ": " in v:
                        key_name = v.split(": ", 1)[0].strip().lower().replace(" ", "_")
                        break
                if key_name is None:
                    continue

                char_vals = []
                for v in values:
                    if ": " in v:
                        char_vals.append(v.split(": ", 1)[1].strip())
                    else:
                        char_vals.append("")
                characteristics[key_name] = char_vals

    # Build DataFrame
    n = len(sample_ids)
    df = pd.DataFrame({
        "sample_id": sample_ids,
        "title": sample_titles[:n],
    })
    for char_key, char_vals in characteristics.items():
        df[char_key] = char_vals[:n]

    df = df.set_index("sample_id")
    return df, series_meta


def download_supplementary(series_meta: dict, out_dir: str) -> list[str]:
    """
    Download supplementary files listed in the series metadata.
    Returns list of successfully downloaded local paths.
    """
    suppl_urls = series_meta.get("supplementary_file", [])
    downloaded = []
    for url in suppl_urls:
        url = url.strip()
        if not url or url.upper() == "NONE":
            continue
        fname = url.split("/")[-1]
        local_path = os.path.join(out_dir, fname)
        if os.path.exists(local_path):
            log.info(f"Already downloaded: {fname}")
            downloaded.append(local_path)
            continue
        # Try HTTPS mirror of NCBI FTP
        http_url = url.replace("ftp://ftp.ncbi.nlm.nih.gov", "https://ftp.ncbi.nlm.nih.gov")
        log.info(f"Downloading: {fname}")
        log.info(f"  URL: {http_url}")
        try:
            urllib.request.urlretrieve(http_url, local_path)
            log.info(f"  Saved → {local_path}")
            downloaded.append(local_path)
        except Exception as e:
            log.warning(f"  Failed: {e}")
    return downloaded


def parse_excel_counts(excel_path: str, meta_df: pd.DataFrame, gse_id: str, out_dir: str) -> str | None:
    """
    Parse the supplementary Excel count file.
    Renames columns from sample titles (e.g. LVAD001) → GSM IDs.
    Saves as <gse_id>_counts.csv.
    Returns path to saved CSV or None on failure.
    """
    log.info(f"Parsing Excel: {os.path.basename(excel_path)}")
    try:
        xl = pd.ExcelFile(excel_path)
        log.info(f"Sheets available: {xl.sheet_names}")

        # Pick the most relevant sheet
        target_sheet = xl.sheet_names[0]
        for sheet in xl.sheet_names:
            if any(k in sheet.lower() for k in ("count", "expr", "fpkm", "tpm", "rna", "read")):
                target_sheet = sheet
                break
        log.info(f"Using sheet: '{target_sheet}'")

        df = xl.parse(target_sheet, index_col=0)
        df.index = df.index.astype(str)
        log.info(f"Raw shape: {df.shape}   columns[:5]: {list(df.columns[:5])}")

        # Map titles → GSM IDs
        title_to_id = {}
        if "title" in meta_df.columns:
            title_to_id = dict(zip(
                meta_df["title"].str.strip(),
                meta_df.index.str.strip(),
            ))

        renamed = {}
        for col in df.columns:
            col_str = str(col).strip()
            if col_str in title_to_id:
                renamed[col] = title_to_id[col_str]
            else:
                renamed[col] = col_str
        df = df.rename(columns=renamed)

        gsm_cols = [c for c in df.columns if str(c).startswith("GSM")]
        if gsm_cols:
            df = df[gsm_cols]
            log.info(f"Mapped {len(gsm_cols)} samples by title.")
        else:
            log.warning("No GSM-ID columns found — using original column names.")

        out_path = os.path.join(out_dir, f"{gse_id}_counts.csv")
        df.to_csv(out_path)
        log.info(f"Count matrix saved → {out_path}  shape: {df.shape}")
        return out_path

    except Exception as e:
        log.error(f"Could not parse Excel: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Parse a GEO series matrix file into structured metadata.")
    parser.add_argument("--matrix", required=True,
                        help="Path to *_series_matrix.txt file")
    parser.add_argument("--download_suppl", action="store_true",
                        help="Also download supplementary count files from NCBI")
    args = parser.parse_args()

    matrix_path = os.path.abspath(args.matrix)
    if not os.path.exists(matrix_path):
        raise FileNotFoundError(f"Series matrix not found: {matrix_path}")

    # Infer GSE ID from filename
    fname = os.path.basename(matrix_path)
    gse_match = re.search(r"(GSE\d+)", fname)
    gse_id = gse_match.group(1) if gse_match else "UNKNOWN"
    log.info(f"=== Parsing {gse_id} series matrix ===")

    raw_dir = os.path.abspath(os.path.join(BASE, "data", "raw", gse_id))
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)

    # Parse metadata
    meta_df, series_meta = parse_series_matrix(matrix_path)

    log.info(f"Samples: {len(meta_df)}")
    log.info(f"Columns extracted: {list(meta_df.columns)}")
    log.info(f"\n{meta_df.to_string()}\n")

    # Print value counts for key columns
    for col in ("race", "hypertension", "condition"):
        if col in meta_df.columns:
            log.info(f"{col} distribution:\n{meta_df[col].value_counts().to_string()}\n")

    # Save metadata
    meta_path = os.path.join(META_DIR, f"{gse_id}_metadata.csv")
    meta_df.reset_index().to_csv(meta_path, index=False)
    log.info(f"Metadata saved → {meta_path}")

    # Optionally download supplementary files
    if args.download_suppl:
        suppl_paths = download_supplementary(series_meta, raw_dir)
        for path in suppl_paths:
            if path.endswith((".xlsx", ".xls")):
                parse_excel_counts(path, meta_df, gse_id, raw_dir)
    else:
        suppl_urls = series_meta.get("supplementary_file", [])
        if suppl_urls:
            log.info("Supplementary files available (run with --download_suppl to fetch):")
            for u in suppl_urls:
                log.info(f"  {u}")

    log.info("Done.")
    log.info(f"\nNext step — run pipeline with:")
    log.info(f"  --condition_col hypertension  --ancestry_col race")


if __name__ == "__main__":
    main()
