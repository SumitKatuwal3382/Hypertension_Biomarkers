"""
Cross-dataset validation: train on one GEO dataset, test on another.

Handles two index types automatically:
  - Ensembl IDs (ENSG...)  → mapped to gene symbols via GSE164196 annotation table
  - Illumina probe IDs (ILMN...) → mapped via GPL10558 annotation

Usage:
    # Original: cardiac → blood (expect ~50%)
    python cross_dataset_validation.py \
        --train_gse GSE164196 --train_condition hypertension \
        --test_gse  GSE75360  --test_condition  hypertension_status

    # New: Chinese blood → AA/Caucasian blood (expect 60-75%)
    python cross_dataset_validation.py \
        --train_gse GSE236442 --train_condition hypertension \
        --test_gse  GSE75360  --test_condition  hypertension_status

    python cross_dataset_validation.py \
        --train_gse GSE236442 --train_condition hypertension \
        --test_gse  GSE75360  --test_condition  hypertension_status \
        --feature_method variance --n_features 100
"""

import argparse
import os
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
import xgboost as xgb

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
RAW_DIR   = os.path.join(BASE, "data", "raw")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def build_ensembl_map() -> dict:
    """Ensembl ID → gene symbol from the GSE164196 AA_vs_CA annotation table.
    Builds two keys per entry: versioned (ENSG000.1) and base (ENSG000),
    so both GSE164196 (versioned) and GSE236442 (no version) are covered.
    """
    path = os.path.join(TABLE_DIR, "GSE164196_DEGs_AA_vs_CA_unfiltered.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)[["ensembl_gene_id", "external_gene_name"]].dropna()
    df = df[df["external_gene_name"].str.strip() != ""]
    mapping = {}
    for eid, sym in zip(df["ensembl_gene_id"], df["external_gene_name"]):
        mapping[str(eid)] = sym                        # versioned: ENSG000.1
        mapping[str(eid).split(".")[0]] = sym           # base:      ENSG000
    return mapping


def build_probe_map() -> dict:
    """Illumina probe ID → gene symbol from GPL10558 annotation."""
    path = os.path.join(RAW_DIR, "GSE75360", "GPL10558_annotation.txt")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
    end   = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
    from io import StringIO
    ann = pd.read_csv(StringIO("".join(lines[start:end])), sep="\t", low_memory=False)
    ann = ann[["ID", "Gene symbol"]].dropna()
    ann = ann[ann["Gene symbol"].str.strip() != ""]
    ann["Gene symbol"] = ann["Gene symbol"].str.split(";").str[0].str.strip()
    return dict(zip(ann["ID"].astype(str), ann["Gene symbol"]))


def map_to_symbols(expr: pd.DataFrame, ensembl_map: dict, probe_map: dict) -> pd.DataFrame:
    """Auto-detect index type and remap to gene symbols. Dedup by max variance."""
    sample_idx = expr.index.astype(str)
    if sample_idx[0].startswith("ENSG"):
        mapped = [ensembl_map.get(g, "") for g in sample_idx]
        log.info(f"  Ensembl→symbol: {sum(1 for m in mapped if m)} / {len(mapped)} mapped")
    elif sample_idx[0].startswith("ILMN"):
        mapped = [probe_map.get(g, "") for g in sample_idx]
        log.info(f"  Probe→symbol: {sum(1 for m in mapped if m)} / {len(mapped)} mapped")
    else:
        log.warning("  Unknown index format — using as-is")
        mapped = list(sample_idx)

    expr = expr.copy()
    expr.index = mapped
    expr = expr[expr.index != ""]
    # Keep highest-variance row per gene symbol
    expr = expr.assign(_var=expr.var(axis=1)).sort_values("_var", ascending=False)
    expr = expr[~expr.index.duplicated(keep="first")].drop(columns="_var")
    return expr


# ---------------------------------------------------------------------------
# Condition encoding — normalise to 0/1
# ---------------------------------------------------------------------------

CONDITION_MAPS = {
    # hypertension_status (GSE75360)
    "Hypertensive": 1, "Normotensive": 0,
    "hypertensive": 1, "normotensive": 0,
    # generic
    "1": 1, "0": 0, 1: 1, 0: 0,
    "yes": 1, "no": 0,
    "case": 1, "control": 0,
    "healthy": 0,
    "hypertensive patient": 1,
    "resistant hypertension": 1,
}

def encode_condition(series: pd.Series) -> np.ndarray:
    raw = series.astype(str).str.strip()
    encoded = raw.map(lambda v: CONDITION_MAPS.get(v, CONDITION_MAPS.get(v.lower(), None)))
    if encoded.isna().any():
        # Try numeric cast
        try:
            return series.astype(float).astype(int).values
        except Exception:
            unique = raw.unique()
            fallback = {v: i for i, v in enumerate(sorted(unique))}
            log.warning(f"Auto-encoding condition: {fallback}")
            encoded = raw.map(fallback)
    return encoded.astype(int).values


# ---------------------------------------------------------------------------
# Load + align both datasets
# ---------------------------------------------------------------------------

def load_and_align(train_gse, train_cond, test_gse, test_cond,
                   n_features, feature_method, test_ancestry_col):

    ensembl_map = build_ensembl_map()
    probe_map   = build_probe_map()

    def load_expr(gse):
        path = os.path.join(PROC_DIR, f"{gse}_processed.csv")
        df = pd.read_csv(path, index_col=0)
        log.info(f"{gse} raw: {df.shape}")
        return df

    def load_meta(gse):
        return pd.read_csv(os.path.join(META_DIR, f"{gse}_metadata.csv"),
                           index_col="sample_id")

    # ── Train ──
    log.info(f"Loading train: {train_gse}")
    expr_tr = map_to_symbols(load_expr(train_gse), ensembl_map, probe_map)
    meta_tr = load_meta(train_gse)
    shared_tr = expr_tr.columns.intersection(meta_tr.index)
    expr_tr = expr_tr[shared_tr]
    meta_tr = meta_tr.loc[shared_tr]
    y_train = encode_condition(meta_tr[train_cond])
    log.info(f"Train: {expr_tr.shape[0]} genes × {expr_tr.shape[1]} samples  "
             f"(0={int((y_train==0).sum())}, 1={int((y_train==1).sum())})")

    # ── Test ──
    log.info(f"Loading test: {test_gse}")
    expr_te = map_to_symbols(load_expr(test_gse), ensembl_map, probe_map)
    meta_te = load_meta(test_gse)
    shared_te = expr_te.columns.intersection(meta_te.index)
    expr_te = expr_te[shared_te]
    meta_te = meta_te.loc[shared_te]
    y_test = encode_condition(meta_te[test_cond])
    log.info(f"Test:  {expr_te.shape[0]} genes × {expr_te.shape[1]} samples  "
             f"(0={int((y_test==0).sum())}, 1={int((y_test==1).sum())})")

    # ── Shared genes ──
    shared_genes = sorted(set(expr_tr.index) & set(expr_te.index))
    log.info(f"Shared gene symbols between datasets: {len(shared_genes)}")

    # ── Feature selection ──
    if feature_method == "deg":
        deg_path = os.path.join(TABLE_DIR, f"{train_gse}_DEGs_significant.csv")
        if os.path.exists(deg_path):
            degs = pd.read_csv(deg_path)
            # Map gene column to symbols if Ensembl
            if degs["gene"].iloc[0].startswith("ENSG"):
                degs["symbol"] = degs["gene"].map(ensembl_map)
            else:
                degs["symbol"] = degs["gene"]
            top = (degs.dropna(subset=["symbol"])
                       .assign(abs_lfc=lambda d: d["log2FoldChange"].abs())
                       .sort_values("abs_lfc", ascending=False)
                       .drop_duplicates("symbol")["symbol"]
                       .tolist())
            features = [g for g in top if g in shared_genes][:n_features]
            if len(features) >= 10:
                log.info(f"DEG features overlapping test set: {len(features)}")
            else:
                log.warning(f"Only {len(features)} DEGs overlap — falling back to variance.")
                feature_method = "variance"

    if feature_method == "variance":
        var_tr = expr_tr.loc[shared_genes].var(axis=1)
        features = var_tr.nlargest(n_features).index.tolist()
        log.info(f"Variance features: {len(features)}")

    X_train = expr_tr.loc[features].T.values
    X_test  = expr_te.loc[features].T.values
    return X_train, y_train, X_test, y_test, meta_te, test_ancestry_col, features, feature_method


# ---------------------------------------------------------------------------
# Evaluation + plotting
# ---------------------------------------------------------------------------

def eval_group(model, X_tr, y_tr, X_te, y_te, label):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_te)[:, 1]
    else:
        s = model.decision_function(X_te)
        y_prob = (s - s.min()) / (s.max() - s.min() + 1e-9)
    auroc = roc_auc_score(y_te, y_prob) if len(np.unique(y_te)) == 2 else float("nan")
    return {
        "label":    label,
        "n_train":  len(y_tr),
        "n_test":   len(y_te),
        "accuracy": round(accuracy_score(y_te, y_pred), 3),
        "auroc":    round(auroc, 3),
        "f1":       round(f1_score(y_te, y_pred, zero_division=0), 3),
    }


def get_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "SVM":    Pipeline([("sc", StandardScaler()),
                            ("svm", SVC(kernel="rbf", C=1.0, probability=True, random_state=42))]),
        "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                      eval_metric="logloss", random_state=42, n_jobs=-1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_gse",       default="GSE236442")
    parser.add_argument("--train_condition", default="hypertension")
    parser.add_argument("--test_gse",        default="GSE75360")
    parser.add_argument("--test_condition",  default="hypertension_status")
    parser.add_argument("--test_ancestry",   default="race",
                        help="Metadata column for per-ancestry breakdown in test set")
    parser.add_argument("--n_features",      type=int, default=100)
    parser.add_argument("--feature_method",  choices=["deg", "variance"], default="deg")
    args = parser.parse_args()

    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    tag = f"{args.train_gse}_to_{args.test_gse}"
    log.info(f"=== Cross-dataset: {args.train_gse} → {args.test_gse} ===")

    (X_train, y_train, X_test, y_test,
     meta_te, anc_col, features, fm) = load_and_align(
        args.train_gse, args.train_condition,
        args.test_gse,  args.test_condition,
        args.n_features, args.feature_method, args.test_ancestry
    )

    models = get_models()
    all_results = []

    # All test samples
    for name, model in models.items():
        res = eval_group(model, X_train, y_train, X_test, y_test, "all")
        res["model"] = name
        all_results.append(res)
        log.info(f"[all] {name}: AUROC={res['auroc']}  Acc={res['accuracy']}  F1={res['f1']}")

    # Per ancestry in test set
    if anc_col and anc_col in meta_te.columns:
        for ancestry in sorted(meta_te[anc_col].dropna().unique()):
            idx = meta_te[meta_te[anc_col] == ancestry].index
            if len(idx) < 4:
                continue
            pos = meta_te.index.get_indexer(idx)
            y_te_a = y_test[pos]
            if len(np.unique(y_te_a)) < 2:
                log.warning(f"Skipping '{ancestry}': only one class.")
                continue
            for name, model in models.items():
                res = eval_group(model, X_train, y_train, X_test[pos], y_te_a,
                                 str(ancestry).replace(" ", "_"))
                res["model"] = name
                all_results.append(res)
                log.info(f"[{ancestry}] {name}: AUROC={res['auroc']}  Acc={res['accuracy']}")

    # Save
    df = pd.DataFrame(all_results)
    out_csv = os.path.join(TABLE_DIR, f"cross_{tag}_{fm}.csv")
    df.to_csv(out_csv, index=False)
    log.info(f"Results → {out_csv}")

    # Bar chart
    pivot = df.pivot_table(index="model", columns="label", values="auroc")
    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns)*2+2), 5))
    pivot.plot(kind="bar", ax=ax, colormap="tab10")
    ax.axhline(0.5, color="gray", linestyle="--", lw=0.8, label="random")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AUROC")
    feat_lbl = "DEG features" if fm == "deg" else "Variance features"
    ax.set_title(f"Cross-dataset AUROC  |  Train: {args.train_gse} → Test: {args.test_gse}\n"
                 f"({feat_lbl}, n={args.n_features})", fontsize=10)
    ax.legend(title="Test group", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig_out = os.path.join(FIG_DIR, f"cross_{tag}_{fm}.png")
    plt.savefig(fig_out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Chart → {fig_out}")

    log.info("\n" + pivot.round(3).to_string())
    log.info("Done.")


if __name__ == "__main__":
    main()
