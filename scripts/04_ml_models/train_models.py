"""
Fairness-aware ML pipeline for hypertension risk stratification.

Steps:
  1. Load normalized expression + metadata
  2. Feature selection (top DEGs by abs log2FC)
  3. Train Random Forest, SVM, XGBoost, MLP
  4. Evaluate per-ancestry (accuracy, AUROC, F1)
  5. SHAP feature importance
  6. AI Fairness 360 bias audit

Usage:
    python train_models.py --gse GSE164196 --condition_col condition
    python train_models.py --gse GSE164196 --condition_col condition --ancestry_col ancestry --n_features 100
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
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, classification_report
)
from sklearn.pipeline import Pipeline
import xgboost as xgb

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR = os.path.join(BASE, "data", "processed")
META_DIR = os.path.join(BASE, "data", "metadata")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR = os.path.join(BASE, "results", "figures")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_expression(gse_id: str) -> pd.DataFrame:
    path = os.path.join(PROC_DIR, f"{gse_id}_processed.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run scripts/02_preprocessing/preprocess.py first."
        )
    df = pd.read_csv(path, index_col=0)
    log.info(f"Loaded expression: {df.shape} (genes x samples)")
    return df


def load_metadata(gse_id: str) -> pd.DataFrame:
    path = os.path.join(META_DIR, f"{gse_id}_metadata.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Metadata not found: {path}")
    return pd.read_csv(path, index_col="sample_id")


def load_gene_annotation(gse_id: str) -> dict:
    """Return {ensembl_id: gene_symbol} from the AA_vs_CA unfiltered DEG table."""
    path = os.path.join(TABLE_DIR, f"{gse_id}_DEGs_AA_vs_CA_unfiltered.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    if "ensembl_gene_id" in df.columns and "external_gene_name" in df.columns:
        mapping = (
            df[["ensembl_gene_id", "external_gene_name"]]
            .dropna()
            .set_index("ensembl_gene_id")["external_gene_name"]
            .to_dict()
        )
        return {k: v for k, v in mapping.items() if str(v).strip() not in ("", "nan")}
    return {}


def select_features(expr: pd.DataFrame, gse_id: str, n_features: int,
                    feature_method: str = "deg") -> pd.DataFrame:
    """
    Select features for ML.
      feature_method='deg'      — top DEGs by |log2FC| from significant DEG table
      feature_method='variance' — top N genes by expression variance (unbiased)
    Returns filtered expression matrix (genes x samples).
    """
    if feature_method == "deg":
        deg_path = os.path.join(TABLE_DIR, f"{gse_id}_DEGs_significant.csv")
        if os.path.exists(deg_path):
            degs = pd.read_csv(deg_path)
            if not degs.empty:
                top_genes = (
                    degs
                    .assign(abs_lfc=lambda d: d["log2FoldChange"].abs())
                    .sort_values("abs_lfc", ascending=False)
                    .drop_duplicates("gene")
                    ["gene"]
                    .head(n_features)
                    .tolist()
                )
                available = [g for g in top_genes if g in expr.index]
                if len(available) >= 10:
                    log.info(f"Using {len(available)} DEG features (ancestry-biased DEGs)")
                    return expr.loc[available]
        log.warning("Fewer than 10 DEGs found — falling back to variance selection.")

    # Variance-based (unbiased)
    variances = expr.var(axis=1)
    top_genes = variances.nlargest(n_features).index
    log.info(f"Using top {len(top_genes)} genes by variance (unbiased feature set)")
    return expr.loc[top_genes]


def get_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1),
        "SVM": Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, probability=True, random_state=42))]),
        "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, use_label_encoder=False,
                                      eval_metric="logloss", random_state=42, n_jobs=-1),
        "MLP": Pipeline([("scaler", StandardScaler()),
                         ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42))]),
    }


def evaluate(model, X: np.ndarray, y: np.ndarray, name: str, group_label: str) -> dict:
    # Adapt CV folds to minority class size to avoid empty-fold errors
    min_class = int(np.bincount(y).min())
    n_splits = max(2, min(5, min_class))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    y_pred = cross_val_predict(model, X, y, cv=cv, method="predict")

    if hasattr(model, "predict_proba"):
        y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    else:
        y_prob = cross_val_predict(model, X, y, cv=cv, method="decision_function")
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)

    return {
        "model": name,
        "group": group_label,
        "n_cv_folds": n_splits,
        "accuracy": accuracy_score(y, y_pred),
        "auroc": roc_auc_score(y, y_prob),
        "f1": f1_score(y, y_pred, zero_division=0),
        "n_samples": len(y),
    }


def shap_plot(model, X: pd.DataFrame, gse_id: str, label: str, model_name: str):
    try:
        import shap
    except ImportError:
        log.warning("shap not installed — skipping SHAP plots.")
        return

    os.makedirs(FIG_DIR, exist_ok=True)

    # Fit the model first on full data for SHAP
    model.fit(X.values, X.columns)  # placeholder — needs y; handled in caller

    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.plots.beeswarm(shap_values, max_display=20, show=False)
    out = os.path.join(FIG_DIR, f"{gse_id}_SHAP_{model_name}_{label}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"SHAP beeswarm saved → {out}")


def fairness_audit(X: pd.DataFrame, y: np.ndarray, y_pred: np.ndarray,
                   privileged_groups: list, unprivileged_groups: list,
                   meta_sub: pd.DataFrame, ancestry_col: str, gse_id: str, label: str):
    try:
        from aif360.datasets import BinaryLabelDataset
        from aif360.metrics import ClassificationMetric
    except ImportError:
        log.warning("aif360 not installed — skipping fairness audit.")
        return

    df_audit = meta_sub.copy()
    df_audit["label"] = y
    df_audit["predicted"] = y_pred
    df_audit = df_audit[[ancestry_col, "label", "predicted"]].dropna()

    # Encode ancestry as integer
    le = LabelEncoder()
    df_audit[ancestry_col] = le.fit_transform(df_audit[ancestry_col].astype(str))

    dataset_true = BinaryLabelDataset(df=df_audit.rename(columns={ancestry_col: "ancestry"}),
                                       label_names=["label"],
                                       protected_attribute_names=["ancestry"])
    df_pred = df_audit.copy()
    df_pred["label"] = df_pred["predicted"]
    dataset_pred = dataset_true.copy()
    dataset_pred.labels = df_pred[["label"]].values

    metric = ClassificationMetric(
        dataset_true, dataset_pred,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
    )

    report = {
        "gse": gse_id,
        "label": label,
        "equal_opportunity_diff": metric.equal_opportunity_difference(),
        "avg_odds_diff": metric.average_odds_difference(),
        "disparate_impact": metric.disparate_impact(),
        "theil_index": metric.theil_index(),
    }
    log.info(f"Fairness audit [{label}]: {report}")
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fairness-aware ML for hypertension classification.")
    parser.add_argument("--gse", required=True)
    parser.add_argument("--condition_col", default="condition")
    parser.add_argument("--ancestry_col", default=None)
    parser.add_argument("--n_features", type=int, default=100,
                        help="Number of top genes to use as features (default: 100)")
    parser.add_argument("--feature_method", choices=["deg", "variance"], default="deg",
                        help="'deg' = ancestry DEG features (biased); 'variance' = top variance genes (unbiased)")
    args = parser.parse_args()

    gse_id = args.gse
    fm = args.feature_method
    log.info(f"=== ML Training: {gse_id}  feature_method={fm} ===")
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    expr = load_expression(gse_id)
    metadata = load_metadata(gse_id)
    gene_annotation = load_gene_annotation(gse_id)
    log.info(f"Gene annotation loaded: {len(gene_annotation)} symbols available")

    # Feature selection
    expr_filtered = select_features(expr, gse_id, args.n_features, feature_method=fm)

    # Align samples
    shared = expr_filtered.columns.intersection(metadata.index)
    X_full = expr_filtered[shared].T  # samples x genes
    meta_full = metadata.loc[shared].copy()

    if args.condition_col not in meta_full.columns:
        raise ValueError(f"condition_col '{args.condition_col}' not in metadata.")

    le = LabelEncoder()
    y_full = le.fit_transform(meta_full[args.condition_col].astype(str))
    log.info(f"Classes: {dict(zip(le.classes_, range(len(le.classes_))))}")

    models = get_models()
    all_metrics = []
    fairness_reports = []

    # --- Evaluate on all samples ---
    for name, model in models.items():
        metrics = evaluate(model, X_full.values, y_full, name=name, group_label="all")
        all_metrics.append(metrics)
        log.info(f"[all] {name}: AUROC={metrics['auroc']:.3f}  F1={metrics['f1']:.3f}  Acc={metrics['accuracy']:.3f}")

    # --- Per-ancestry evaluation ---
    if args.ancestry_col and args.ancestry_col in meta_full.columns:
        ancestries = meta_full[args.ancestry_col].dropna().unique()
        for ancestry in ancestries:
            idx = meta_full[meta_full[args.ancestry_col] == ancestry].index
            if len(idx) < 10:
                log.warning(f"Skipping ancestry '{ancestry}': only {len(idx)} samples.")
                continue
            X_anc = X_full.loc[idx].values
            y_anc = le.transform(meta_full.loc[idx, args.condition_col].astype(str))
            for name, model in models.items():
                metrics = evaluate(model, X_anc, y_anc, name=name, group_label=str(ancestry))
                all_metrics.append(metrics)
                log.info(f"[{ancestry}] {name}: AUROC={metrics['auroc']:.3f}  F1={metrics['f1']:.3f}")

    # Save metrics
    metrics_df = pd.DataFrame(all_metrics)
    out_metrics = os.path.join(TABLE_DIR, f"{gse_id}_ml_metrics_{fm}.csv")
    metrics_df.to_csv(out_metrics, index=False)
    log.info(f"Metrics saved → {out_metrics}")

    # SHAP for Random Forest on all samples (most stable with small n)
    try:
        import shap

        # Rename features: Ensembl ID → gene symbol where available
        def annotate(eid):
            sym = gene_annotation.get(eid, "")
            return sym if sym else eid

        X_annotated = X_full.copy()
        X_annotated.columns = [annotate(c) for c in X_full.columns]
        n_mapped = sum(1 for c in X_annotated.columns if not c.startswith("ENSG"))
        log.info(f"Gene symbols mapped: {n_mapped}/{len(X_annotated.columns)}")

        best_model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        best_model.fit(X_annotated.values, y_full)

        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(X_annotated)

        # Normalize to 2D (samples x features) for class 1 (hypertensive)
        if isinstance(shap_values, list):
            sv = shap_values[1]          # list format: [class0, class1]
        elif hasattr(shap_values, "ndim") and shap_values.ndim == 3:
            sv = shap_values[:, :, 1]    # 3D array: (samples, features, classes)
        else:
            sv = shap_values

        # Create figure BEFORE shap.summary_plot so shap picks up our size
        plt.figure(figsize=(10, 7))
        shap.summary_plot(sv, X_annotated, max_display=20, show=False,
                          plot_type="dot")
        plt.title(f"{gse_id} — SHAP top-20 drivers (RandomForest, {fm} features)\n"
                  f"positive = pushes toward Hypertensive", fontsize=10)
        plt.tight_layout()
        shap_out = os.path.join(FIG_DIR, f"{gse_id}_SHAP_RF_{fm}.png")
        plt.savefig(shap_out, dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"SHAP beeswarm saved → {shap_out}")
    except Exception as e:
        log.warning(f"SHAP plot failed: {e}")

    # AI Fairness 360 audit
    if args.ancestry_col and args.ancestry_col in meta_full.columns:
        best_model_fitted = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                               eval_metric="logloss", random_state=42)
        best_model_fitted.fit(X_full.values, y_full)
        y_pred_full = best_model_fitted.predict(X_full.values)

        ancestries = meta_full[args.ancestry_col].dropna().unique().tolist()
        if len(ancestries) >= 2:
            priv_val = 0
            unpriv_val = 1
            report = fairness_audit(
                X=X_full,
                y=y_full,
                y_pred=y_pred_full,
                privileged_groups=[{"ancestry": priv_val}],
                unprivileged_groups=[{"ancestry": unpriv_val}],
                meta_sub=meta_full,
                ancestry_col=args.ancestry_col,
                gse_id=gse_id,
                label="all",
            )
            if report:
                fairness_reports.append(report)

    if fairness_reports:
        fair_df = pd.DataFrame(fairness_reports)
        fair_out = os.path.join(TABLE_DIR, f"{gse_id}_fairness_audit.csv")
        fair_df.to_csv(fair_out, index=False)
        log.info(f"Fairness audit saved → {fair_out}")

    # Summary bar chart (AUROC by model and group)
    auroc_df = metrics_df[["model", "group", "auroc"]]
    pivot = auroc_df.pivot(index="model", columns="group", values="auroc")
    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 2), 5))
    pivot.plot(kind="bar", ax=ax, colormap="tab20")
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Model")
    ax.set_ylabel("AUROC (5-fold CV)")
    feat_label = "DEG features (ancestry-biased)" if fm == "deg" else "Variance features (unbiased)"
    ax.set_title(f"{gse_id} — AUROC by Model & Ancestry Group\n({feat_label})")
    ax.legend(title="Group", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    bar_out = os.path.join(FIG_DIR, f"{gse_id}_AUROC_by_model_{fm}.png")
    plt.savefig(bar_out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"AUROC bar chart saved → {bar_out}")

    log.info("Done.")


if __name__ == "__main__":
    main()
