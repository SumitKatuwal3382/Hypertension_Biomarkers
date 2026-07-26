"""
Fairness analysis for hypertension ML models across ancestry groups.

Metrics (equivalent to AI Fairness 360):
  - Statistical Parity Difference  (demographic parity)
  - Equal Opportunity Difference   (TPR parity)
  - Average Odds Difference        (joint TPR + FPR parity)
  - Disparate Impact               (ratio of positive prediction rates)

All metrics computed via out-of-fold cross-validation predictions
to avoid data leakage.

Fair thresholds (industry standard):
  |Statistical Parity Difference| <= 0.1
  |Equal Opportunity Difference| <= 0.1
  Disparate Impact in [0.8, 1.25]

Output:
  results/tables/fairness_group_metrics.csv   — per-group performance
  results/tables/fairness_pairwise.csv        — pairwise fairness metrics
  results/figures/fairness_heatmap.png        — visual summary
  results/figures/fairness_barplot.png        — AUROC + fairness bars

Usage:
    python fairness_metrics.py
    python fairness_metrics.py --gse merged_blood_HTN --n_features 100
"""

import os
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, accuracy_score,
                             confusion_matrix, f1_score)
import xgboost as xgb

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_DIR  = os.path.join(BASE, "data", "processed")
META_DIR  = os.path.join(BASE, "data", "metadata")
TABLE_DIR = os.path.join(BASE, "results", "tables")
FIG_DIR   = os.path.join(BASE, "results", "figures")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def get_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "SVM": Pipeline([
            ("sc", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
        ]),
        "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                      eval_metric="logloss", random_state=42, n_jobs=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    }


# ---------------------------------------------------------------------------
# Fairness metrics — equivalent to AI Fairness 360 formulas
# ---------------------------------------------------------------------------

def group_confusion(y_true, y_pred):
    """Return (tn, fp, fn, tp) safely even with single-class groups."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = cm[0, 0], 0, 0, 0
    return int(tn), int(fp), int(fn), int(tp)


def group_metrics(y_true, y_pred, y_prob):
    """Per-group metrics dict."""
    tn, fp, fn, tp = group_confusion(y_true, y_pred)
    n = len(y_true)
    tpr  = tp / (tp + fn) if (tp + fn) > 0 else float("nan")  # recall / sensitivity
    fpr  = fp / (fp + tn) if (fp + tn) > 0 else float("nan")  # fall-out
    tnr  = tn / (tn + fp) if (tn + fp) > 0 else float("nan")  # specificity
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else float("nan")  # precision
    ppr  = (tp + fp) / n  if n > 0 else float("nan")           # positive prediction rate
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan")
    acc   = accuracy_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, zero_division=0)
    return dict(n=n, tp=tp, fp=fp, tn=tn, fn=fn,
                tpr=tpr, fpr=fpr, tnr=tnr, ppv=ppv, ppr=ppr,
                auroc=auroc, accuracy=acc, f1=f1)


def pairwise_fairness(m1, m2, label1, label2):
    """
    Compute standard AIF360-equivalent fairness metrics between two groups.
    Convention: group1 = unprivileged (minority), group2 = reference.
    All differences are (group1 - group2).
    """
    spd = m1["ppr"] - m2["ppr"]          # Statistical Parity Difference
    eod = m1["tpr"] - m2["tpr"]          # Equal Opportunity Difference
    aod = 0.5 * ((m1["fpr"] - m2["fpr"]) + eod)  # Average Odds Difference
    di  = (m1["ppr"] / m2["ppr"]) if m2["ppr"] > 0 else float("nan")  # Disparate Impact

    return {
        "group_1": label1,
        "group_2": label2,
        "stat_parity_diff":    round(spd, 4),
        "equal_opp_diff":      round(eod, 4),
        "avg_odds_diff":       round(aod, 4),
        "disparate_impact":    round(di,  4) if not np.isnan(di) else float("nan"),
        "fair_spd":   bool(abs(spd) <= 0.10),
        "fair_eod":   bool(abs(eod) <= 0.10),
        "fair_di":    bool(0.80 <= di <= 1.25) if not np.isnan(di) else False,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gse",        default="merged_blood_HTN",
                        help="Dataset prefix (default: merged_blood_HTN)")
    parser.add_argument("--ancestry_col", default="ancestry",
                        help="Metadata column for ancestry groups")
    parser.add_argument("--label_col",    default="hypertension_bin",
                        help="Metadata column for binary outcome")
    parser.add_argument("--n_features",   type=int, default=100,
                        help="Number of top-variance features to use")
    parser.add_argument("--n_splits",     type=int, default=5,
                        help="CV folds (reduced automatically for small groups)")
    args = parser.parse_args()

    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)

    # ── Load ────────────────────────────────────────────────────────────────
    expr_path = os.path.join(PROC_DIR, f"{args.gse}_processed.csv")
    meta_path = os.path.join(META_DIR,  f"{args.gse}_metadata.csv")
    log.info(f"Loading {args.gse} ...")
    expr = pd.read_csv(expr_path, index_col=0)
    meta = pd.read_csv(meta_path, index_col="sample_id")

    shared = expr.columns.intersection(meta.index)
    expr = expr[shared]
    meta = meta.loc[shared]
    log.info(f"Expression: {expr.shape}  |  Metadata: {meta.shape}")

    # ── Features ────────────────────────────────────────────────────────────
    var      = expr.var(axis=1)
    features = var.nlargest(args.n_features).index.tolist()
    X        = expr.loc[features].T.values
    y        = meta[args.label_col].values.astype(int)
    ancestry = meta[args.ancestry_col]

    unique_anc  = sorted(ancestry.unique())
    min_class   = min((ancestry == a).sum() for a in unique_anc)
    n_splits    = max(2, min(args.n_splits, int(min_class)))
    log.info(f"Samples: {len(y)}  |  HTN=1: {y.sum()}  |  Groups: {unique_anc}")
    log.info(f"Features: {len(features)}  |  CV folds: {n_splits}")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    models = get_models()

    all_group = []
    all_pairs = []

    for model_name, model in models.items():
        log.info(f"\n--- {model_name} ---")

        y_pred = cross_val_predict(model, X, y, cv=cv, method="predict")
        y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

        # Per-group metrics
        grp_m = {}
        for anc in unique_anc:
            mask = (ancestry == anc).values
            if mask.sum() < 4:
                log.warning(f"  Skipping {anc}: only {mask.sum()} samples")
                continue
            m = group_metrics(y[mask], y_pred[mask], y_prob[mask])
            m.update({"model": model_name, "ancestry": anc})
            grp_m[anc] = m
            all_group.append(m)
            log.info(f"  {anc:20s}  AUROC={m['auroc']:.3f}  TPR={m['tpr']:.3f}  "
                     f"FPR={m['fpr']:.3f}  PPR={m['ppr']:.3f}")

        # Pairwise fairness
        anc_list = list(grp_m.keys())
        for i in range(len(anc_list)):
            for j in range(i + 1, len(anc_list)):
                g1, g2 = anc_list[i], anc_list[j]
                row = pairwise_fairness(grp_m[g1], grp_m[g2], g1, g2)
                row["model"] = model_name
                all_pairs.append(row)
                log.info(f"  [{g1} vs {g2}]  SPD={row['stat_parity_diff']:+.3f}  "
                         f"EOD={row['equal_opp_diff']:+.3f}  "
                         f"DI={row['disparate_impact']:.3f}  "
                         f"Fair(SPD)={row['fair_spd']}  Fair(DI)={row['fair_di']}")

    # ── Save tables ──────────────────────────────────────────────────────────
    df_group = pd.DataFrame(all_group)
    df_pairs = pd.DataFrame(all_pairs)

    group_path = os.path.join(TABLE_DIR, f"{args.gse}_fairness_group.csv")
    pairs_path = os.path.join(TABLE_DIR, f"{args.gse}_fairness_pairwise.csv")
    df_group.to_csv(group_path, index=False)
    df_pairs.to_csv(pairs_path, index=False)
    log.info(f"\nGroup metrics → {group_path}")
    log.info(f"Pairwise      → {pairs_path}")

    # ── Figure 1: AUROC by model + ancestry (grouped bar) ───────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    pivot_auroc = df_group.pivot_table(index="ancestry", columns="model", values="auroc")
    pivot_auroc.plot(kind="bar", ax=axes[0], colormap="tab10", edgecolor="white")
    axes[0].axhline(0.5, color="gray", linestyle="--", lw=0.8, label="random")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("AUROC")
    axes[0].set_title("AUROC by Ancestry Group", fontsize=11)
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="Model", fontsize=8)

    # Fairness metrics heatmap (Statistical Parity Difference, averaged over models)
    avg_spd = (df_pairs.groupby(["group_1", "group_2"])["stat_parity_diff"]
               .mean().reset_index())

    anc_all = sorted(set(df_pairs["group_1"]) | set(df_pairs["group_2"]))
    mat = pd.DataFrame(np.zeros((len(anc_all), len(anc_all))), index=anc_all, columns=anc_all)
    for _, r in avg_spd.iterrows():
        mat.loc[r["group_1"], r["group_2"]] = r["stat_parity_diff"]
        mat.loc[r["group_2"], r["group_1"]] = -r["stat_parity_diff"]

    im = axes[1].imshow(mat.values, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    axes[1].set_xticks(range(len(anc_all)))
    axes[1].set_yticks(range(len(anc_all)))
    axes[1].set_xticklabels(anc_all, rotation=30, ha="right", fontsize=9)
    axes[1].set_yticklabels(anc_all, fontsize=9)
    axes[1].set_title("Statistical Parity Difference\n(avg across models, row − col)", fontsize=10)
    for i in range(len(anc_all)):
        for j in range(len(anc_all)):
            val = mat.values[i, j]
            axes[1].text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=9,
                         color="white" if abs(val) > 0.25 else "black")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.suptitle(f"Fairness Analysis — {args.gse}", fontsize=12, y=1.01)
    plt.tight_layout()
    fig1_path = os.path.join(FIG_DIR, f"{args.gse}_fairness_auroc_spd.png")
    plt.savefig(fig1_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Figure 1 → {fig1_path}")

    # ── Figure 2: All fairness metrics per model per pair ───────────────────
    metric_cols = ["stat_parity_diff", "equal_opp_diff", "avg_odds_diff"]
    metric_labels = ["Stat. Parity Diff", "Equal Opp. Diff", "Avg Odds Diff"]
    pair_labels = df_pairs.apply(lambda r: f"{r['group_1'][:3]} vs {r['group_2'][:3]}", axis=1)
    df_pairs["pair"] = pair_labels

    model_names = list(models.keys())
    n_models = len(model_names)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5), sharey=True)
    if n_models == 1:
        axes = [axes]

    colors = {"stat_parity_diff": "#e15759", "equal_opp_diff": "#4e79a7", "avg_odds_diff": "#f28e2b"}

    for ax, mname in zip(axes, model_names):
        sub = df_pairs[df_pairs["model"] == mname]
        x = np.arange(len(sub))
        width = 0.25
        for k, (col, lbl) in enumerate(zip(metric_cols, metric_labels)):
            ax.bar(x + k * width, sub[col].values, width=width,
                   color=colors[col], label=lbl, alpha=0.85, edgecolor="white")
        ax.axhline(0,    color="black", lw=0.8)
        ax.axhline( 0.1, color="green", lw=0.8, linestyle="--", alpha=0.6)
        ax.axhline(-0.1, color="green", lw=0.8, linestyle="--", alpha=0.6)
        ax.set_xticks(x + width)
        ax.set_xticklabels(sub["pair"].values, rotation=20, ha="right", fontsize=9)
        ax.set_title(mname, fontsize=10)
        ax.set_ylim(-0.7, 0.7)
        if ax == axes[0]:
            ax.set_ylabel("Metric value  (0 = perfectly fair)")
            ax.legend(fontsize=8)
        # Green zone annotation
        ax.fill_between([-0.5, len(sub) - 0.5 + width * 2], -0.1, 0.1,
                        color="green", alpha=0.07, zorder=0)

    plt.suptitle(f"Fairness Metrics by Model — {args.gse}\n"
                 f"Green band = fair zone (|metric| ≤ 0.1)", fontsize=11)
    plt.tight_layout()
    fig2_path = os.path.join(FIG_DIR, f"{args.gse}_fairness_metrics.png")
    plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Figure 2 → {fig2_path}")

    # ── Summary ──────────────────────────────────────────────────────────────
    log.info("\n=== FAIRNESS SUMMARY ===")
    summary = (df_pairs.groupby("model")[["stat_parity_diff", "equal_opp_diff",
                                          "avg_odds_diff", "disparate_impact"]]
               .mean().round(3))
    log.info("\n" + summary.to_string())

    fair_counts = df_pairs.groupby("model")[["fair_spd", "fair_eod", "fair_di"]].sum()
    total_pairs = df_pairs.groupby("model").size()
    log.info("\nFair pairs / total pairs per model:")
    for m in fair_counts.index:
        n = total_pairs[m]
        log.info(f"  {m:15s}  SPD fair={int(fair_counts.loc[m,'fair_spd'])}/{n}  "
                 f"EOD fair={int(fair_counts.loc[m,'fair_eod'])}/{n}  "
                 f"DI  fair={int(fair_counts.loc[m,'fair_di'])}/{n}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()
