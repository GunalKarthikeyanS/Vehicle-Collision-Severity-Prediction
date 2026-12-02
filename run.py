"""Run the experiments and write the results to results/.

    python run.py                    all steps (about 20-40 minutes on a laptop CPU)
    python run.py --steps cv         only cross-validation (then: test, ablation)

Steps
  cv        5-fold cross-validation of every model on crashes up to 2024 (a sample, for speed);
            also chooses the decision thresholds from out-of-fold predictions
  test      train on all crashes up to 2024, test on 2025-2026 (the "future")
  ablation  remove each engineered feature group and measure the change in PR-AUC
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import load
from src.features import FEATURE_GROUPS, CrashFeatures, one_hot

DATA = "data/crashes.csv"
TEST_YEARS = (2025, 2026)
CV_SAMPLE = 400_000      # rows of the training years used for cross-validation and ablation
SMALL_MODEL_SAMPLE = 500_000   # logistic regression and random forest train on at most this many rows
TARGET_RECALL = 0.75     # one decision threshold is chosen to catch 75% of serious crashes
SEED = 42
RESULTS = Path("results")
MODELS = ["majority baseline", "logistic regression", "random forest", "xgboost", "lightgbm"]


# ---------------------------------------------------------------- models
def make_model(name: str, pos_weight: float):
    """Returns (model, needs_one_hot)."""
    if name == "majority baseline":
        return DummyClassifier(strategy="prior"), True
    if name == "logistic regression":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced")), True
    if name == "random forest":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                      class_weight="balanced_subsample", n_jobs=-1,
                                      random_state=SEED), True
    if name == "xgboost":
        return XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
                             scale_pos_weight=pos_weight, eval_metric="logloss", n_jobs=-1,
                             random_state=SEED), False
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63,
                              min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, scale_pos_weight=pos_weight,
                              random_state=SEED, verbose=-1), False
    raise ValueError(name)


def fit_predict(name, train: pd.DataFrame, evaluate: pd.DataFrame, drop=()):
    """Fit features + model on `train`, return probabilities for `evaluate` and the fitted parts."""
    if name in ("logistic regression", "random forest") and len(train) > SMALL_MODEL_SAMPLE:
        train = train.sample(SMALL_MODEL_SAMPLE, random_state=SEED)
    y = train["SERIOUS_CRASH"].to_numpy()
    feats = CrashFeatures(drop=tuple(drop)).fit(train)
    X_train, X_eval = feats.transform(train), feats.transform(evaluate)
    model, needs_one_hot = make_model(name, pos_weight=(y == 0).sum() / max((y == 1).sum(), 1))
    if needs_one_hot:
        X_train = one_hot(X_train).astype(np.float32)
        X_eval = one_hot(X_eval).reindex(columns=X_train.columns, fill_value=0).astype(np.float32)
    model.fit(X_train, y)
    return model.predict_proba(X_eval)[:, 1], model, list(X_train.columns)


# ---------------------------------------------------------------- metrics
def scores(y, p, thresholds: dict | None = None) -> dict:
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
    for label, t in (thresholds or {}).items():
        pred = (p >= t).astype(int)
        out[label] = {"threshold": float(t), "precision": precision_score(y, pred, zero_division=0),
                      "recall": recall_score(y, pred), "f1": f1_score(y, pred)}
    return out


def choose_thresholds(y, p) -> dict:
    precision, recall, t = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    meets = np.where(recall >= TARGET_RECALL)[0]
    return {"best_f1": float(t[np.argmax(f1)]),
            f"recall_{int(TARGET_RECALL * 100)}": float(t[meets[-1]]),
            "default_0.5": 0.5}


# ---------------------------------------------------------------- steps
def cross_validate(dev: pd.DataFrame) -> dict:
    sample = dev.sample(min(CV_SAMPLE, len(dev)), random_state=SEED).reset_index(drop=True)
    y = sample["SERIOUS_CRASH"].to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(sample, y))
    results, oof = {}, np.zeros(len(sample))
    for name in MODELS:
        t0, fold_scores = time.time(), []
        for train_idx, val_idx in folds:
            p, _, _ = fit_predict(name, sample.iloc[train_idx], sample.iloc[val_idx])
            fold_scores.append(scores(y[val_idx], p))
            if name == "lightgbm":
                oof[val_idx] = p
        results[name] = {m: {"mean": float(np.mean([s[m] for s in fold_scores])),
                             "std": float(np.std([s[m] for s in fold_scores]))}
                         for m in ("roc_auc", "pr_auc")}
        print(f"  {name:20s} ROC-AUC {results[name]['roc_auc']['mean']:.3f} ± "
              f"{results[name]['roc_auc']['std']:.3f}   PR-AUC {results[name]['pr_auc']['mean']:.3f} ± "
              f"{results[name]['pr_auc']['std']:.3f}   ({time.time() - t0:.0f}s)")
    return {"rows": len(sample), "positive_rate": float(y.mean()), "models": results,
            "thresholds": choose_thresholds(y, oof)}


def time_test(dev: pd.DataFrame, test: pd.DataFrame, thresholds: dict) -> dict:
    y = test["SERIOUS_CRASH"].to_numpy()
    results, curves = {}, {}
    for name in MODELS:
        t0 = time.time()
        p, model, columns = fit_predict(name, dev, test)
        results[name] = scores(y, p, thresholds if name == "lightgbm" else None)
        curves[name] = precision_recall_curve(y, p)[:2]
        print(f"  {name:20s} ROC-AUC {results[name]['roc_auc']:.3f}   "
              f"PR-AUC {results[name]['pr_auc']:.3f}   ({time.time() - t0:.0f}s)")
        if name == "lightgbm":
            importance = pd.Series(model.booster_.feature_importance("gain"), index=columns)
            results[name]["importance"] = (importance / importance.sum()).sort_values(
                ascending=False).round(4).to_dict()

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (precision, recall) in curves.items():
        ax.plot(recall, precision, label=f"{name} (PR-AUC {results[name]['pr_auc']:.3f})")
    ax.set(xlabel="Recall (share of serious crashes caught)", ylabel="Precision",
           title=f"Test on {TEST_YEARS[0]}-{TEST_YEARS[-1]} crashes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "pr_curves.png", dpi=130)

    imp = pd.Series(results["lightgbm"]["importance"]).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax)
    ax.set(xlabel="Share of total gain", title="LightGBM feature importance")
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png", dpi=130)
    return {"train_rows": len(dev), "test_rows": len(test), "test_positive_rate": float(y.mean()),
            "models": results}


def ablation(dev: pd.DataFrame) -> dict:
    sample = dev.sample(min(CV_SAMPLE, len(dev)), random_state=SEED).reset_index(drop=True)
    y = sample["SERIOUS_CRASH"].to_numpy()
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(sample, y))

    def pr_auc(drop=()):
        return float(np.mean([average_precision_score(
            y[v], fit_predict("lightgbm", sample.iloc[t], sample.iloc[v], drop)[0]) for t, v in folds]))

    full = pr_auc()
    print(f"  all features         PR-AUC {full:.4f}")
    out = {"all features": full}
    for group, cols in FEATURE_GROUPS.items():
        out[group] = pr_auc(cols)
        print(f"  without {group:22s} PR-AUC {out[group]:.4f}   change {out[group] - full:+.4f}")
    return out


# ---------------------------------------------------------------- report
def write_summary(r: dict) -> None:
    lines = ["# Results", ""]
    if "cv" in r:
        cv = r["cv"]
        lines += [f"## Cross-validation (5-fold, {cv['rows']:,} crashes up to {TEST_YEARS[0] - 1}, "
                  f"{cv['positive_rate']:.1%} serious)", "",
                  "| Model | ROC-AUC | PR-AUC |", "|---|---|---|"]
        for name, m in cv["models"].items():
            lines.append(f"| {name} | {m['roc_auc']['mean']:.3f} ± {m['roc_auc']['std']:.3f} | "
                         f"{m['pr_auc']['mean']:.3f} ± {m['pr_auc']['std']:.3f} |")
        lines.append("")
    if "test" in r:
        t = r["test"]
        lines += [f"## Time-based test (train: {t['train_rows']:,} crashes up to {TEST_YEARS[0] - 1}; "
                  f"test: {t['test_rows']:,} crashes in {TEST_YEARS[0]}-{TEST_YEARS[-1]}, "
                  f"{t['test_positive_rate']:.1%} serious)", "",
                  "| Model | ROC-AUC | PR-AUC |", "|---|---|---|"]
        for name, m in t["models"].items():
            lines.append(f"| {name} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} |")
        lgbm = t["models"]["lightgbm"]
        lines += ["", "LightGBM at different decision thresholds (chosen on cross-validation, not on the test):", "",
                  "| Threshold | Value | Precision | Recall | F1 |", "|---|---|---|---|---|"]
        for label, m in lgbm.items():
            if isinstance(m, dict) and "threshold" in m:
                lines.append(f"| {label} | {m['threshold']:.3f} | {m['precision']:.3f} | "
                             f"{m['recall']:.3f} | {m['f1']:.3f} |")
        lines.append("")
    if "ablation" in r:
        a = r["ablation"]
        full = a["all features"]
        lines += ["## Ablation (LightGBM, 3-fold PR-AUC)", "",
                  "| Removed | PR-AUC | Change |", "|---|---|---|", f"| nothing | {full:.4f} | |"]
        for group, v in a.items():
            if group != "all features":
                lines.append(f"| {group} | {v:.4f} | {v - full:+.4f} |")
        lines.append("")
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--steps", nargs="+", default=["cv", "test", "ablation"],
                    choices=["cv", "test", "ablation"])
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}

    t0 = time.time()
    df = load(args.data)
    dev, test = df[df["YEAR"] < TEST_YEARS[0]], df[df["YEAR"].isin(TEST_YEARS)]
    print(f"Loaded {len(df):,} crashes in {time.time() - t0:.0f}s: {len(dev):,} up to "
          f"{TEST_YEARS[0] - 1}, {len(test):,} in {TEST_YEARS[0]}-{TEST_YEARS[-1]}")
    results["serious_rate_by_year"] = df.groupby("YEAR")["SERIOUS_CRASH"].mean().round(4).to_dict()

    if "cv" in args.steps:
        print("\nCross-validation")
        results["cv"] = cross_validate(dev)
    if "test" in args.steps:
        if "cv" not in results:
            raise SystemExit("Run the cv step first: it chooses the decision thresholds.")
        print("\nTime-based test")
        results["test"] = time_test(dev, test, results["cv"]["thresholds"])
    if "ablation" in args.steps:
        print("\nAblation")
        results["ablation"] = ablation(dev)

    path.write_text(json.dumps(results, indent=1, default=str))
    write_summary(results)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. See results/summary.md")


if __name__ == "__main__":
    main()