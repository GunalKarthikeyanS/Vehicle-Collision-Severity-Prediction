"""Train the LightGBM model that was evaluated on the 2025-2026 crashes (trained on all crashes
up to 2024, same settings as run.py) and save it for serving:

    python export_model.py           (about 2-5 minutes)

Writes model/lightgbm.txt (LightGBM's own text format), model/features.json (what the feature
preparation learned) and model/metadata.json (decision thresholds and test results)."""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

from run import DATA, RESULTS, TEST_YEARS, make_model
from src.data import load
from src.features import CrashFeatures
from src.inference import save_features

OUT = Path("model")


def main():
    results_file = RESULTS / "results.json"
    if not results_file.exists():
        raise SystemExit("Run `python run.py` first: the decision thresholds come from its results.")
    results = json.loads(results_file.read_text())

    t0 = time.time()
    df = load(DATA)
    dev = df[df["YEAR"] < TEST_YEARS[0]]
    y = dev["SERIOUS_CRASH"].to_numpy()
    print(f"Training on {len(dev):,} crashes up to {TEST_YEARS[0] - 1}...")

    feats = CrashFeatures().fit(dev)
    X = feats.transform(dev)
    model, _ = make_model("lightgbm", pos_weight=(y == 0).sum() / max((y == 1).sum(), 1))
    model.fit(X, y)

    OUT.mkdir(exist_ok=True)
    model.booster_.save_model(str(OUT / "lightgbm.txt"))
    save_features(feats, OUT / "features.json")
    test = results["test"]["models"]["lightgbm"]
    thresholds = results["cv"]["thresholds"]
    (OUT / "metadata.json").write_text(json.dumps({
        "model": "LightGBM, trained on NYC crashes up to " + str(TEST_YEARS[0] - 1),
        "version": date.today().isoformat(),
        "train_rows": len(dev),
        "test": {"years": f"{TEST_YEARS[0]}-{TEST_YEARS[-1]}", "roc_auc": test["roc_auc"],
                 "pr_auc": test["pr_auc"]},
        "thresholds": {
            "high_recall": {"value": thresholds["recall_75"],
                            "test_precision": test["recall_75"]["precision"],
                            "test_recall": test["recall_75"]["recall"]},
            "balanced": {"value": thresholds["best_f1"],
                         "test_precision": test["best_f1"]["precision"],
                         "test_recall": test["best_f1"]["recall"]},
        },
        "known_values": {"borough": feats.categories_["BOROUGH"],
                         "vehicle_type": feats.categories_["VEHICLE_1"],
                         "contributing_factor": feats.categories_["FACTOR_1"]},
    }, indent=1), encoding="utf-8")

    print(f"Saved to {OUT}/ in {time.time() - t0:.0f}s:")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:16s} {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()