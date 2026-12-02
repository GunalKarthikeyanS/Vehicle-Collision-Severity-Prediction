# Vehicle Collision Severity Prediction

Predicting whether a New York City motor vehicle crash injures or kills someone, from information available when the crash is reported: time, location, vehicles involved and contributing factors. Built on 2.3 million NYC crash records (2012–2026), with cross-validation, a test on future years and an ablation study of every engineered feature.

## Results

**Best model: LightGBM.** Trained on crashes up to 2024 and tested on 162,283 crashes from 2025–2026:

| Decision threshold | Precision | Recall | F1 |
|---|---|---|---|
| Set to catch 75% of serious crashes (on cross-validation) | 0.553 | **0.825** | **0.662** |
| Default 0.5 | 0.583 | 0.741 | 0.653 |

Thresholds were chosen on cross-validation, never on the test data.

### Model comparison

| Model | ROC-AUC (5-fold CV) | PR-AUC (5-fold CV) | ROC-AUC (2025–26 test) | PR-AUC (2025–26 test) |
|---|---|---|---|---|
| Majority baseline | 0.500 | 0.235 | 0.500 | 0.442 |
| Logistic regression | 0.756 ± 0.001 | 0.539 ± 0.003 | 0.729 | 0.689 |
| Random forest | 0.793 ± 0.000 | 0.606 ± 0.003 | 0.729 | 0.711 |
| XGBoost | 0.791 ± 0.001 | 0.606 ± 0.003 | 0.742 | 0.719 |
| **LightGBM** | **0.799 ± 0.001** | **0.617 ± 0.003** | **0.747** | **0.726** |

Cross-validation: 400,000 crashes sampled from 2012–2024 (23.5% serious). A model that ranks at random scores PR-AUC equal to the share of serious crashes, so LightGBM's 0.617 is 2.6× better than chance.

![Precision-recall curves on the 2025–2026 test](results/pr_curves.png)

### Which features matter (ablation)

Each feature group was removed in turn and LightGBM re-trained (3-fold cross-validation):

| Removed | PR-AUC | Change |
|---|---|---|
| nothing | 0.615 | |
| contributing factors | 0.551 | **−0.065** |
| bike involved | 0.569 | **−0.047** |
| number of vehicles | 0.591 | −0.025 |
| vehicle type | 0.597 | −0.018 |
| street risk score | 0.607 | −0.009 |
| coordinates | 0.611 | −0.005 |
| time of day / week / month | 0.613 | −0.003 |
| borough | 0.615 | −0.001 |
| late night (0–5 AM) | 0.616 | +0.000 |

![LightGBM feature importance](results/feature_importance.png)

## Findings

- **The share of serious crashes nearly doubled after 2019.** It was 17–21% every year from 2012 to 2019, then rose to 30% in 2020 and 44% by 2024–2026, while the total number of recorded crashes fell from about 230,000 a year to about 85,000. Tested on 2025–2026, ROC-AUC drops from 0.799 (cross-validation) to 0.747: the model is less sharp on the future period it would actually be used for. A random train/test split would have hidden this.
- **A capitalization bug had removed one of the strongest features.** The original version searched vehicle types for lowercase "bike", but NYC records them as "Bike" and "E-Bike", so only 0.03% of crashes were flagged. Matching case-insensitively across all five vehicles (and excluding motorbikes) flags about 1.1%, and the ablation ranks bike involvement as the second most useful feature.
- **Contributing factors matter most**, followed by bike involvement and the number of vehicles involved (a new feature). Borough and the late-night flag add nothing once coordinates and hour are included.
- **The decision threshold matters as much as the model.** The threshold that maximized F1 on cross-validation was not the best on 2025–2026 data, because the share of serious crashes changed.

## What changed from the original version

The original team notebook is kept in [`legacy/`](legacy/). This version rebuilds the pipeline:

| Original | Now |
|---|---|
| Dropped every crash with an "Unspecified" contributing factor (about a third of the data), then every crash without a borough (mostly highway crashes): about 704,000 of 2.2 million rows were kept | All 2.3 million crashes are used; "Unspecified" and "Unknown" borough are categories |
| Street risk score computed on all data, including test rows | Computed from training rows only |
| Bike flag matched lowercase "bike" in vehicle 1 only (0.03% of crashes) | Case-insensitive across all five vehicles (1.1%) |
| One random 80/20 split | 5-fold cross-validation and a test on later years |
| Accuracy and classification reports at a fixed 0.5 threshold | ROC-AUC and PR-AUC, plus thresholds chosen on cross-validation |
| "Engineered features significantly helped" (not tested) | Ablation study of every feature group |
| — | New feature: number of vehicles involved |

The original reported LightGBM recall 0.77 at precision 0.35 (F1 0.48). Those numbers are not directly comparable with the ones above: they come from a different subset of the data and a random split, with 27% serious crashes instead of 44%, and precision rises when positives are more common.

## Limitations

- **Recorded data, not all crashes:** the drop in recorded crashes after 2019 suggests changes in what gets reported, which shifts the share of serious crashes. The model learns from what was recorded.
- **"Serious" means anyone injured or killed**, so a minor injury counts the same as a fatality.
- **Contributing factors are filled in by police after the crash**, so in a real-time setting they may not be available as early as time and location.
- **Hyperparameters were not tuned**; all models use reasonable fixed settings. Cross-validation and the ablation use a 400,000-crash sample for speed.

## Run it

**Requirements:** Python 3.10+

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Data:** download the CSV from [NYC Open Data: Motor Vehicle Collisions – Crashes](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95) (Export → CSV) and save it as `data/crashes.csv`. The results above use the file downloaded on December 1, 2026 (2,309,514 crashes).

```
python run.py                     # everything, about 12 minutes on a laptop CPU
python run.py --steps cv          # or single steps: cv, test, ablation
```

Results are written to [`results/`](results/): `summary.md`, `results.json` and the two charts.

## Project structure

```
├── run.py             cross-validation, time-based test, ablation, charts, summary
├── src/
│   ├── data.py        load the CSV, build the target and features
│   └── features.py    category handling and street risk score (learned on training data only)
├── results/           summary.md, results.json, charts
└── legacy/            the original team notebook
```

## Credits

The original notebook (in [`legacy/`](legacy/)) was built as a team project. The whole rebuilt are by **Gunal Karthikeyan Saravanan**.