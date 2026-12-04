# Vehicle Collision Severity Prediction

Predicting whether a New York City motor vehicle crash injures or kills someone, from information available when the crash is reported: time, location, vehicles involved and contributing factors. Built on 2.3 million NYC crash records (2012–2026), with cross-validation, a test on future years, an ablation study of every engineered feature, and the final model **served as an API in Docker and deployed on AWS EC2**.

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

## Serving: prediction API, Docker and AWS

The evaluated LightGBM model (trained on crashes up to 2024, the exact model behind the test results above) is served by a **FastAPI** service, packaged with **Docker**, and deployed on **AWS EC2**.

```
crash report (JSON) → same cleaning as training (src/data.py) → same features (CrashFeatures)
                    → LightGBM → risk score + flags at the two thresholds chosen on cross-validation
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | Scores one crash report: time, borough, coordinates, street, up to 5 vehicle types, 2 contributing factors |
| `GET /model` | Test results, decision thresholds, and the vehicle types and causes the model knows |
| `GET /health` | Service status |
| `/docs` | Interactive page to try the API in the browser |

Example: a late-night Brooklyn crash between a sedan and an e-bike, caused by driver inattention, scores **0.93** (flagged at both thresholds); a daytime Queens crash between two sedans following too closely scores **0.52** (flagged only at the high-recall threshold).

![Prediction from the deployed API](results/api_predict.png)

**How serving stays consistent with training:**
- The API turns each request into a row in the original CSV's format and runs it through the **same** `prepare()` function and `CrashFeatures` used in training. A test checks that a crash sent to the API gets exactly the same features as the same crash read from the CSV.
- **No pickle files:** the model is saved in LightGBM's own text format (3.5 MB) and the feature preparation as JSON (0.6 MB), so the server doesn't depend on matching library versions for unpickling. Library versions in the container are pinned to the ones used for training anyway.

**Deployment (December 2026):** the Docker image (`gunalsaravanan13/crash-severity-api` on Docker Hub, about 160 MB compressed) runs on an AWS EC2 `t3.micro` instance in us-east-2. A startup script installs Docker and starts the container on first boot; the firewall opens only port 80, with no remote-login port. The live demo runs on the AWS Free plan, so it may be offline later; the screenshots below show it running.

![EC2 instance running](results/aws_ec2_running.png)
![Model information served by the API](results/api_model_info.png)

**Note on the score:** the model was trained with class weighting so it pays more attention to serious crashes, which pushes scores upward. It ranks crashes well (PR-AUC 0.726), and the flags use thresholds chosen on cross-validation, but the score is not a calibrated probability: 0.93 doesn't mean exactly 93 in 100 such crashes involve an injury. Calibration is a possible next step.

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
| Notebook only | Prediction API (FastAPI), Docker image, deployment on AWS EC2, tests |

The original reported LightGBM recall 0.77 at precision 0.35 (F1 0.48). Those numbers are not directly comparable with the ones above: they come from a different subset of the data and a random split, with 27% serious crashes instead of 44%, and precision rises when positives are more common.

## Limitations

- **Recorded data, not all crashes:** the drop in recorded crashes after 2019 suggests changes in what gets reported, which shifts the share of serious crashes. The model learns from what was recorded.
- **"Serious" means anyone injured or killed**, so a minor injury counts the same as a fatality.
- **Contributing factors are filled in by police after the crash**, so in a real-time setting they may not be available as early as time and location.
- **Hyperparameters were not tuned**; all models use reasonable fixed settings. Cross-validation and the ablation use a 400,000-crash sample for speed.
- **The API returns a risk score, not a calibrated probability** (see the note above), and the demo server has no HTTPS or authentication.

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
python export_model.py            # train and save the model for serving (about 1 minute)
pytest -q                         # 6 tests: serving matches training, API behaviour
```

**The API** (the saved model is included in `model/`, so the data isn't needed to run it):

```
uvicorn api:app --port 8000                          # then open http://127.0.0.1:8000/docs
docker build -t crash-severity-api .                 # or in Docker
docker run --rm -p 8000:8000 crash-severity-api
```

**Deploy on AWS EC2:** launch an Amazon Linux 2023 instance (x86, t3.micro), allow inbound HTTP (port 80), and use this as its user data:

```bash
#!/bin/bash
dnf install -y docker
systemctl enable --now docker
docker run -d --restart unless-stopped -p 80:8000 --name crash-api gunalsaravanan13/crash-severity-api:1.0
```

## Project structure

```
├── run.py                 cross-validation, time-based test, ablation, charts, summary
├── export_model.py        trains the evaluated model and saves it for serving
├── api.py                 FastAPI service: /predict, /model, /health
├── Dockerfile             container for the API (pinned versions in requirements-serve.txt)
├── src/
│   ├── data.py            load the CSV, build the target and features (prepare() is shared with the API)
│   ├── features.py        category handling and street risk score (learned on training data only)
│   └── inference.py       turns one crash report into model input; loads the saved model
├── model/                 lightgbm.txt, features.json, metadata.json
├── tests/                 serving-matches-training tests and API tests
├── results/               summary.md, results.json, charts, deployment screenshots
└── legacy/                the original team notebook
```

## Credits

The original notebook (in [`legacy/`](legacy/)) was built as a team project. The rebuilt pipeline, evaluation, prediction API and AWS deployment are by **Gunal Karthikeyan Saravanan**.