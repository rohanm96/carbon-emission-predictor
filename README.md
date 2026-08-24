# Carbon Footprint Estimator

Predicts an individual's **monthly carbon footprint (kg CO₂e)** from 19 lifestyle
inputs — diet, transport, household energy, waste and consumption habits.

Six regression models were benchmarked under **10-fold cross-validation** with
scaling fitted inside each fold; CatBoost won by a statistically significant
margin. The model ships as a containerised service exposing both a browser
calculator and a JSON REST API.

Published as *Analysis and Prediction of Individual Carbon Footprints*,
**5th IEEE ICPCSN 2025** — [IEEE Xplore](https://ieeexplore.ieee.org/document/11035913)

---

## Architecture

```mermaid
flowchart LR
    A[Raw survey CSV<br/>19 cols] --> B[features.py<br/>44 features]
    B --> C[train.py<br/>Pipeline: StandardScaler + CatBoost]
    C --> D[(artifacts/<br/>model.joblib<br/>metadata.json)]
    D --> E[inference.py<br/>cached load]
    E --> F[Flask UI<br/>GET /]
    E --> G[REST API<br/>POST /api/predict]
    F & G --> H[Docker → AWS EC2]
```

**The scaler and estimator are serialised as one object.** Inference therefore
cannot apply different preprocessing than training did — the failure mode where
a service returns `200 OK` while every prediction is quietly wrong.

---

## Results — 10-fold CV (mean ± sd)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **CatBoost** | **64.42 ± 1.84** | **88.79 ± 2.78** | 0.9924 ± 0.0005 |
| XGBoost | 105.67 ± 3.07 | 142.40 ± 5.91 | 0.9804 |
| Linear Regression | 176.23 ± 3.93 | 263.26 ± 5.80 | 0.9329 |
| SVR (linear) | 177.83 ± 4.56 | 273.23 ± 7.79 | 0.9278 |
| Random Forest | 225.54 ± 7.76 | 296.82 ± 10.20 | 0.9147 |
| Decision Tree | 308.61 ± 8.11 | 411.28 ± 14.77 | 0.8363 |

**Paired test, CatBoost vs XGBoost (n = 10 folds):** mean MAE advantage **41.26**,
95% CI **[38.99, 43.53]**, t = 41.14, *p* < 0.001. Wilcoxon W = 0.0 — CatBoost
won every fold.

Reproduce with `python train_cv.py`. Full output in
[`reports/cv_results.txt`](reports/cv_results.txt).

---

## Feature engineering — 19 raw → 44 features

| Step | Detail | Features |
|---|---|---:|
| Numeric passthrough | 6 columns unchanged | 6 |
| Conditional imputation | `Vehicle Type` filled from `Transport`, then `Transport` dropped | — |
| Multi-hot `Recycling` | Set-valued, not mutually exclusive | 4 |
| Multi-hot `Cooking_With` | Set-valued, not mutually exclusive | 5 |
| One-hot, drop-first | 10 categoricals, first alphabetical level dropped | 29 |
| | | **44** |

`Recycling` and `Cooking_With` are **multi-hot, not one-hot** — a person can
recycle paper *and* glass. One-hot would either lose information or explode into
2ⁿ combination classes.

---

## Quickstart

```bash
pip install -r requirements-dev.txt

# 1. download the dataset (see data/README.md) to data/raw/
# 2. reproduce the model comparison
python train_cv.py

# 3. fit and serialise the production pipeline
PYTHONPATH=src python -m carbon_predictor.train

# 4. serve
PYTHONPATH=src python -m carbon_predictor.api      # http://localhost:8000

# tests (fixtures only - no dataset or model required)
pytest -q
```

### Docker

```bash
docker build -t carbon-predictor .
docker run -p 8000:8000 carbon-predictor
curl localhost:8000/health
```

---

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Browser calculator (grocery bill in **INR**) |
| `POST /predict` | Form submission, re-renders the page |
| `GET /health` | `200` when the model is loaded, `503` otherwise |
| `GET /model-info` | Version, feature schema, CV metrics, limitations |
| `POST /api/predict` | JSON in / JSON out (grocery bill in **USD**) |

```bash
curl -X POST localhost:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "Monthly Grocery Bill": 230,
    "Vehicle Monthly Distance Km": 210,
    "Waste Bag Weekly Count": 4,
    "How Long TV PC Daily Hour": 7,
    "How Many New Clothes Monthly": 26,
    "How Long Internet Daily Hour": 1,
    "Recycling": ["Paper", "Metal"],
    "Cooking_With": ["Stove", "Oven"],
    "Body Type": "overweight", "Sex": "female", "Diet": "pescatarian",
    "How Often Shower": "daily", "Heating Energy Source": "coal",
    "Vehicle Type": "public", "Social Activity": "often",
    "Frequency of Traveling by Air": "frequently",
    "Waste Bag Size": "large", "Energy efficiency": "No"
  }'
```

```json
{
  "predicted_emission": 2438.11,
  "units": "kg CO2e per month",
  "model_trained_at": "2026-08-24T12:00:00+00:00"
}
```

Invalid input returns `400` with an actionable message:

```json
{ "error": "'Diet' must be one of ['omnivore', 'pescatarian', 'vegan', 'vegetarian'], got 'carnivore'" }
```

**Unit boundary:** the model's `Monthly Grocery Bill` feature is USD. The browser
form collects INR and converts at the input boundary via
`inference.INR_PER_USD` — a named, dated constant rather than a magic number.
The JSON API takes USD directly.

---

## Layout

```
src/carbon_predictor/
├── features.py    # canonical 44-feature contract, validation
├── train.py       # fit pipeline -> model.joblib + metadata.json
├── inference.py   # cached artifact load, INR->USD boundary
├── api.py         # Flask factory: UI + REST, one shared prediction path
└── templates/
train_cv.py        # 10-fold benchmark + paired significance test
tests/             # feature contract + API contract, fixtures only
```

---

## Limitations

**The dataset is synthetically generated.** Its target is a near-deterministic
function of the inputs, which is why R² reaches 0.992 with a fold standard
deviation of just 0.0005. The model is **not** validated against real behaviour,
and R² at that level on human behavioural data should be read as a signal that
something about the data is unusual — not that the model is exceptional. It is
reported here as a dataset property, not as predictive performance.

Also worth stating plainly:

- **Hyperparameters are untuned.** A tuned XGBoost might close the gap; nested CV
  would be required to tune without leaking into model selection.
- **Random Forest underperforms linear regression**, likely because default
  `max_features` subsampling is poorly suited to 44 mostly-binary columns. Not
  experimentally confirmed.
- **Predictions are point estimates.** No intervals; quantile regression or
  conformal prediction would be the fix.
- **The shipped artifact is refit on all data**, so it carries no held-out score
  of its own. Cross-validation measures the *procedure*, not this object.

