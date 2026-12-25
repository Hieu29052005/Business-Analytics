# Customer Churn Prediction & Segmentation — Digital Bank

End-to-end Business Analytics group project covering all eight modules: from the
Kaggle data to a churn model, customer segments, an API, a staff app,
monitoring, a final report and slides.

> **No Jupyter notebooks.** Every analysis is a reproducible Python module or CLI command.

**Read first:** [final report (PDF)](reports/final_report.pdf) ·
[slides (PPTX)](reports/final_slides.pptx) · [decisions](docs/decisions.md)

**Live demo:** _add the Streamlit and Render links here after deployment (section 6)._

## Main results

| | Result on 2,000 unseen customers |
|---|---|
| Churn model (XGBoost, 10 profile fields) | ROC-AUC 0.869, PR-AUC 0.719 (logistic: 0.775 / 0.479) |
| Contact the top 10% | reaches 42% of churners, lift 4.2 |
| Net value, assumed costs | USD 31,560, against 7,680 for contacting everyone |
| Segments | three, churn from 13% to 36% |

Behavioural data is **simulated**, as the brief requires. It did not improve the
churn model, so the model uses the Kaggle profile only. Segments rest on
simulated behaviour.

---

## 1. What is implemented

| Module | Code | Output |
|---|---|---|
| 1. Business understanding, data | `data_generation.py`, `synthetic_check.py`, `schema.py`, `data_dictionary.py` | `docs/business_problem.md`, `data/synthetic/`, `reports/data_dictionary.*`, `reports/synthetic_data_check.md` |
| 2. EDA | `eda.py` | `reports/eda_insights.md`, `reports/figures/` |
| 3. Cleaning | `cleaning.py`, `cleaning_check.py`, `validation.py` | `reports/cleaning_log.md` |
| 4. Features | `features.py`, `feature_selection.py`, `pipeline.py` | `reports/feature_summary.md`, `reports/feature_selection.md` |
| 5A. Churn model | `modeling.py` | `reports/model_report.md`, `models/churn_model.joblib` |
| 5B. Segments | `segmentation.py` | `reports/segmentation_report.md`, `models/segmenter.joblib` |
| 6. Deployment | `serving.py`, `api.py`, `app/streamlit_app.py` | API and staff app |
| 7. Monitoring | `monitoring.py` | `reports/monitoring_report.md`, Monitoring page in the app |
| 8. Report | `reporting.py`, `slides.py` | `reports/final_report.pdf`, `reports/final_slides.pptx` |

Code is in `src/` unless a path is given.

---

## 2. Quickstart

```bash
# Python 3.12+ (tested on 3.14)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.run_pipeline all        # all modules, about 3 minutes
pytest -q                             # tests
```

On macOS, if XGBoost cannot find `libomp`, run `brew install libomp`.

Single stages, in order:

```bash
python -m src.run_pipeline generate   # synthetic data, dictionary, business document
python -m src.run_pipeline clean      # cleaning, log and cleaning check
python -m src.run_pipeline eda        # figures and insights
python -m src.run_pipeline features   # model dataset
python -m src.run_pipeline train      # feature selection, churn model, segments, serving bundle
python -m src.run_pipeline monitor    # simulated months; add --batch file.csv for a real batch
python -m src.run_pipeline report     # PDF and PPTX
```

Run the application:

```bash
uvicorn src.api:app --reload              # API, docs at http://localhost:8000/docs
streamlit run app/streamlit_app.py        # staff app
API_URL=http://localhost:8000 streamlit run app/streamlit_app.py   # app through the API
```

---

## 3. Base dataset

`data/raw/bank_churn.csv` is the required Kaggle file:
**Bank Customer Churn Prediction**, <https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset>
(10,000 rows, 20.37% churn). The loader accepts its original column names.

If the file is missing, the pipeline generates a labelled synthetic fallback so
the code still runs, and marks it in `data/raw/.base_source`. Do not submit
results from the fallback.

---

## 4. Synthetic data design

The Kaggle base has demographics and account profile but **no transaction
history**. `src/data_generation.py` adds four tables keyed by `customer_id`:

| Table | Grain | Examples |
|---|---|---|
| `transactions` | customer × month | count, amount, end-of-month balance, channel |
| `engagement_monthly` | customer × month | app logins, session minutes, push opt-in |
| `complaints` | customer | complaint count/type, resolution rate/days |
| `channel_usage` | customer | ATM/mobile/branch/online shares |

### Latent-first generation (anti-leakage)

1. Sample latent scores from **observed base attributes**:
   `engagement_score`, `financial_stress`, `service_friction`,
   `digital_affinity`, `decline_risk`.
2. Generate behaviour conditionally on those latents.
3. Keep the tables consistent: channel shares are counted from the monthly
   transactions, app payments imply log-ins, and balances end at the Kaggle balance.
   `synthetic_check.py` stops the run if a rule is broken.
4. **Never use `exited` to generate a feature.** The observed label is only the
   target.

This avoids the classic failure mode where synthetic data encodes the answer
and a model reports an artificial AUC of 0.99.

---

## 5. Engineered features

`src/features.py` builds 38 behavioural features plus derived account ratios.
Highlights:

- **RFM**: recency, frequency, monetary, average ticket.
- **Trends**: 3-month ratio, linear monthly slope, declining flag.
- **Engagement**: login frequency/trend, days since last login, session minutes.
- **Service friction**: complaint count/rate, unresolved complaints.
- **Channels**: ATM/mobile/branch/online shares, digital share, channel entropy.
- **Derived account features**: balance/salary, products/tenure, high-value flag.

The train/test split happens **before** imputation, scaling or SMOTE. SMOTE is
embedded inside an imbalanced-learn pipeline, so it is fitted per training fold.

---

## 6. Deploy (free tiers)

The models and the scored customers are committed, so nothing is trained on the
host. Runtime packages are in `app/requirements.txt`.

1. Push the repository to GitHub.
2. **API on Render:** New > Blueprint > choose the repository. `render.yaml` does
   the rest. Check `https://<name>.onrender.com/health`.
3. **App on Streamlit Community Cloud:** New app > choose the repository > main
   file `app/streamlit_app.py`, Python 3.13. To use the API, add the environment
   secret `API_URL = "https://<name>.onrender.com"`. Without it the app loads the
   model itself.
4. Put both links in `LIVE_APP_URL` and `LIVE_API_URL` in `src/config.py`, add
   `TEAM_MEMBERS`, run `python -m src.run_pipeline report`, and add the links at
   the top of this file.

Free hosts sleep when idle: open the app a few minutes before a demo. The API has
no login, so never send it real customer data.

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /model` | Status, model version and test metrics |
| `POST /predict` | Risk, expected value, segment, action and drivers for one profile |
| `GET /customers?limit=&segment=&country=` | Call list, best expected value first |
| `GET /customers/{id}` | One stored customer |
| `GET /segments`, `GET /monitoring` | Segment profiles, monitoring history |

---

## 7. Reproducibility notes

- Seed `42`; business assumptions (lifetime value, cost, success rate), monitoring
  triggers and paths are in `src/config.py`. Currency is USD.
- The train/test split is made before any fitting, and the test split is scored once.
- Files in `reports/` and `docs/business_problem.md` are generated: change the
  generator, not the file.
- The report and slides read their numbers from `reports/metrics/*.json`.
- Models must be served with the package versions they were built with
  (`models/metadata.json`); `app/requirements.txt` pins them.
