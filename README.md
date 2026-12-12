# Customer Churn Prediction & Segmentation — Digital Bank

End-to-end Business Analytics group project. This repository currently implements
**Modules 1–4** of the project plan:

1. Business understanding & synthetic data generation
2. Exploratory data analysis (EDA)
3. Data cleaning
4. Feature engineering + reusable preprocessing pipeline

> **No Jupyter notebooks are required.** Every analysis is a reproducible Python
> module or CLI command.

---

## 1. What is implemented

| Module | Code | Output |
|---|---|---|
| 1. Business understanding | `docs/business_problem.md` | KPIs, CLV/retention assumptions |
| 1. Data generation | `src/data_generation.py`, `src/schema.py` | `data/raw/`, `data/synthetic/` |
| 1. Data dictionary | `src/data_dictionary.py` | `reports/data_dictionary.md`, `.xlsx` |
| 2. EDA | `src/eda.py` | `reports/eda_insights.md`, `reports/figures/*.png` |
| 3. Cleaning | `src/cleaning.py` | `reports/cleaning_log.md`, cleaned parquet files |
| 4. Feature engineering | `src/features.py` | `data/processed/model_dataset.parquet`, `reports/feature_summary.md` |
| 4. Preprocessing pipeline | `src/pipeline.py` | `reports/pipeline_summary.md` |

Validation and guardrails live in `src/validation.py`.

---

## 2. Quickstart

```bash
# 1. Create an environment (Python 3.10+; tested on 3.13)
python -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Modules 1-4 end-to-end
python -m src.run_pipeline all
```

Run a single stage:

```bash
python -m src.run_pipeline generate   # synthetic data + dictionary + business doc
python -m src.run_pipeline clean      # cleaning + log
python -m src.run_pipeline eda        # figures + insight report
python -m src.run_pipeline features   # model dataset + feature summary + smoke test
```

Run the test suite:

```bash
pytest -q
```

---

## 3. Base dataset: Kaggle + documented fallback

The project requires the Kaggle dataset:

- **Bank Customer Churn Prediction** — <https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset>

Place the CSV at:

```text
data/raw/bank_churn.csv
```

If the file is absent, the pipeline generates a **documented synthetic fallback**
with the same schema so the code remains runnable. The fallback is marked in
`data/raw/.base_source` and in the data dictionary. Replace it with the real
Kaggle CSV before the final submission:

```bash
rm data/raw/bank_churn.csv data/raw/.base_source
# copy the real Kaggle CSV to data/raw/bank_churn.csv
python -m src.run_pipeline all
```

The fallback is **not** the Kaggle dataset. It exists only to keep the repository
reproducible without credentials.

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
3. **Never use `exited` to generate a feature.** The observed label is only the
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

## 6. Outputs

After `python -m src.run_pipeline all`:

```text
data/raw/bank_churn.csv                 # Kaggle file or fallback
data/raw/.base_source                   # "fallback" marker when applicable
data/synthetic/*.csv                    # four behavioural tables
data/processed/base_clean.parquet
data/processed/*_clean.parquet
data/processed/model_dataset.parquet    # 10,000 x 57 modelling table
reports/data_dictionary.md / .xlsx
reports/eda_insights.md
reports/figures/*.png                   # 8 EDA figures + 2 feature diagnostics
reports/cleaning_log.md
reports/feature_summary.md
reports/pipeline_summary.md
reports/run_summary.json
docs/business_problem.md
```

The smoke test in `reports/pipeline_summary.md` is a **validation check**, not
the final Module 5 model.

---

## 7. Project structure

```text
src/
├── config.py             # paths, seeds, business constants
├── schema.py             # column-level documentation
├── data_generation.py    # Module 1
├── data_dictionary.py
├── validation.py
├── cleaning.py           # Module 3
├── eda.py                # Module 2
├── features.py           # Module 4
├── pipeline.py           # preprocessing / training scaffolding
├── run_pipeline.py       # CLI orchestration
└── utils.py
tests/                    # pytest suite
docs/                     # business understanding + decisions
reports/                  # generated reports and figures
```

---

## 8. Status and next steps

- [x] Module 1 — Business understanding, synthetic data, data dictionary
- [x] Module 2 — EDA with quantified insights
- [x] Module 3 — Cleaning with before/after log
- [x] Module 4 — Feature engineering, imbalance handling, pipeline smoke test
- [ ] Module 5 — Classification (LR/RF/XGBoost) + segmentation (K-Means)
- [ ] Module 6 — FastAPI + Streamlit deployment
- [ ] Module 7 — Evidently monitoring + retraining triggers
- [ ] Module 8 — Final report, slides, demo

The next modelling stage should reuse `src/pipeline.py` and
`data/processed/model_dataset.parquet` without changing the feature logic.

---

## 9. Reproducibility notes

- Global seed: `RANDOM_SEED = 42` in `src/config.py`.
- All paths resolve from the repository root.
- Currency is USD for consistency with the Kaggle balance/salary fields.
- Business assumptions (CLV, campaign cost, retention success) are centralised
  in `src/config.py` and documented in `docs/business_problem.md`.
- Tested with Python 3.13, pandas 2.3, scikit-learn 1.9, imbalanced-learn 0.14.
