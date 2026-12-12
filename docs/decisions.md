# Decisions Log (ADR)

Short records of decisions that affect reproducibility or grading.

## D-001 — Keep the pipeline runnable without Kaggle credentials

- **Decision:** if `data/raw/bank_churn.csv` is absent, generate a documented
  Kaggle-shaped fallback and mark it in `data/raw/.base_source`.
- **Reason:** the repository must run end-to-end for every teammate and reviewer.
- **Consequence:** the fallback is clearly labelled in the data dictionary and
  must be replaced with the real Kaggle CSV before the final submission.

## D-002 — Latent-first synthetic generation

- **Decision:** sample engagement, financial stress, service friction, digital
  affinity and decline risk from observed base attributes, then generate
  behaviour conditionally on those latents.
- **Reason:** avoids target leakage and gives every synthetic field a business
  story that can be defended in the report.
- **Consequence:** no synthetic field is generated directly from `exited`.

## D-003 — Flag outliers instead of deleting them

- **Decision:** IQR outliers are counted and kept; impossible values (negative
  balance, age outside 18-100) are treated as missing and imputed.
- **Reason:** a high balance can be a genuine high-value customer; deleting it
  would bias CLV-weighted retention.
- **Consequence:** robust scaling / tree models are preferred in Module 5.

## D-004 — Split before preprocessing, SMOTE inside the pipeline

- **Decision:** train/test split is performed on raw features. Imputation,
  scaling, one-hot encoding and SMOTE live inside the pipeline.
- **Reason:** prevents the most common leakage mistake in student projects.
- **Consequence:** cross-validation is safe and the pipeline can be serialised
  for deployment.

## D-005 — USD as the single currency

- **Decision:** use USD for balance, salary, transaction and CLV fields.
- **Reason:** the Kaggle balance/salary fields are in a euro/dollar-like scale;
  one currency avoids meaningless mixed units.
- **Consequence:** business assumptions in `src/config.py` are also in USD.

## D-006 — No notebooks

- **Decision:** analysis, figures and reports are produced by Python modules.
- **Reason:** reproducible CLI runs, easier code review, simpler CI.
- **Consequence:** `python -m src.run_pipeline <stage>` is the source of truth.

## D-007 — Report and slides in English

- **Decision:** final report and slides are written in English; internal
  discussion can remain Vietnamese.
- **Reason:** agreed team preference and portfolio value.
