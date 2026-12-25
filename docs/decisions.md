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

## D-008 — Replace the fallback with the Kaggle file

- **Decision:** `data/raw/bank_churn.csv` is now the real gauravtopre file; the
  loader maps its column names. D-001 still covers the missing-file case.
- **Consequence:** every report was regenerated. The label has no date, so "next
  quarter" stays a stated assumption.

## D-009 — Prove cleaning on a damaged copy

- **Decision:** `cleaning_check.py` plants known defects in a copy, cleans it with
  the production code and logs before/after. Raw validation only reports;
  validation after cleaning is strict.
- **Reason:** the sources are already clean, so their log shows no repairs.
- **Consequence:** these defects are labelled as artificial everywhere and never
  reach the modelling data.

## D-010 — Break-even threshold instead of 0.5

- **Decision:** contact when P(churn) >= 45 / (1,200 x 20%) = 18.75%.
- **Reason:** it follows from the business case and needs usable probabilities.
  Cross-validation puts the best threshold at almost the same value.

## D-011 — Choose the model by the one-standard-error rule on PR-AUC

- **Decision:** among setups within one standard error of the best
  cross-validated PR-AUC, prefer fewer features, then the lower Brier score.
- **Consequence:** XGBoost on the ten Kaggle fields, without SMOTE. Simulated
  behaviour and SMOTE were tested and did not help.
- **Note:** before this rule was written, a quick exploratory cross-validation
  (logistic regression and random forest) was run on all 10,000 rows, so the test
  split was not completely unseen during early exploration.

## D-012 — Behavioural segments, kept out of the churn model

- **Decision:** K-Means on transactions, value, logins, complaints and digital
  share; k by a fixed rule (stability, size, silhouette). Recency was left out
  because more than 80% of customers share one value. A few feature sets were
  compared before these five were fixed.
- **Update:** with the revised simulated data (D-015) the same rule gives three
  segments instead of four. Features and rule were not changed; the persona names
  were, because the old naming did not recognise a cluster defined by complaints.
- **Consequence:** the segment does not improve the churn model, so it selects the
  action, not the score.

## D-013 — Own PSI/KS monitoring instead of Evidently

- **Decision:** drift statistics are a small module with tests; the dashboard is a
  page in the staff app.
- **Reason:** the brief names Evidently as an example. A few functions cover our
  need, keep the free-tier install small, and let us test the triggers.
- **Consequence:** monthly batches are simulated from held-out customers and
  labelled as such.

## D-014 — Commit the serving bundle

- **Decision:** `models/*.joblib`, `models/metadata.json` and
  `data/processed/scored_customers.parquet` are committed.
- **Reason:** free hosts cannot train. The service checks the SHA-256 of each
  model file before loading it.

## D-015 — Simulated tables must describe the same events

- **Decision:** the generator was revised after a review. Channel shares are now
  counted from the monthly transactions, app payments imply log-ins, balances end
  at the Kaggle balance, resolved complaints are whole numbers, customers with
  tenure 0 have a shorter history, and complaints are less frequent.
  `synthetic_check.py` stops the pipeline if tables contradict each other.
- **Reason:** in the first version the main channel in the two tables agreed for
  only 37% of customers, 68% of customers had complained in six months, and the
  average balance grew by two thirds in a year.
- **Consequence:** the new parameters were set from these plausibility checks, and
  fixed before looking at churn or segment results. The weights remain the team's
  assumptions.

## D-016 — NumPy rules instead of Faker or an LLM for behaviour

- **Decision:** behaviour is drawn with NumPy from documented rules. Faker is only
  used for surnames in the fallback base.
- **Reason:** Faker creates names and addresses, not behaviour linked to a customer
  profile. An LLM would be hard to document field by field and to reproduce.

## D-017 — Choose k by the best silhouette among usable solutions

- **Decision:** among k = 3-6, keep solutions with stability of at least 0.80 and
  no segment below 10%, then take the highest silhouette. The segment "Low-Activity
  Customers" is now called "Quiet Accounts".
- **Reason:** the earlier version took the smallest k within 0.02 of the best
  silhouette. That tolerance matched a rule in another team's project on the same
  brief and was not our own choice. The old segment name also matched one of theirs.
- **Consequence:** k stays 3, so segment members and results do not change.
