# Pipeline Summary (Module 4 smoke test)

This is a **validation smoke test**, not the final Module 5 model. It confirms that preprocessing, encoding, scaling, SMOTE and a simple classifier run end-to-end on the engineered features.

## Data

- Rows: **10,000**
- Features before encoding: **55** (50 numeric, 5 categorical)
- Features after encoding: **70**
- Train rows: **8,000** · Test rows: **2,000**
- Train churn rate: **20.49%** · Test churn rate: **20.50%**

## Smoke-test result

- Logistic Regression (with SMOTE): **ROC-AUC = 0.798**

## Permutation importance (top 15)

Computed on the test split with `scoring='roc_auc'` and 5 repeats. Categorical features are permuted as whole columns before encoding.

| Rank | Feature | Mean AUC drop |
|---:|---|---:|
| 1 | `frequency_total` | 0.2244 |
| 2 | `balance_eom_last` | 0.0917 |
| 3 | `is_active_member` | 0.0749 |
| 4 | `age` | 0.0698 |
| 5 | `geography` | 0.0600 |
| 6 | `num_of_products` | 0.0467 |
| 7 | `salary_per_product` | 0.0461 |
| 8 | `balance` | 0.0319 |
| 9 | `tenure` | 0.0299 |
| 10 | `balance_slope` | 0.0261 |
| 11 | `frequency_avg_3m` | 0.0169 |
| 12 | `credit_score_band` | 0.0160 |
| 13 | `frequency_prev_3m` | 0.0135 |
| 14 | `monetary_avg_3m` | 0.0045 |
| 15 | `app_logins_avg_3m` | 0.0038 |

## Leakage controls

- Train/test split happens before any imputation, scaling or SMOTE.
- SMOTE lives inside the imbalanced-learn pipeline, so it is fitted per fold.
- `customer_id` is excluded from features; `exited` is only the label.
- The pipeline object can be serialised and reused at inference time.

## Feature columns

### Numeric

`credit_score`, `age`, `tenure`, `balance`, `num_of_products`, `has_cr_card`, `is_active_member`, `estimated_salary`, `frequency_total`, `monetary_total`, `months_active`, `frequency_avg_3m`, `frequency_prev_3m`, `frequency_ratio_3m`, `monetary_avg_3m`, `monetary_prev_3m`, `monetary_ratio_3m`, `txn_count_slope`, `txn_amount_slope`, `avg_txn_value`, `declining_txn_flag`, `recency_months`, `recency_days`, `balance_eom_last`, `balance_change_pct`, `balance_slope`, `app_logins_total`, `app_logins_avg_3m`, `app_logins_prev_3m`, `login_ratio_3m`, `login_slope`, `session_minutes_avg`, `days_since_last_login`, `push_opt_in`, `complaint_count_6m`, `complaint_rate_per_month`, `unresolved_complaints`, `has_complaint`, `pct_atm`, `pct_mobile`, `pct_branch`, `pct_online`, `digital_share`, `channel_entropy`, `balance_to_salary`, `products_per_tenure`, `is_zero_balance`, `high_value_flag`, `salary_per_product`, `tenure_age_ratio`

### Categorical

`geography`, `gender`, `credit_score_band`, `dominant_channel_last`, `complaint_type`
