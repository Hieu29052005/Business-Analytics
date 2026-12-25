# Feature Selection

Run on the 8,000 training customers only; the test split plays no part.

**55 candidate features -> 15 kept.**

1. Drop columns where one value covers at least 99% of rows.
2. For numeric pairs with |Spearman| > 0.90 keep one (Kaggle columns first, then higher mutual information).
3. Keep a column only if shuffling it lowers held-out PR-AUC in at least 4 of 5 folds.

## Kept

| Feature | Source | Mean PR-AUC loss when shuffled | Folds positive |
|---|---|---:|---:|
| `age` | Kaggle | 0.1383 | 5/5 |
| `num_of_products` | Kaggle | 0.1106 | 5/5 |
| `is_active_member` | Kaggle | 0.0128 | 5/5 |
| `salary_per_product` | Derived / simulated | 0.0117 | 5/5 |
| `products_per_tenure` | Derived / simulated | 0.0100 | 5/5 |
| `geography` | Kaggle | 0.0086 | 5/5 |
| `balance` | Kaggle | 0.0054 | 5/5 |
| `balance_to_salary` | Derived / simulated | 0.0032 | 4/5 |
| `gender` | Kaggle | 0.0027 | 5/5 |
| `credit_score` | Kaggle | 0.0015 | 5/5 |
| `pct_branch` | Derived / simulated | 0.0015 | 4/5 |
| `is_zero_balance` | Derived / simulated | 0.0013 | 5/5 |
| `tenure` | Kaggle | 0.0009 | 4/5 |
| `digital_share` | Derived / simulated | 0.0006 | 4/5 |
| `days_since_last_login` | Derived / simulated | 0.0001 | 4/5 |

## Dropped

| Feature | Reason |
|---|---|
| `app_logins_avg_3m` | duplicates `session_minutes_avg` (|rho| = 0.93) |
| `app_logins_prev_3m` | duplicates `session_minutes_avg` (|rho| = 0.93) |
| `app_logins_total` | duplicates `session_minutes_avg` (|rho| = 0.97) |
| `avg_txn_value` | duplicates `estimated_salary` (|rho| = 0.97) |
| `balance_change_pct` | no reliable gain (2/5 folds positive) |
| `balance_eom_last` | duplicates `balance` (|rho| = 1.00) |
| `balance_slope` | no reliable gain (2/5 folds positive) |
| `channel_entropy` | no reliable gain (2/5 folds positive) |
| `complaint_count_6m` | no reliable gain (1/5 folds positive) |
| `complaint_rate_per_month` | duplicates `complaint_count_6m` (|rho| = 1.00) |
| `complaint_type` | no reliable gain (2/5 folds positive) |
| `credit_score_band` | no reliable gain (2/5 folds positive) |
| `declining_txn_flag` | no reliable gain (0/5 folds positive) |
| `dominant_channel_last` | no reliable gain (2/5 folds positive) |
| `estimated_salary` | no reliable gain (3/5 folds positive) |
| `frequency_avg_3m` | duplicates `frequency_total` (|rho| = 0.93) |
| `frequency_prev_3m` | duplicates `frequency_total` (|rho| = 0.92) |
| `frequency_ratio_3m` | no reliable gain (0/5 folds positive) |
| `frequency_total` | no reliable gain (3/5 folds positive) |
| `has_complaint` | duplicates `complaint_count_6m` (|rho| = 1.00) |
| `has_cr_card` | no reliable gain (3/5 folds positive) |
| `high_value_flag` | no reliable gain (3/5 folds positive) |
| `login_ratio_3m` | no reliable gain (2/5 folds positive) |
| `login_slope` | no reliable gain (1/5 folds positive) |
| `monetary_avg_3m` | no reliable gain (1/5 folds positive) |
| `monetary_prev_3m` | no reliable gain (2/5 folds positive) |
| `monetary_ratio_3m` | no reliable gain (1/5 folds positive) |
| `monetary_total` | duplicates `monetary_avg_3m` (|rho| = 0.94) |
| `months_active` | no reliable gain (1/5 folds positive) |
| `pct_atm` | no reliable gain (3/5 folds positive) |
| `pct_mobile` | no reliable gain (2/5 folds positive) |
| `pct_online` | no reliable gain (1/5 folds positive) |
| `push_opt_in` | no reliable gain (2/5 folds positive) |
| `recency_days` | duplicates `recency_months` (|rho| = 1.00) |
| `recency_months` | no reliable gain (1/5 folds positive) |
| `session_minutes_avg` | no reliable gain (1/5 folds positive) |
| `tenure_age_ratio` | duplicates `tenure` (|rho| = 0.92) |
| `txn_amount_slope` | no reliable gain (1/5 folds positive) |
| `txn_count_slope` | no reliable gain (0/5 folds positive) |
| `unresolved_complaints` | no reliable gain (3/5 folds positive) |

This list is for the final fit. When feature sets are compared in Module 5, the selection is repeated inside every cross-validation fold, so the comparison is not biased towards the selected set.
