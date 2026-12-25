# Churn Model Report

**Chosen model:** XGBoost · features: Kaggle profile (10) · imbalance handling: None

Rule fixed in code (`choose_champion`): take every setup within one standard error of the best cross-validated PR-AUC, prefer fewer features, then the lower Brier score. PR-AUC leads because only one customer in five churns.

## Test split (scored once, 2,000 customers)

| Metric | Chosen model | 95% bootstrap interval | Logistic baseline |
|---|---:|---:|---:|
| ROC-AUC | 0.869 | 0.847 to 0.887 | 0.775 |
| PR-AUC | 0.719 | 0.677 to 0.757 | 0.479 |
| Lift, top 10% | 4.152 | 3.840 to 4.498 | 2.654 |
| Lift, top 20% | 3.096 | 2.879 to 3.291 | 2.420 |
| Precision | 0.478 | 0.441 to 0.517 | 0.360 |
| Recall | 0.786 | 0.740 to 0.827 | 0.735 |
| F1 | 0.595 | 0.558 to 0.629 | 0.483 |
| Brier score (lower is better) | 0.099 | 0.091 to 0.108 | 0.135 |

Precision, recall and F1 use the break-even threshold of **18.75%** (cost 45 / value 240 per contacted churner), not 0.5. In cross-validation the best threshold was 0.17 (USD 23.28 per customer, against 23.29 at break-even), so the rule from the business case is close to optimal.

Confusion matrix: 320 churners flagged, 87 missed, 349 false alarms, 1244 correctly left alone.

## Campaign value on the test split

Assumes USD 1,200 lifetime value, 20% campaign success and USD 45 per contact. None of these come from the data.

| Policy | Contacted | Churners reached | Precision | Recall | Net value (USD) |
|---|---:|---:|---:|---:|---:|
| Contact everyone | 2,000 | 407 | 20.3% | 100.0% | 7,680 |
| Logistic baseline, top 10% | 200 | 108 | 54.0% | 26.5% | 16,920 |
| Model, top 10% | 200 | 169 | 84.5% | 41.5% | 31,560 |
| Model, top 20% | 400 | 252 | 63.0% | 61.9% | 42,480 |
| Model, all above 18.75% | 669 | 320 | 47.8% | 78.6% | 46,695 |

## Cross-validation comparison (5 folds, training split)

| Model | Features | Imbalance | PR-AUC (± SE) | ROC-AUC | Lift 10% | Precision | Recall | F1 | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | Kaggle profile | None | 0.702 ± 0.011 | 0.866 | 4.04 | 0.489 | 0.773 | 0.598 | 0.102 |
| XGBoost | Kaggle profile | Class weights | 0.701 ± 0.011 | 0.865 | 4.06 | 0.308 | 0.939 | 0.464 | 0.136 |
| XGBoost | Selected | None | 0.695 ± 0.010 | 0.863 | 4.01 | 0.484 | 0.768 | 0.593 | 0.103 |
| XGBoost | Selected | Class weights | 0.694 ± 0.010 | 0.861 | 4.01 | 0.308 | 0.931 | 0.463 | 0.138 |
| XGBoost | Kaggle profile | SMOTE | 0.693 ± 0.011 | 0.862 | 3.99 | 0.380 | 0.864 | 0.528 | 0.110 |
| XGBoost | All features | SMOTE | 0.691 ± 0.008 | 0.859 | 3.93 | 0.438 | 0.812 | 0.569 | 0.105 |
| XGBoost | All features | None | 0.689 ± 0.010 | 0.857 | 3.93 | 0.481 | 0.769 | 0.591 | 0.104 |
| XGBoost | Selected | SMOTE | 0.687 ± 0.009 | 0.860 | 3.99 | 0.391 | 0.859 | 0.537 | 0.110 |
| Random Forest | Kaggle profile | None | 0.684 ± 0.009 | 0.859 | 4.04 | 0.446 | 0.793 | 0.571 | 0.105 |
| XGBoost | All features | Class weights | 0.683 ± 0.011 | 0.854 | 3.88 | 0.313 | 0.923 | 0.468 | 0.134 |
| Random Forest | Selected | None | 0.679 ± 0.008 | 0.856 | 4.02 | 0.435 | 0.802 | 0.564 | 0.107 |
| Random Forest | Kaggle profile | Class weights | 0.671 ± 0.011 | 0.859 | 3.96 | 0.292 | 0.953 | 0.447 | 0.132 |
| Random Forest | Selected | Class weights | 0.667 ± 0.009 | 0.857 | 3.91 | 0.286 | 0.952 | 0.440 | 0.135 |
| Random Forest | Kaggle profile | SMOTE | 0.651 ± 0.008 | 0.855 | 3.88 | 0.344 | 0.904 | 0.499 | 0.119 |
| Random Forest | Selected | SMOTE | 0.642 ± 0.007 | 0.851 | 3.79 | 0.335 | 0.898 | 0.488 | 0.120 |
| Random Forest | All features | None | 0.633 ± 0.011 | 0.833 | 3.66 | 0.393 | 0.815 | 0.531 | 0.117 |
| Random Forest | All features | SMOTE | 0.625 ± 0.010 | 0.842 | 3.58 | 0.303 | 0.920 | 0.456 | 0.124 |
| Random Forest | All features | Class weights | 0.619 ± 0.011 | 0.832 | 3.56 | 0.265 | 0.957 | 0.415 | 0.140 |
| Logistic Regression | All features | None | 0.503 ± 0.015 | 0.783 | 2.98 | 0.380 | 0.725 | 0.499 | 0.132 |
| Logistic Regression | All features | Class weights | 0.493 ± 0.014 | 0.784 | 2.96 | 0.243 | 0.966 | 0.389 | 0.187 |
| Logistic Regression | All features | SMOTE | 0.488 ± 0.013 | 0.780 | 2.91 | 0.252 | 0.950 | 0.399 | 0.187 |
| Logistic Regression | Selected | None | 0.472 ± 0.015 | 0.766 | 2.77 | 0.363 | 0.726 | 0.484 | 0.136 |
| Logistic Regression | Kaggle profile | None | 0.469 ± 0.015 | 0.763 | 2.75 | 0.356 | 0.717 | 0.476 | 0.136 |
| Logistic Regression | Selected | SMOTE | 0.461 ± 0.015 | 0.769 | 2.71 | 0.236 | 0.965 | 0.379 | 0.193 |
| Logistic Regression | Selected | Class weights | 0.461 ± 0.014 | 0.768 | 2.74 | 0.231 | 0.973 | 0.373 | 0.195 |
| Logistic Regression | Kaggle profile | Class weights | 0.457 ± 0.014 | 0.766 | 2.68 | 0.228 | 0.973 | 0.370 | 0.196 |
| Logistic Regression | Kaggle profile | SMOTE | 0.456 ± 0.015 | 0.766 | 2.66 | 0.234 | 0.966 | 0.377 | 0.195 |
| No model (base rate) | Kaggle profile | None | 0.204 ± 0.000 | 0.500 | 1.00 | 0.204 | 1.000 | 0.339 | 0.162 |

After a 20-draw random search the chosen setup has PR-AUC 0.702 (no draw beat the default parameters). Class weights and SMOTE inflate the scores, so precision and recall at a fixed threshold are not comparable across those rows; PR-AUC and Brier are.

## What drives the score

| Feature | PR-AUC lost when shuffled (test) |
|---|---:|
| `num_of_products` | 0.2726 |
| `age` | 0.2533 |
| `is_active_member` | 0.0945 |
| `balance` | 0.0546 |
| `geography` | 0.0453 |
| `gender` | 0.0110 |
| `tenure` | 0.0041 |
| `credit_score` | 0.0034 |
| `has_cr_card` | 0.0001 |
| `estimated_salary` | -0.0008 |

These are associations, not causes.

## Fairness checks

Cross-validated cost of leaving out sensitive columns:

| Variant | PR-AUC | ROC-AUC | Lift 10% |
|---|---:|---:|---:|
| Full model | 0.702 | 0.866 | 4.04 |
| Without gender | 0.699 | 0.862 | 3.98 |
| Without country | 0.674 | 0.848 | 3.94 |
| Without gender and country | 0.670 | 0.845 | 3.90 |
| Without age | 0.578 | 0.811 | 3.26 |

Test split by group at the break-even threshold:

| Group | Customers | Churn | Mean score | Flagged | Recall | False positive rate | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gender: Female | 930 | 25.1% | 24.3% | 41.6% | 82.0% | 28.1% | 0.866 |
| Gender: Male | 1,070 | 16.3% | 17.0% | 26.4% | 74.1% | 17.1% | 0.865 |
| Country: France | 1,021 | 17.1% | 16.0% | 25.5% | 70.9% | 16.1% | 0.859 |
| Country: Germany | 504 | 30.0% | 31.9% | 54.4% | 88.7% | 39.7% | 0.870 |
| Country: Spain | 475 | 17.1% | 17.7% | 28.4% | 76.5% | 18.5% | 0.871 |
| Age: 40-59 | 709 | 37.9% | 36.6% | 63.8% | 90.0% | 47.7% | 0.849 |
| Age: 60+ | 100 | 26.0% | 25.4% | 39.0% | 80.8% | 24.3% | 0.863 |
| Age: Under 40 | 1,191 | 9.4% | 10.4% | 14.9% | 50.9% | 11.2% | 0.814 |
