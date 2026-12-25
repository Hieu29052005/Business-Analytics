# Monitoring Report

> **Simulated months.** There is no live traffic. Batches of 1,000 are drawn from the 2,000 held-out test customers, and the change in months 3-5 is planted on purpose. This report demonstrates the monitoring, not a real event.

## Triggers

| Decision | Condition | What the team does |
|---|---|---|
| Watch | any PSI of 0.10 or more | Check the flagged features next month |
| Investigate | score PSI of 0.20 or more, or 25% of features at 0.20 or more | Find the cause, confirm data quality, collect labels early |
| Retrain | ROC-AUC falls by more than 0.05 or recall by more than 0.10 | Refit on recent labelled data, compare with the current model, then replace it |
| None | batch below 500 customers | Combine with the next batch |

PSI compares two distributions: below 0.10 is normal variation, 0.20 or more is a clear shift. Drift can be checked on the day data arrives. Performance needs churn labels, which arrive about one quarter later.

Baseline from out-of-fold training scores: ROC-AUC 0.865, PR-AUC 0.701, recall 0.773.

## Six simulated months

| Month | What was planted | Score PSI | Features at 0.20+ | ROC-AUC | Recall | Churn | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| Month 1 | No change | 0.010 | 0% | 0.871 | 0.784 | 23.6% | **ok** |
| Month 2 | No change | 0.014 | 0% | 0.903 | 0.837 | 21.5% | **ok** |
| Month 3 | Campaign brings older customers and more from Germany | 0.072 | 0% | 0.898 | 0.875 | 27.9% | **warning** |
| Month 4 | Same campaign, much larger | 0.381 | 13% | 0.886 | 0.917 | 36.3% | **investigate** |
| Month 5 | Rival offer: 25% of two-product customers who would have stayed leave | 0.009 | 0% | 0.666 | 0.509 | 32.0% | **retrain** |
| Month 6 | Back to normal | 0.012 | 0% | 0.876 | 0.776 | 20.1% | **ok** |

Reasons:

- **Month 3**: PSI above 0.10: age
- **Month 4**: PSI above 0.10: geography, age, churn_probability, app_logins_total, balance, digital_share, frequency_total; score PSI 0.38, 13% of features above 0.2
- **Month 5**: ROC-AUC change -0.199, recall change -0.264

## Do the alarms work?

Each scenario repeated many times; share of batches with each decision.

| Scenario | No action | Watch | Investigate | Retrain |
|---|---:|---:|---:|---:|
| No change | 100% | 0% | 0% | 0% |
| Mild change in customer mix | 0% | 100% | 0% | 0% |
| Strong change in customer mix | 0% | 0% | 100% | 0% |
| Rival offer, 4% accept | 72% | 0% | 0% | 28% |
| Rival offer, 8% accept | 11% | 0% | 0% | 89% |
| Rival offer, 25% accept | 0% | 0% | 0% | 100% |

The rival offer changes who leaves without changing the inputs, so PSI stays low and only labelled performance reveals it. That is why both kinds of check are needed. A small change of this kind can go unnoticed in a single month, so the trend matters as well as each alarm.

## Checking a real batch

```bash
python -m src.run_pipeline monitor --batch new_customers.csv
```
