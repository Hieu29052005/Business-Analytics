# Simulated Data Check

> The four behaviour tables are simulated from the Kaggle profile plus random noise. The churn label is not used. These checks show that the tables are consistent and believable, not that they describe real customers.

## Consistency

| Rule | Violations |
|---|---:|
| Transactions and engagement cover the same customer-months | 0 |
| No gaps in a customer's months, and all end in the latest month | 0 |
| Only customers with tenure 0 joined during the window | 0 |
| Latest month-end balance equals the Kaggle balance | 0 |
| Amount is zero exactly when there are no transactions | 0 |
| Main channel is 'none' exactly when there are no transactions | 0 |
| Main monthly channels appear in the overall channel shares | 0 |
| Months with app as main channel have at least one log-in | 0 |
| App minutes are zero exactly when there are no log-ins | 0 |
| Resolved complaints are whole numbers | 0 |
| Complaint type and days are empty when there is no complaint | 0 |

## Plausible values

The ranges are the team's judgement, not published benchmarks.

| Measure | Value | Expected range | Inside |
|---|---:|---:|---|
| Transactions per customer and month (mean) | 25.76 | 10 to 50 | yes |
| Yearly spending / income (median) | 0.60 | 0.3 to 0.9 | yes |
| Yearly spending / income (95th percentile) | 1.09 | 0.5 to 1.5 | yes |
| Change in activity, first to last month (%) | -5.50 | -15 to 15 | yes |
| Customer-months without transactions (%) | 3.48 | 0 to 10 | yes |
| App log-ins per customer and month (mean) | 15.91 | 5 to 30 | yes |
| Minutes per log-in (mean) | 3.28 | 1 to 6 | yes |
| Customers with a complaint in 6 months (%) | 21.59 | 5 to 25 | yes |
| Branch and ATM share, age 60+ minus under 30 (points) | 34.13 | 10 to 60 | yes |

## Main assumptions

- The Kaggle balance is the latest month. Earlier months are reconstructed from it; customers with a zero balance keep zero at month end, as if money only passed through the account.
- Kaggle salaries go down to a few dollars. Spending uses an income of at least USD 20,000.
- Customers with tenure 0 joined during the window, so they have 7 to 11 months of history instead of 12.
- Channel shares are counted from the same transactions as the monthly table. Half of the transactions made in the app are assumed to need their own log-in.
- Weights that link the profile to behaviour are assumptions chosen by the team. They can be read in `_latent_scores` and the `_generate_*` functions in `src/data_generation.py`.
