# Business Understanding — Digital Bank Churn

## 1. Business question

> Which customers are likely to churn in the next 3 months,
> which behavioural segment do they belong to, and which retention action should
> the bank prioritise?

## 2. Why it matters

Digital banking has near-zero switching costs. A customer who stops transacting,
stops logging in, or files unresolved complaints is both a revenue loss and a
signal that the bank's product fit is weakening.

## 3. KPIs

| KPI | Definition | Why it matters |
|---|---|---|
| Churn rate | Share of customers with `exited = 1` in the observation window | Baseline health |
| Customer Lifetime Value (CLV) | Assumed average **$1,200** per retained customer | Prioritise high-value accounts |
| Retention campaign cost | Assumed **$45** per targeted customer | Budget constraint |
| Retention success rate | Assumed **20%** of targeted churners saved | Campaign design |
| Expected value per targeted customer | CLV x success rate - campaign cost = **$195** | Go/no-go for a campaign |

> These assumptions are deliberately simple and must be revised with the
> instructor or a real business sponsor. They are centralised in
> `src/config.py` so every report number is reproducible.

## 4. Decision the model supports

1. Score every customer with a churn probability.
2. Assign each customer to a behavioural segment.
3. Rank customers by **expected value at risk = churn probability x CLV**.
4. Recommend a segment-specific action (in-app nudge, fee review, relationship
   call, win-back offer).

## 5. Scope and assumptions

- The Kaggle dataset provides demographics and account profile only; it has no
  transaction history.
- Synthetic behavioural data fills that gap with a documented, reproducible
  generation process (see `reports/data_dictionary.md`).
- The churn label is never used as an input to synthetic generation.
- Reported results are illustrative and depend on the synthetic assumptions.

## 6. Success criteria for Modules 1-4

- Synthetic data passes schema, range and join checks.
- EDA produces at least eight quantified insights.
- Cleaning decisions are logged before/after.
- A reproducible feature pipeline exists and contains no target leakage.
