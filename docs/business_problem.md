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
| Expected value per contacted customer | P(churn) x CLV x success rate - campaign cost | Go/no-go for each contact |
| Break-even churn probability | campaign cost / (CLV x success rate) = **18.75%** | Contact only customers above it |

The expected value depends on who is contacted. A customer who is certain to
churn is worth **$195** per contact, but a customer picked at random (20.37% base churn
rate) is worth only about **$4**. The value of the model is the gap between the two.

> These assumptions are deliberately simple and must be revised with the
> instructor or a real business sponsor. They are centralised in
> `src/config.py` so every report number is reproducible.

## 4. Decision the model supports

1. Score every customer with a churn probability.
2. Assign each customer to a behavioural segment.
3. Rank customers by **expected value of contact** (formula above).
4. Recommend a segment-specific action (in-app nudge, fee review, relationship
   call, win-back offer).

## 5. Scope and assumptions

- The Kaggle dataset provides demographics and account profile only; it has no
  transaction history.
- Synthetic behavioural data fills that gap with a documented, reproducible
  generation process (see `reports/data_dictionary.md`).
- The churn label is never used as an input to synthetic generation.
- The Kaggle churn label has **no date**. Reading it as "churn in the next
  quarter" is a project assumption, so scores rank customers by similarity to
  past churners; they are not verified next-quarter probabilities.
- Reported results are illustrative and depend on the synthetic assumptions.

## 6. Success criteria

- Synthetic data passes schema, range, join and consistency checks
  (`reports/synthetic_data_check.md`).
- EDA produces at least eight quantified insights.
- Cleaning decisions are logged before/after.
- A reproducible feature pipeline exists and contains no target leakage.
- The classifier beats a dummy and a logistic baseline on PR-AUC and on lift at
  a 10% contact capacity, measured once on an untouched test split.
- Segments are stable, large enough to run, named, and each has an action.
- The API, staff dashboard and monitoring run from the committed artifacts.
