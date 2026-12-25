# Customer Segmentation Report

> The five clustering features come from **simulated** behaviour, which is generated from the Kaggle profile (age, activity, products, balance). The segments show how the method works; the bank must refit them on real behaviour before using them.

Method: winsorise at 1%/99%, log-transform the skewed counts and amounts, standardise, K-Means. Fitted on training customers; churn is not an input.

## Number of segments

Rule: k = 3-6, stability of at least 0.80, smallest segment at least 10%, then the best silhouette. **Chosen: k = 3.**

| k | Silhouette | Davies-Bouldin (lower is better) | Stability (ARI) | Smallest segment |
|---:|---:|---:|---:|---:|
| 2 | 0.299 | 1.359 | 0.99 | 36.8% |
| 3 | 0.309 | 1.215 | 0.89 | 17.4% |
| 4 | 0.253 | 1.221 | 0.98 | 17.2% |
| 5 | 0.256 | 1.151 | 0.95 | 13.4% |
| 6 | 0.261 | 1.196 | 0.97 | 8.7% |
| 7 | 0.246 | 1.168 | 0.94 | 8.3% |
| 8 | 0.248 | 1.181 | 0.69 | 6.8% |

A silhouette of 0.31 means the groups overlap: behaviour is a continuum and the segments are a practical way to cut it. Hierarchical clustering (Ward) with the same k agrees only partly (ARI 0.53; silhouette 0.245 against 0.309 for K-Means), so customers near a border could reasonably sit in the neighbouring segment.

## Profiles

Medians, except digital share, complaints and balance (means).

| Segment | Customers | Churn | Share of churners | Transactions | Value (USD) | Logins | Complaints | Digital share | Age | Active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Quiet Accounts** | 2,861 (29%) | 35.6% | 50% | 189 | 23,404 | 106 | 0.2 | 48% | 42 | 20% |
| **Recent Complainers** | 1,721 (17%) | 19.5% | 16% | 308 | 54,046 | 186 | 1.2 | 58% | 37 | 52% |
| **Engaged Regulars** | 5,418 (54%) | 12.6% | 33% | 361 | 67,225 | 224 | 0.0 | 60% | 35 | 68% |

## What to do for each segment

| Segment | Who they are | Action | Channel | How to measure |
|---|---|---|---|---|
| Quiet Accounts | Few transactions and log-ins, lowest value, mostly inactive members | Call to learn why the account is quiet; offer help to make it the main account or a suitable second product | Relationship manager | 90-day reactivation and retention |
| Recent Complainers | Normal activity, but at least one complaint in the last six months | Service recovery call within 5 working days; close the complaint before making any offer | Customer care | Complaint closure time and 90-day retention |
| Engaged Regulars | Highest activity and value, no recent complaint | Short in-app check-in for those above the break-even score; no blanket discount | App | Retention without incentive cost |

## Risk score and segment together (test customers)

The score decides **who** to contact; the segment decides **how**.

| Segment | Customers | Above break-even | Churners reached | Precision | Net value (USD) | Net value if everyone were contacted |
|---|---:|---:|---:|---:|---:|---:|
| Quiet Accounts | 583 | 320 | 184 | 57.5% | 29,760 | 24,165 |
| Engaged Regulars | 1,085 | 233 | 82 | 35.2% | 9,195 | -18,825 |
| Recent Complainers | 332 | 116 | 54 | 46.6% | 7,740 | 2,340 |

## Does the segment improve the churn model?

PR-AUC without the segment 0.7016, with it 0.7017 (difference +0.0001, standard error 0.0013). **No.** The segment is therefore not a model input; it is used to choose the action.
