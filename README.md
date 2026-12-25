# Student Spending Patterns and Budget Management

**SAI01-Team 1 · Data Science Fundamentals · Al-Khwarizmi University · December 2026**

How do university students spend their money, plan their budgets and manage their savings, and which habits are linked to running out of money before the end of the month?

We ran an anonymous Google Forms survey (**72 responses**, 11 Nov – 7 Dec 2026), cleaned it, and analysed it with EDA, statistical tests, K-Means clustering and three machine-learning classifiers.

## Key findings

| Finding | Result |
|---|---|
| Largest expense | Food & groceries, **32%** of spending |
| Ran out of money last month | **56%** of students with a clear Yes/No answer (30 of 54) |
| Unplanned purchases often / very often | **80%** ran out vs 46% (Fisher p = 0.034) |
| "Much higher" spending in first half of month | **81%** ran out vs 45% (Fisher p = 0.018) |
| Spending profiles (K-Means, k = 3) | Food-heavy: **81%** ran out · Balanced: **35%** · Lifestyle & mobility: 50% |
| Best model | Random Forest, **ROC-AUC 0.77** (repeated 5-fold CV), 72% accuracy on 80:20 splits |
| Most wanted feature | Weekly spending limit (**50%** of respondents) |

These results led to **SafeWeek**, a proposed weekly budget alert with a weekly limit, an unplanned-purchase buffer, a food sub-limit and early-month pacing alerts.

## Repository structure

```
data/raw/survey_raw.csv      Original Google Forms export, never modified
code/clean.py                Stage 3: data cleaning and feature engineering
code/analyze.py              Stage 4: EDA, tests, clustering, models, figures
code/robustness.py           Stage 4: robustness checks on the main results
outputs/survey_clean.csv     Cleaned dataset (72 rows x 33 variables)
outputs/cleaning_log.txt     Every cleaning rule applied, with counts
outputs/results.json         Main numbers used in the final report
outputs/robustness.json      Robustness-check numbers used in the final report
outputs/clusters.csv         Spending-profile label for each respondent
outputs/figures/             Figures 1–7 from the final report
```

Raw and cleaned data are kept separate: cleaning only ever reads `data/raw/` and writes to `outputs/`.

## How to run

Requires Python 3.9+.

```bash
pip install -r requirements.txt
python code/clean.py      # a few seconds
python code/analyze.py    # about 2 minutes (models are cross-validated many times)
python code/robustness.py # about 5 minutes
```

Run the commands in this order from the repository's top folder. Random seeds are fixed, so the results match the final report exactly.

## Methods

- **Cleaning:** typed amounts ("200k", "1 mln") and range answers converted to UZS (ranges → midpoint, "under X" → X/2, "more than X" → X); unreadable answers left blank, not guessed; outliers flagged with the IQR rule and kept, with medians and spending shares used to limit their effect.
- **Statistics:** Fisher's exact test and Spearman correlation (categorical and ordinal answers, small groups).
- **Clustering:** K-Means on standardised spending shares, so students are grouped by *how* they split their money, not how much they have.
- **Models:** Logistic Regression, Random Forest and Gradient Boosting against a majority-class baseline; nested, repeated stratified cross-validation with GridSearchCV tuning inside each training fold.

## Team

| Member | Role |
|---|---|
| Toxirjon Atabayev | Team leader; classification modelling and validation; report and presentation integration |
| Jasmina Abdullayeva | Survey design; visualisation; recommendations and prototype design |
| Dadajon Abdusattorov | Google Form and distribution; raw export; data cleaning and preprocessing |
| Mirzabek Aliev | EDA; statistical tests; correlation and cluster analysis; interpretation |

## Data and privacy

The survey was anonymous and voluntary: no names, student IDs or contact details were collected. Data is used for academic purposes only.
