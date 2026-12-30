# Retail Credit Risk Default Prediction & WoE/IV Scorecard Engine

[![Credit Scorecard ML CI](https://github.com/nguyenisnotwibu/credit-risk-woe-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenisnotwibu/credit-risk-woe-scorecard/actions)

![Credit Scorecard Risk Tiers](./assets/credit_scorecard_tiers.svg)

## Overview
Zero-dependency **Banking AI / Credit Risk ML** engine modeling 12-month **Probability of Default (PD)** across **6,000** retail loan applicant profiles (`14.22%` imbalanced default rate). Implements industry-standard **Weight of Evidence (WoE)** transformation, **Information Value (IV)** feature selection, and **PDO=50 Credit Scorecard scaling (300–850)** alongside a **Boosted Decision Stump Ensemble** benchmark.

## Key Engineering Highlights
* **Information Value (IV) Feature Screening:** Ranked 8 credit-bureau features and retained 7 predictive variables (`IV >= 0.02`), led by `past_30dpd_count` (**IV = 0.4393**), `dti_ratio` (**IV = 0.3057**), and `credit_utilization` (**IV = 0.2259**).
* **Imbalanced Classification & Calibration:** Trained a class-weighted L2-regularized Logistic Regression model on an 80/20 stratified split (`4,799` train / `1,201` test), recalibrating log-odds to map predictions onto a **300–850 FICO-style scorecard**.

## Holdout Test Set Benchmark (`N = 1,201`)
| Model | ROC-AUC | KS-Statistic | Default Recall | Top-20% Default Capture |
| :--- | :---: | :---: | :---: | :---: |
| **WoE Class-Weighted Logistic Scorecard** | **0.7372** | **0.3813** | **67.25%** | **45.61%** |
| Boosted Decision Stumps (25 Estimators) | 0.7299 | 0.3754 | 66.67% | 45.03% |

* **Risk Tier Separation:** Monotonic separation from **26.83% observed default rate** in `Tier E (<520)` down to **0.00% default rate** in `Tier A (670+)`.

## Quick Start (Python 3.12+ Standard Library)
```bash
python src/credit_scorecard_ml.py
python -m unittest discover -s tests -v
```

## Related Banking & AI Projects (`@nguyenisnotwibu`)
* [bank-risk-analytics](https://github.com/nguyenisnotwibu/bank-risk-analytics) — Loan default risk modeling (0.85 CV ROC-AUC) & 1.08M-row Czech bank analysis
* [core-banking-etl-star-schema](https://github.com/nguyenisnotwibu/core-banking-etl-star-schema) — Batch ETL, DQ Quarantine Gate & SQLite Star-Schema DWH
* [digital-banking-casa-ba-funnel](https://github.com/nguyenisnotwibu/digital-banking-casa-ba-funnel) — Digital Banking eKYC Funnel, CASA Retention & Agile BRD
* [bank-marketing-sql](https://github.com/nguyenisnotwibu/bank-marketing-sql) — SQL campaign conversion analysis across 41,188 customers
