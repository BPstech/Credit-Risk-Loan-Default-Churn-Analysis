# Credit Risk, Loan Default & Churn Analysis

End-to-end SQL + Python analytics project analyzing Pay-As-You-Go (PAYG) micro-loan repayment behavior, default drivers, and customer churn.

## Run
```bash
python generate_data.py
python run_analysis.py
```

## Files
- `generate_data.py` — Generates synthetic customer/payment data and builds `data/credit_risk_payg.db`.
- `analysis.sql` — SQLite queries (CTEs, window ranking, cohort retention, early-warning watchlist).
- `run_analysis.py` — Executes SQL queries, trains a NumPy logistic regression default model, exports CSVs to `outputs/`, and writes `project_report.txt`.
- `project_report.txt` — Plain-text executive report with computed metrics and recommendations.
- `project_details.txt` — Simple, plain-English walkthrough of how the whole project works.
