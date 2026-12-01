"""Run SQL analytics, NumPy logistic regression risk scoring, and generate project_report.txt."""

from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd


def fit_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.15, epochs: int = 1200) -> tuple[np.ndarray, float]:
    """Train binary logistic regression via batch gradient descent (pure NumPy)."""
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0
    for _ in range(epochs):
        logits = X @ weights + bias
        preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        err = preds - y
        weights -= lr * (X.T @ err) / n_samples
        bias -= lr * np.mean(err)
    return weights, bias


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC using Mann-Whitney U statistic."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    db_path = base_dir / "data" / "credit_risk_payg.db"
    out_dir = base_dir / "outputs"
    out_dir.mkdir(exist_ok=True)

    sql_text = (base_dir / "analysis.sql").read_text(encoding="utf-8")
    queries = [q.strip() for q in sql_text.split(";") if q.strip()]

    with sqlite3.connect(db_path) as conn:
        regional_df = pd.read_sql_query(queries[0], conn)
        deposit_df = pd.read_sql_query(queries[1], conn)
        cohort_df = pd.read_sql_query(queries[2], conn)
        agent_df = pd.read_sql_query(queries[3], conn)
        watchlist_df = pd.read_sql_query(queries[4], conn)
        customers_df = pd.read_sql_query("SELECT * FROM customers", conn)

    regional_df.to_csv(out_dir / "regional_risk_summary.csv", index=False)
    cohort_df.to_csv(out_dir / "cohort_retention.csv", index=False)
    watchlist_df.to_csv(out_dir / "high_risk_watchlist.csv", index=False)

    # Predictive Credit Default Model (80/20 split, standardized features)
    df = customers_df.copy()
    df["is_region_west"] = (df["region"] == "Region B (West)").astype(float)
    df["is_region_south"] = (df["region"] == "Region C (South)").astype(float)

    feature_cols = [
        "deposit_pct",
        "credit_score",
        "daily_rate_usd",
        "tenure_months",
        "is_region_west",
        "is_region_south",
    ]
    X_raw = df[feature_cols].to_numpy(dtype=float)
    y = df["defaulted"].to_numpy(dtype=float)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(df))
    split = int(0.8 * len(df))
    train_idx, test_idx = idx[:split], idx[split:]

    mean = X_raw[train_idx].mean(axis=0)
    std = X_raw[train_idx].std(axis=0)
    X_train = (X_raw[train_idx] - mean) / std
    X_test = (X_raw[test_idx] - mean) / std
    y_train, y_test = y[train_idx], y[test_idx]

    weights, bias = fit_logistic_regression(X_train, y_train)
    test_probs = 1.0 / (1.0 + np.exp(-np.clip(X_test @ weights + bias, -30, 30)))
    test_preds = (test_probs >= 0.5).astype(int)

    accuracy = float(np.mean(test_preds == y_test))
    auc = roc_auc_score_np(y_test, test_probs)
    tp = int(np.sum((test_preds == 1) & (y_test == 1)))
    fp = int(np.sum((test_preds == 1) & (y_test == 0)))
    fn = int(np.sum((test_preds == 0) & (y_test == 1)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    # Overall KPIs
    total_cust = len(df)
    total_payments = len(pd.read_csv(base_dir / "data" / "payments.csv"))
    overall_default = 100.0 * df["defaulted"].mean()
    overall_churn = 100.0 * df["churned"].mean()
    watchlist_count = int(
        ((df["missed_payments_30d"] >= 3) & (df["days_since_last_payment"] >= 21) & (df["total_paid_pct"] < 0.60)).sum()
    )

    coef_lines = "\n".join(
        f"  - {col:<18}: {w:+.3f}" for col, w in sorted(zip(feature_cols, weights), key=lambda x: abs(x[1]), reverse=True)
    )

    report = f"""================================================================================
PROJECT REPORT: CREDIT RISK, LOAN DEFAULT & CHURN ANALYSIS (PAYG FINANCING)
Author: Biplab Sarkar
================================================================================

1. BUSINESS OBJECTIVE
---------------------
Pay-As-You-Go (PAYG) micro-financing enables customers to acquire essential
assets via a small upfront deposit and recurring usage payments. This project
analyzes customer repayment behavior across regions, product tiers, and field
agents to:
  (a) Quantify credit default and customer churn drivers,
  (b) Identify underwriting thresholds (deposit % and credit score),
  (c) Build an early-warning delinquency watchlist and predictive risk model.

2. DATASET & ARCHITECTURE
-------------------------
- Scale: {total_cust:,} PAYG customer accounts and {total_payments:,} monthly payment ledger rows.
- Storage: Normalized SQLite database (data/credit_risk_payg.db) with indexed
  tables `customers` and `payments`.
- Pipeline:
    generate_data.py -> data/credit_risk_payg.db -> analysis.sql + run_analysis.py
    -> outputs/*.csv + project_report.txt

3. KEY PORTFOLIO METRICS (COMPUTED)
-----------------------------------
- Overall Default Rate : {overall_default:.2f}%
- Overall Churn Rate   : {overall_churn:.2f}%
- High-Risk Watchlist  : {watchlist_count:,} accounts (>=3 missed payments, >=21 days inactive, <60% paid)

4. SQL ANALYSIS SUMMARY
-----------------------
[A] Deposit Band vs. Default & Churn (Underwriting Impact):
{deposit_df.to_string(index=False)}

[B] Top 5 Highest-Risk Region x Product Tier Segments:
{regional_df.head(5).to_string(index=False)}

[C] Top 5 Highest-Risk Field Agents (Portfolio >= 50 Customers):
{agent_df.head(5).to_string(index=False)}

[D] Cohort On-Time Payment Trend (Month 1 vs Month 6 across 2025-Q1 to 2026-Q2):
{cohort_df[cohort_df['month_number'].isin([1, 6])].to_string(index=False)}

5. PREDICTIVE DEFAULT MODEL (NUMPY LOGISTIC REGRESSION, 80/20 SPLIT)
--------------------------------------------------------------------
- Test Accuracy : {accuracy * 100:.2f}%
- Test ROC-AUC  : {auc:.3f}
- Precision     : {precision * 100:.2f}%
- Recall        : {recall * 100:.2f}%

Standardized Feature Weights (Log-Odds Impact on Default):
{coef_lines}

6. ACTIONABLE BUSINESS RECOMMENDATIONS
--------------------------------------
1. Tighten Minimum Deposit Policy: Customers in the Low (<10%) deposit band
   default at significantly higher rates than >=18% deposit customers. Requiring
   a 12-15% minimum deposit (or higher score threshold) on Pro Plan accounts
   directly reduces credit loss.
2. Automated 21-Day Early-Warning Trigger: Flag accounts with >=3 missed
   payments and >=21 days since last payment ({watchlist_count:,} accounts) for
   proactive SMS reminders and field-agent follow-up before full churn.
3. Agent & Regional Audits: Focus collection coaching and underwriting audits on
   the top high-risk agents and Region B (West) Pro Plan segments identified by
   the SQL window ranking query.

7. RESUME-READY BULLET POINTS
-----------------------------
- Analyzed 10,000 Pay-As-You-Go (PAYG) customer accounts and 53,000+ payment
  records using SQL (CTEs, window functions) and Python (Pandas, NumPy) to
  identify credit default and churn drivers.
- Built a logistic regression credit-scoring model achieving {auc:.2f} ROC-AUC
  and {accuracy * 100:.1f}% accuracy, flagging {watchlist_count:,} high-risk accounts for early
  intervention.
- Designed automated SQL reporting templates tracking cohort retention,
  deposit-band risk, and regional/agent portfolio health.
================================================================================
"""
    (base_dir / "project_report.txt").write_text(report, encoding="utf-8")
    print(f"Analysis complete. Accuracy={accuracy:.3f}, AUC={auc:.3f}. Report written to project_report.txt")


if __name__ == "__main__":
    main()
