"""Generate synthetic Pay-As-You-Go (PAYG) micro-loan customer and payment data for credit risk and churn analysis."""

from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    data_dir.mkdir(exist_ok=True)

    n_customers = 10_000
    regions = np.array(["Region A (East)", "Region B (West)", "Region C (South)"])
    region_probs = [0.50, 0.30, 0.20]

    tiers = np.array(["Starter Plan", "Standard Plan", "Pro Plan"])
    tier_probs = [0.35, 0.45, 0.20]
    tier_rates = {"Starter Plan": 0.20, "Standard Plan": 0.45, "Pro Plan": 0.90}

    quarters = np.array(["2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2"])
    quarter_probs = [0.12, 0.16, 0.18, 0.20, 0.18, 0.16]

    cust_regions = rng.choice(regions, size=n_customers, p=region_probs)
    cust_tiers = rng.choice(tiers, size=n_customers, p=tier_probs)
    cust_quarters = rng.choice(quarters, size=n_customers, p=quarter_probs)
    daily_rates = np.array([tier_rates[t] for t in cust_tiers])

    deposit_pct = np.round(rng.uniform(0.05, 0.25, size=n_customers), 3)
    tenure_months = rng.integers(1, 25, size=n_customers)
    agent_ids = np.array([f"AGT-{i:03d}" for i in rng.integers(1, 121, size=n_customers)])
    credit_score = np.clip(rng.normal(640, 85, size=n_customers), 350, 850).astype(int)

    # Underlying risk drivers: low deposit, low credit score, higher tier rate, regional variance
    region_risk = np.where(cust_regions == "Region B (West)", 0.35, np.where(cust_regions == "Region A (East)", 0.0, -0.20))
    risk_logit = (
        -1.35
        - 4.5 * (deposit_pct - 0.12)
        - 0.008 * (credit_score - 620)
        + 0.45 * (daily_rates - 0.45)
        + region_risk
        + rng.normal(0, 0.45, size=n_customers)
    )
    default_prob = 1.0 / (1.0 + np.exp(-risk_logit))
    defaulted = (rng.uniform(0, 1, size=n_customers) < default_prob).astype(int)

    # Missed payments & days since last payment correlate with default/churn
    missed_30d = np.where(
        defaulted == 1,
        rng.integers(2, 10, size=n_customers),
        rng.poisson(0.6, size=n_customers),
    )
    days_since_last = np.where(
        defaulted == 1,
        rng.integers(18, 75, size=n_customers),
        rng.integers(0, 14, size=n_customers),
    )
    total_paid_pct = np.round(
        np.clip(
            deposit_pct + (tenure_months / 24.0) * (1 - deposit_pct) * np.where(defaulted == 1, 0.45, 0.95),
            0.05,
            1.0,
        ),
        3,
    )

    # Churn: customers inactive >30 days or defaulted early
    churn_logit = -1.8 + 0.08 * (days_since_last - 20) + 0.35 * missed_30d - 0.06 * tenure_months
    churn_prob = 1.0 / (1.0 + np.exp(-churn_logit))
    churned = (rng.uniform(0, 1, size=n_customers) < churn_prob).astype(int)

    customers_df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{100000 + i}" for i in range(n_customers)],
            "region": cust_regions,
            "product_tier": cust_tiers,
            "daily_rate_usd": daily_rates,
            "deposit_pct": deposit_pct,
            "tenure_months": tenure_months,
            "agent_id": agent_ids,
            "onboarding_quarter": cust_quarters,
            "credit_score": credit_score,
            "missed_payments_30d": missed_30d,
            "days_since_last_payment": days_since_last,
            "total_paid_pct": total_paid_pct,
            "defaulted": defaulted,
            "churned": churned,
        }
    )

    # Generate 6-month payment activity ledger per customer (for SQL cohort & window queries)
    n_months = 6
    cust_idx = np.repeat(np.arange(n_customers), n_months)
    month_num = np.tile(np.arange(1, n_months + 1), n_customers)
    active_mask = month_num <= customers_df["tenure_months"].to_numpy()[cust_idx]

    cust_idx = cust_idx[active_mask]
    month_num = month_num[active_mask]
    c_def = defaulted[cust_idx]
    c_rate = daily_rates[cust_idx]

    on_time_prob = np.where(c_def == 1, np.maximum(0.20, 0.75 - 0.10 * month_num), 0.94)
    paid_on_time = (rng.uniform(0, 1, size=len(cust_idx)) < on_time_prob).astype(int)
    amount_usd = np.round(np.where(paid_on_time == 1, c_rate * 30, c_rate * rng.uniform(5, 18, size=len(cust_idx))), 2)

    payments_df = pd.DataFrame(
        {
            "payment_id": np.arange(1, len(cust_idx) + 1),
            "customer_id": customers_df["customer_id"].to_numpy()[cust_idx],
            "month_number": month_num,
            "amount_usd": amount_usd,
            "paid_on_time": paid_on_time,
        }
    )

    customers_df.to_csv(data_dir / "customers.csv", index=False)
    payments_df.to_csv(data_dir / "payments.csv", index=False)

    db_path = data_dir / "credit_risk_payg.db"
    with sqlite3.connect(db_path) as conn:
        customers_df.to_sql("customers", conn, if_exists="replace", index=False)
        payments_df.to_sql("payments", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cust_region ON customers(region)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pay_cust ON payments(customer_id, month_number)")

    print(f"Generated {len(customers_df):,} customers and {len(payments_df):,} payment records in {db_path}")


if __name__ == "__main__":
    main()
