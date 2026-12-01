-- Micro-Credit & PAYG Financing: Credit Risk, Loan Default & Churn Analysis (SQLite)

-- 1. Regional & Product Tier Risk Summary
SELECT
    region,
    product_tier,
    COUNT(*) AS total_customers,
    ROUND(100.0 * AVG(defaulted), 2) AS default_rate_pct,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(AVG(deposit_pct) * 100.0, 2) AS avg_deposit_pct,
    ROUND(AVG(credit_score), 1) AS avg_credit_score
FROM customers
GROUP BY region, product_tier
ORDER BY default_rate_pct DESC;

-- 2. Deposit Band vs. Default & Churn (Underwriting Threshold Analysis)
WITH banded AS (
    SELECT
        CASE
            WHEN deposit_pct < 0.10 THEN 'Low (<10%)'
            WHEN deposit_pct < 0.18 THEN 'Medium (10%-18%)'
            ELSE 'High (>=18%)'
        END AS deposit_band,
        defaulted,
        churned,
        missed_payments_30d
    FROM customers
)
SELECT
    deposit_band,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(defaulted), 2) AS default_rate_pct,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(AVG(missed_payments_30d), 2) AS avg_missed_30d
FROM banded
GROUP BY deposit_band
ORDER BY default_rate_pct DESC;

-- 3. Onboarding Cohort Retention (Month 1 to Month 6 On-Time Payment Rate)
SELECT
    c.onboarding_quarter,
    p.month_number,
    COUNT(DISTINCT p.customer_id) AS active_customers,
    ROUND(100.0 * AVG(p.paid_on_time), 2) AS on_time_payment_pct,
    ROUND(SUM(p.amount_usd), 2) AS total_collected_usd
FROM payments p
JOIN customers c ON c.customer_id = p.customer_id
GROUP BY c.onboarding_quarter, p.month_number
ORDER BY c.onboarding_quarter, p.month_number;

-- 4. Top 10 Highest-Risk Field Agents (Min 50 Customers) using Window Ranking
WITH agent_stats AS (
    SELECT
        agent_id,
        COUNT(*) AS portfolio_size,
        ROUND(100.0 * AVG(defaulted), 2) AS default_rate_pct,
        ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct
    FROM customers
    GROUP BY agent_id
    HAVING COUNT(*) >= 50
)
SELECT
    agent_id,
    portfolio_size,
    default_rate_pct,
    churn_rate_pct,
    RANK() OVER (ORDER BY default_rate_pct DESC) AS risk_rank
FROM agent_stats
ORDER BY risk_rank
LIMIT 10;

-- 5. Early-Warning High-Risk Watchlist (Active Delinquency Signals)
SELECT
    customer_id,
    region,
    product_tier,
    agent_id,
    credit_score,
    missed_payments_30d,
    days_since_last_payment,
    total_paid_pct
FROM customers
WHERE missed_payments_30d >= 3
  AND days_since_last_payment >= 21
  AND total_paid_pct < 0.60
ORDER BY days_since_last_payment DESC, missed_payments_30d DESC
LIMIT 25;
