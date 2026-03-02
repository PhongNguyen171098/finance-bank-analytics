-- ============================================================
-- FILE: 06_business_views.sql
-- PROJECT: Finance & Banking Analytics Portfolio
-- DESCRIPTION: Reusable Business Intelligence Views
-- ============================================================

-- ============================================================
-- VIEW 1: Loan Risk Dashboard
-- ============================================================
CREATE OR REPLACE VIEW vw_loan_risk_dashboard AS
SELECT
    name_income_type,
    name_education_type,
    code_gender,
    COUNT(*)                                               AS total_applications,
    SUM(target)                                            AS defaults,
    ROUND(AVG(target) * 100, 2)                          AS default_rate_pct,
    ROUND(AVG(amt_credit), 0)                             AS avg_loan_amount,
    ROUND(AVG(amt_income_total), 0)                       AS avg_income,
    ROUND(AVG(amt_credit / NULLIF(amt_income_total, 0)), 2) AS avg_lti_ratio,
    ROUND(AVG(COALESCE(ext_source_2, 0)), 3)              AS avg_credit_score
FROM loan_applications
GROUP BY name_income_type, name_education_type, code_gender;

-- ============================================================
-- VIEW 2: Customer Churn Summary View
-- ============================================================
CREATE OR REPLACE VIEW vw_churn_summary AS
SELECT
    geography,
    gender,
    CASE
        WHEN age < 30             THEN 'Under 30'
        WHEN age BETWEEN 30 AND 44 THEN '30-44'
        WHEN age BETWEEN 45 AND 59 THEN '45-59'
        ELSE '60+'
    END                                                    AS age_group,
    CASE
        WHEN balance = 0          THEN 'Zero Balance'
        WHEN balance < 50000      THEN 'Low'
        WHEN balance < 100000     THEN 'Medium'
        ELSE 'High'
    END                                                    AS balance_tier,
    num_of_products,
    is_active_member,
    COUNT(*)                                               AS customers,
    SUM(exited)                                            AS churned,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(balance), 2)                                AS avg_balance,
    ROUND(AVG(credit_score), 0)                           AS avg_credit_score
FROM bank_customers
GROUP BY geography, gender, age_group, balance_tier, num_of_products, is_active_member;

-- ============================================================
-- VIEW 3: Fraud Alert Monitor
-- ============================================================
CREATE OR REPLACE VIEW vw_fraud_monitor AS
SELECT
    FLOOR(time_seconds / 3600)                             AS hour_bucket,
    CASE
        WHEN amount < 10   THEN 'Micro'
        WHEN amount < 100  THEN 'Small'
        WHEN amount < 500  THEN 'Medium'
        ELSE 'Large'
    END                                                    AS amount_category,
    COUNT(*)                                               AS total_transactions,
    SUM(is_fraud)                                          AS fraud_count,
    ROUND(AVG(is_fraud) * 100, 4)                        AS fraud_rate_pct,
    ROUND(AVG(amount), 2)                                 AS avg_amount,
    ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END), 2) AS fraud_loss_amount
FROM credit_card_transactions
GROUP BY hour_bucket, amount_category;

-- ============================================================
-- VIEW 4: RFM Segment Overview
-- ============================================================
CREATE OR REPLACE VIEW vw_rfm_segment_overview AS
WITH rfm_raw AS (
    SELECT
        customer_id,
        CURRENT_DATE - MAX(transaction_date)               AS recency_days,
        COUNT(DISTINCT transaction_id)                     AS frequency,
        ROUND(SUM(amount), 2)                             AS monetary
    FROM financial_transactions
    WHERE status = 'completed' AND transaction_type = 'debit'
    GROUP BY customer_id
),
rfm_scores AS (
    SELECT
        customer_id,
        recency_days, frequency, monetary,
        6 - NTILE(5) OVER (ORDER BY recency_days)         AS r_score,
        NTILE(5) OVER (ORDER BY frequency)                 AS f_score,
        NTILE(5) OVER (ORDER BY monetary)                  AS m_score
    FROM rfm_raw
)
SELECT
    customer_id,
    recency_days,
    frequency,
    monetary,
    r_score, f_score, m_score,
    (r_score + f_score + m_score)                         AS total_rfm_score,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
        WHEN r_score >= 3 AND f_score >= 3               THEN 'Loyal Customers'
        WHEN r_score >= 4 AND f_score <= 2               THEN 'Recent Customers'
        WHEN r_score <= 2 AND f_score >= 4               THEN 'At Risk'
        WHEN r_score = 1 AND f_score = 1                 THEN 'Lost'
        ELSE 'Need Attention'
    END                                                    AS segment
FROM rfm_scores;
