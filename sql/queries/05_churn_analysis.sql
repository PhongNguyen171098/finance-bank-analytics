-- ============================================================
-- FILE: 05_churn_analysis.sql
-- PROJECT: Finance & Banking Analytics Portfolio
-- DESCRIPTION: Bank Customer Churn Analysis
-- Source Dataset: Kaggle - Bank Customer Churn Prediction
-- ============================================================

-- ============================================================
-- SECTION 1: CHURN OVERVIEW
-- ============================================================

-- 1.1 Overall Churn Rate
SELECT
    COUNT(*)                                               AS total_customers,
    SUM(exited)                                            AS churned,
    COUNT(*) - SUM(exited)                                AS retained,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct
FROM bank_customers;

-- 1.2 Churn Rate by Country (Geography)
SELECT
    geography,
    COUNT(*)                                               AS total_customers,
    SUM(exited)                                            AS churned,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(credit_score), 0)                           AS avg_credit_score,
    ROUND(AVG(balance), 2)                                AS avg_balance,
    ROUND(AVG(estimated_salary), 0)                       AS avg_salary
FROM bank_customers
GROUP BY geography
ORDER BY churn_rate_pct DESC;

-- 1.3 Churn Rate by Gender
SELECT
    gender,
    COUNT(*)                                               AS total,
    SUM(exited)                                            AS churned,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(age), 1)                                    AS avg_age,
    ROUND(AVG(balance), 2)                                AS avg_balance
FROM bank_customers
GROUP BY gender;

-- ============================================================
-- SECTION 2: PRODUCT & ENGAGEMENT ANALYSIS
-- ============================================================

-- 2.1 Churn by Number of Products
SELECT
    num_of_products,
    COUNT(*)                                               AS total_customers,
    SUM(exited)                                            AS churned,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(balance), 2)                                AS avg_balance,
    ROUND(AVG(credit_score), 0)                           AS avg_credit_score
FROM bank_customers
GROUP BY num_of_products
ORDER BY num_of_products;

-- 2.2 Activity Status Impact on Churn
SELECT
    CASE WHEN is_active_member = 1 THEN 'Active' ELSE 'Inactive' END AS activity_status,
    CASE WHEN has_cr_card = 1 THEN 'Has Card' ELSE 'No Card' END      AS credit_card_status,
    COUNT(*)                                               AS total,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(balance), 2)                                AS avg_balance
FROM bank_customers
GROUP BY is_active_member, has_cr_card
ORDER BY churn_rate_pct DESC;

-- 2.3 Tenure vs Churn (Loyalty Analysis)
SELECT
    tenure                                                 AS years_as_customer,
    COUNT(*)                                               AS total,
    SUM(exited)                                            AS churned,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(balance), 2)                                AS avg_balance
FROM bank_customers
GROUP BY tenure
ORDER BY tenure;

-- ============================================================
-- SECTION 3: DEMOGRAPHIC RISK ANALYSIS
-- ============================================================

-- 3.1 Age Group Churn Analysis
SELECT
    CASE
        WHEN age < 30         THEN '1. Under 30'
        WHEN age BETWEEN 30 AND 39 THEN '2. 30-39'
        WHEN age BETWEEN 40 AND 49 THEN '3. 40-49'
        WHEN age BETWEEN 50 AND 59 THEN '4. 50-59'
        ELSE                       '5. 60+'
    END                                                    AS age_group,
    COUNT(*)                                               AS total,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(credit_score), 0)                           AS avg_credit_score,
    ROUND(AVG(balance), 2)                                AS avg_balance,
    ROUND(AVG(estimated_salary), 0)                       AS avg_salary
FROM bank_customers
GROUP BY age_group
ORDER BY age_group;

-- 3.2 Credit Score Bucket Churn Rate
SELECT
    CASE
        WHEN credit_score < 500 THEN '1. Poor (< 500)'
        WHEN credit_score < 600 THEN '2. Fair (500-599)'
        WHEN credit_score < 700 THEN '3. Good (600-699)'
        WHEN credit_score < 800 THEN '4. Very Good (700-799)'
        ELSE                         '5. Excellent (800+)'
    END                                                    AS credit_category,
    COUNT(*)                                               AS total_customers,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(balance), 2)                                AS avg_balance
FROM bank_customers
GROUP BY credit_category
ORDER BY credit_category;

-- 3.3 Balance Segment Churn
SELECT
    CASE
        WHEN balance = 0              THEN '1. Zero Balance'
        WHEN balance < 50000          THEN '2. Low (< $50K)'
        WHEN balance < 100000         THEN '3. Medium ($50K-$100K)'
        WHEN balance < 150000         THEN '4. High ($100K-$150K)'
        ELSE                               '5. Premium (> $150K)'
    END                                                    AS balance_segment,
    COUNT(*)                                               AS total,
    ROUND(AVG(exited) * 100, 2)                          AS churn_rate_pct,
    ROUND(AVG(credit_score), 0)                           AS avg_credit_score,
    ROUND(AVG(num_of_products), 2)                        AS avg_products
FROM bank_customers
GROUP BY balance_segment
ORDER BY balance_segment;

-- ============================================================
-- SECTION 4: HIGH-RISK CUSTOMER IDENTIFICATION
-- ============================================================

-- 4.1 High-Risk Profile: Multi-factor Churn Score
WITH churn_risk AS (
    SELECT
        customer_id,
        surname,
        geography,
        gender,
        age,
        balance,
        credit_score,
        num_of_products,
        is_active_member,
        exited,
        -- Risk factors
        CASE WHEN age BETWEEN 45 AND 65   THEN 2 ELSE 0 END AS age_risk,
        CASE WHEN is_active_member = 0    THEN 2 ELSE 0 END AS activity_risk,
        CASE WHEN num_of_products >= 3    THEN 2 ELSE 0 END AS product_risk,
        CASE WHEN geography = 'Germany'   THEN 1 ELSE 0 END AS geo_risk,
        CASE WHEN balance > 100000        THEN 1 ELSE 0 END AS balance_risk,
        CASE WHEN credit_score < 600      THEN 1 ELSE 0 END AS credit_risk
    FROM bank_customers
    WHERE exited = 0  -- Only active customers (for action)
)
SELECT
    customer_id,
    surname,
    geography,
    age,
    credit_score,
    balance,
    num_of_products,
    is_active_member,
    (age_risk + activity_risk + product_risk + geo_risk + balance_risk + credit_risk) AS churn_risk_score,
    CASE
        WHEN (age_risk + activity_risk + product_risk + geo_risk + balance_risk + credit_risk) >= 6 THEN '🔴 Critical Risk'
        WHEN (age_risk + activity_risk + product_risk + geo_risk + balance_risk + credit_risk) >= 4 THEN '🟠 High Risk'
        WHEN (age_risk + activity_risk + product_risk + geo_risk + balance_risk + credit_risk) >= 2 THEN '🟡 Medium Risk'
        ELSE '🟢 Low Risk'
    END AS risk_label
FROM churn_risk
ORDER BY churn_risk_score DESC
LIMIT 100;

-- 4.2 Churn Risk Summary by Label
WITH churn_risk AS (
    SELECT
        CASE
            WHEN (
                CASE WHEN age BETWEEN 45 AND 65 THEN 2 ELSE 0 END +
                CASE WHEN is_active_member = 0 THEN 2 ELSE 0 END +
                CASE WHEN num_of_products >= 3 THEN 2 ELSE 0 END +
                CASE WHEN geography = 'Germany' THEN 1 ELSE 0 END +
                CASE WHEN balance > 100000 THEN 1 ELSE 0 END +
                CASE WHEN credit_score < 600 THEN 1 ELSE 0 END
            ) >= 6 THEN 'Critical Risk'
            WHEN (
                CASE WHEN age BETWEEN 45 AND 65 THEN 2 ELSE 0 END +
                CASE WHEN is_active_member = 0 THEN 2 ELSE 0 END +
                CASE WHEN num_of_products >= 3 THEN 2 ELSE 0 END +
                CASE WHEN geography = 'Germany' THEN 1 ELSE 0 END +
                CASE WHEN balance > 100000 THEN 1 ELSE 0 END +
                CASE WHEN credit_score < 600 THEN 1 ELSE 0 END
            ) >= 4 THEN 'High Risk'
            WHEN (
                CASE WHEN age BETWEEN 45 AND 65 THEN 2 ELSE 0 END +
                CASE WHEN is_active_member = 0 THEN 2 ELSE 0 END +
                CASE WHEN num_of_products >= 3 THEN 2 ELSE 0 END +
                CASE WHEN geography = 'Germany' THEN 1 ELSE 0 END +
                CASE WHEN balance > 100000 THEN 1 ELSE 0 END +
                CASE WHEN credit_score < 600 THEN 1 ELSE 0 END
            ) >= 2 THEN 'Medium Risk'
            ELSE 'Low Risk'
        END AS risk_label,
        exited
    FROM bank_customers
)
SELECT
    risk_label,
    COUNT(*)                                               AS total_customers,
    SUM(exited)                                            AS actual_churned,
    ROUND(AVG(exited) * 100, 2)                          AS actual_churn_rate
FROM churn_risk
GROUP BY risk_label
ORDER BY actual_churn_rate DESC;
