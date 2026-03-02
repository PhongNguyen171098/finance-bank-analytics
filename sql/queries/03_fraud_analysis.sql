-- ============================================================
-- FILE: 03_fraud_analysis.sql
-- PROJECT: Finance & Banking Analytics Portfolio
-- DESCRIPTION: Credit Card Fraud Pattern Analysis
-- Source Dataset: Kaggle - Credit Card Fraud Detection (ULB)
-- ============================================================

-- ============================================================
-- SECTION 1: FRAUD OVERVIEW & CLASS DISTRIBUTION
-- ============================================================

-- 1.1 Fraud vs Legitimate Transaction Distribution
SELECT
    CASE WHEN is_fraud = 1 THEN 'Fraudulent' ELSE 'Legitimate' END AS transaction_type,
    COUNT(*)                                               AS total_transactions,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 4)   AS pct_of_total,
    ROUND(AVG(amount), 2)                                 AS avg_amount,
    ROUND(MIN(amount), 2)                                 AS min_amount,
    ROUND(MAX(amount), 2)                                 AS max_amount,
    ROUND(SUM(amount), 2)                                 AS total_amount
FROM credit_card_transactions
GROUP BY is_fraud;

-- 1.2 Fraud Rate by Transaction Amount Buckets
SELECT
    CASE
        WHEN amount = 0              THEN '0. Zero Amount'
        WHEN amount < 10             THEN '1. Micro (< $10)'
        WHEN amount < 50             THEN '2. Small ($10-$50)'
        WHEN amount < 200            THEN '3. Medium ($50-$200)'
        WHEN amount < 1000           THEN '4. Large ($200-$1,000)'
        ELSE                              '5. Very Large (> $1,000)'
    END                                                    AS amount_bucket,
    COUNT(*)                                               AS total_transactions,
    SUM(is_fraud)                                          AS fraud_count,
    ROUND(AVG(is_fraud) * 100, 4)                        AS fraud_rate_pct,
    ROUND(AVG(amount), 2)                                 AS avg_amount
FROM credit_card_transactions
GROUP BY amount_bucket
ORDER BY amount_bucket;

-- ============================================================
-- SECTION 2: TIME-BASED FRAUD PATTERNS
-- ============================================================

-- 2.1 Fraud Rate by Hour of Day (time_seconds since first transaction)
SELECT
    FLOOR(MOD(time_seconds, 86400) / 3600)::INT          AS hour_of_day,
    COUNT(*)                                               AS total_transactions,
    SUM(is_fraud)                                          AS fraud_count,
    ROUND(AVG(is_fraud) * 100, 4)                        AS fraud_rate_pct,
    ROUND(AVG(amount), 2)                                 AS avg_amount
FROM credit_card_transactions
GROUP BY hour_of_day
ORDER BY hour_of_day;

-- 2.2 Fraud Transaction Rolling Count (Window Function)
WITH hourly_stats AS (
    SELECT
        FLOOR(time_seconds / 3600)::INT                   AS hour_bucket,
        COUNT(*)                                           AS total_txns,
        SUM(is_fraud)                                      AS fraud_txns,
        ROUND(SUM(amount), 2)                             AS total_amount
    FROM credit_card_transactions
    GROUP BY hour_bucket
)
SELECT
    hour_bucket,
    total_txns,
    fraud_txns,
    total_amount,
    SUM(fraud_txns) OVER (ORDER BY hour_bucket ROWS BETWEEN 5 PRECEDING AND CURRENT ROW)  AS rolling_6h_fraud,
    ROUND(AVG(fraud_txns) OVER (ORDER BY hour_bucket ROWS BETWEEN 23 PRECEDING AND CURRENT ROW), 2) AS rolling_24h_avg_fraud
FROM hourly_stats
ORDER BY hour_bucket;

-- ============================================================
-- SECTION 3: STATISTICAL PROFILE OF FRAUD
-- ============================================================

-- 3.1 Amount Statistics: Fraud vs Legitimate
SELECT
    CASE WHEN is_fraud = 1 THEN 'Fraudulent' ELSE 'Legitimate' END AS type,
    COUNT(*)                                               AS count,
    ROUND(AVG(amount), 2)                                 AS mean_amount,
    ROUND(STDDEV(amount), 2)                              AS std_amount,
    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY amount)  AS q1_amount,
    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY amount)  AS median_amount,
    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY amount)  AS q3_amount,
    ROUND(MAX(amount), 2)                                 AS max_amount
FROM credit_card_transactions
GROUP BY is_fraud;

-- 3.2 Top Fraud Amount Percentiles
WITH fraud_only AS (
    SELECT amount
    FROM credit_card_transactions
    WHERE is_fraud = 1
)
SELECT
    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY amount)  AS median,
    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY amount)  AS p75,
    PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY amount)  AS p90,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY amount)  AS p95,
    PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY amount)  AS p99,
    MAX(amount)                                            AS max_fraud_amount
FROM fraud_only;

-- ============================================================
-- SECTION 4: FRAUD DETECTION INSIGHTS (Business Rules)
-- ============================================================

-- 4.1 High-Risk Transaction Flags
SELECT
    transaction_id,
    amount,
    time_seconds,
    is_fraud,
    CASE WHEN amount > 500  THEN 1 ELSE 0 END              AS flag_high_amount,
    CASE WHEN MOD(time_seconds::INT, 86400) < 18000
              OR MOD(time_seconds::INT, 86400) > 75600
                             THEN 1 ELSE 0 END              AS flag_night_time,
    CASE WHEN amount = ROUND(amount, 0) THEN 1 ELSE 0 END  AS flag_round_amount
FROM credit_card_transactions
WHERE is_fraud = 1
ORDER BY amount DESC
LIMIT 50;

-- 4.2 Alert Summary: Transactions matching multiple fraud signals
WITH transaction_flags AS (
    SELECT
        transaction_id,
        amount,
        is_fraud,
        (CASE WHEN amount > 500 THEN 1 ELSE 0 END
         + CASE WHEN MOD(time_seconds::INT, 86400) < 18000 OR MOD(time_seconds::INT, 86400) > 75600 THEN 1 ELSE 0 END
         + CASE WHEN amount = ROUND(amount, 0) THEN 1 ELSE 0 END
        )                                                    AS alert_score
    FROM credit_card_transactions
)
SELECT
    alert_score,
    COUNT(*)                                               AS total_transactions,
    SUM(is_fraud)                                          AS actual_frauds,
    ROUND(AVG(is_fraud) * 100, 2)                        AS fraud_hit_rate_pct
FROM transaction_flags
GROUP BY alert_score
ORDER BY alert_score DESC;
