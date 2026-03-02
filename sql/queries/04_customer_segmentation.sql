-- ============================================================
-- FILE: 04_customer_segmentation.sql
-- PROJECT: Finance & Banking Analytics Portfolio
-- DESCRIPTION: RFM Customer Segmentation for Banking
-- Source Dataset: Kaggle - Financial Transactions Dataset
-- ============================================================

-- ============================================================
-- SECTION 1: RFM CALCULATION
-- ============================================================

-- 1.1 Calculate RFM Raw Metrics per Customer
WITH rfm_base AS (
    SELECT
        customer_id,
        MAX(transaction_date)                              AS last_transaction_date,
        CURRENT_DATE - MAX(transaction_date)               AS recency_days,
        COUNT(DISTINCT transaction_id)                     AS frequency,
        ROUND(SUM(CASE WHEN transaction_type = 'debit' THEN amount ELSE 0 END), 2) AS monetary_spend
    FROM financial_transactions
    WHERE status = 'completed'
      AND transaction_type = 'debit'
      AND transaction_date >= CURRENT_DATE - INTERVAL '365 days'
    GROUP BY customer_id
),

-- 1.2 Score RFM (1-5 scale using NTILE)
rfm_scored AS (
    SELECT
        customer_id,
        recency_days,
        frequency,
        monetary_spend,
        -- Recency: Lower days = better = higher score
        6 - NTILE(5) OVER (ORDER BY recency_days ASC)     AS r_score,
        NTILE(5) OVER (ORDER BY frequency ASC)             AS f_score,
        NTILE(5) OVER (ORDER BY monetary_spend ASC)        AS m_score
    FROM rfm_base
),

-- 1.3 Combine RFM Score
rfm_combined AS (
    SELECT
        *,
        (r_score + f_score + m_score)                      AS rfm_total_score,
        CONCAT(r_score::TEXT, f_score::TEXT, m_score::TEXT) AS rfm_code
    FROM rfm_scored
)

-- 1.4 Assign Customer Segments
SELECT
    customer_id,
    recency_days,
    frequency,
    monetary_spend,
    r_score,
    f_score,
    m_score,
    rfm_total_score,
    rfm_code,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4  THEN '⭐ Champions'
        WHEN r_score >= 3 AND f_score >= 3                   THEN '💎 Loyal Customers'
        WHEN r_score >= 4 AND f_score <= 2                   THEN '🆕 Recent Customers'
        WHEN r_score >= 3 AND f_score <= 3 AND m_score >= 3  THEN '🌟 Potential Loyalists'
        WHEN r_score <= 2 AND f_score >= 4                   THEN '⚠️ At Risk'
        WHEN r_score <= 2 AND f_score >= 2 AND m_score >= 2  THEN '😴 Hibernating'
        WHEN r_score = 1 AND f_score = 1                     THEN '💀 Lost Customers'
        ELSE                                                       '📊 Need Attention'
    END                                                    AS customer_segment
FROM rfm_combined
ORDER BY rfm_total_score DESC;

-- ============================================================
-- SECTION 2: SEGMENT SUMMARY ANALYSIS
-- ============================================================

-- 2.1 Segment Revenue & Size Overview
WITH rfm_base AS (
    SELECT
        customer_id,
        CURRENT_DATE - MAX(transaction_date)               AS recency_days,
        COUNT(DISTINCT transaction_id)                     AS frequency,
        ROUND(SUM(amount), 2)                             AS monetary_spend
    FROM financial_transactions
    WHERE status = 'completed' AND transaction_type = 'debit'
      AND transaction_date >= CURRENT_DATE - INTERVAL '365 days'
    GROUP BY customer_id
),
rfm_scored AS (
    SELECT
        customer_id, recency_days, frequency, monetary_spend,
        6 - NTILE(5) OVER (ORDER BY recency_days)         AS r_score,
        NTILE(5) OVER (ORDER BY frequency)                 AS f_score,
        NTILE(5) OVER (ORDER BY monetary_spend)            AS m_score
    FROM rfm_base
),
segmented AS (
    SELECT *,
        CASE
            WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4  THEN 'Champions'
            WHEN r_score >= 3 AND f_score >= 3                   THEN 'Loyal Customers'
            WHEN r_score >= 4 AND f_score <= 2                   THEN 'Recent Customers'
            WHEN r_score >= 3 AND f_score <= 3 AND m_score >= 3  THEN 'Potential Loyalists'
            WHEN r_score <= 2 AND f_score >= 4                   THEN 'At Risk'
            WHEN r_score <= 2 AND f_score >= 2 AND m_score >= 2  THEN 'Hibernating'
            WHEN r_score = 1 AND f_score = 1                     THEN 'Lost'
            ELSE                                                       'Need Attention'
        END AS segment
    FROM rfm_scored
)
SELECT
    segment,
    COUNT(*)                                               AS customer_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2)   AS pct_customers,
    ROUND(SUM(monetary_spend), 0)                         AS total_revenue,
    ROUND(SUM(monetary_spend) * 100.0 / SUM(SUM(monetary_spend)) OVER (), 2) AS pct_revenue,
    ROUND(AVG(monetary_spend), 2)                         AS avg_spend,
    ROUND(AVG(frequency), 1)                              AS avg_transactions,
    ROUND(AVG(recency_days), 0)                           AS avg_recency_days
FROM segmented
GROUP BY segment
ORDER BY total_revenue DESC;

-- ============================================================
-- SECTION 3: SPENDING PATTERNS BY MERCHANT CATEGORY
-- ============================================================

-- 3.1 Top Merchant Categories by Spend & Frequency
SELECT
    merchant_category,
    COUNT(DISTINCT customer_id)                            AS unique_customers,
    COUNT(*)                                               AS total_transactions,
    ROUND(SUM(amount), 2)                                 AS total_spend,
    ROUND(AVG(amount), 2)                                 AS avg_transaction_value,
    ROUND(SUM(amount) / NULLIF(COUNT(DISTINCT customer_id), 0), 2) AS spend_per_customer,
    RANK() OVER (ORDER BY SUM(amount) DESC)               AS revenue_rank
FROM financial_transactions
WHERE status = 'completed' AND transaction_type = 'debit'
GROUP BY merchant_category
ORDER BY total_spend DESC
LIMIT 20;

-- 3.2 Monthly Spending Trend
SELECT
    DATE_TRUNC('month', transaction_date)                  AS month,
    COUNT(DISTINCT customer_id)                            AS active_customers,
    COUNT(*)                                               AS total_transactions,
    ROUND(SUM(amount), 2)                                 AS total_spend,
    ROUND(AVG(amount), 2)                                 AS avg_transaction,
    ROUND(SUM(amount) - LAG(SUM(amount)) OVER (ORDER BY DATE_TRUNC('month', transaction_date)), 2) AS mom_change
FROM financial_transactions
WHERE status = 'completed'
GROUP BY DATE_TRUNC('month', transaction_date)
ORDER BY month;
