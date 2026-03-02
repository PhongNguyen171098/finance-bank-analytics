-- ============================================================
-- FILE: 02_loan_analysis.sql
-- PROJECT: Finance & Banking Analytics Portfolio
-- DESCRIPTION: Credit Risk & Loan Default Analysis
-- Source Dataset: Home Credit Default Risk (Kaggle)
-- ============================================================

-- ============================================================
-- SECTION 1: OVERVIEW — Default Rate by Demographics
-- ============================================================

-- 1.1 Overall Default Rate
SELECT
    COUNT(*)                                                AS total_applications,
    SUM(target)                                            AS total_defaults,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct,
    ROUND(AVG(amt_income_total), 0)                       AS avg_income,
    ROUND(AVG(amt_credit), 0)                             AS avg_loan_amount
FROM loan_applications;

-- 1.2 Default Rate by Gender
SELECT
    code_gender,
    COUNT(*)                                               AS total,
    SUM(target)                                            AS defaults,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct,
    ROUND(AVG(amt_income_total), 0)                       AS avg_income,
    ROUND(AVG(amt_credit), 0)                             AS avg_credit
FROM loan_applications
WHERE code_gender IN ('M', 'F')
GROUP BY code_gender
ORDER BY default_rate_pct DESC;

-- 1.3 Default Rate by Education Level
SELECT
    name_education_type,
    COUNT(*)                                               AS total_applicants,
    SUM(target)                                            AS defaults,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct
FROM loan_applications
GROUP BY name_education_type
ORDER BY default_rate_pct DESC;

-- 1.4 Default Rate by Income Type
SELECT
    name_income_type,
    COUNT(*)                                               AS total,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct,
    ROUND(AVG(amt_income_total), 0)                       AS avg_income,
    ROUND(AVG(amt_credit) / NULLIF(AVG(amt_income_total), 0), 2) AS credit_to_income_ratio
FROM loan_applications
GROUP BY name_income_type
ORDER BY default_rate_pct DESC;

-- ============================================================
-- SECTION 2: RISK SCORING — Credit Score Buckets
-- ============================================================

-- 2.1 Default Rate by External Credit Score Buckets (Ext Source 2)
SELECT
    CASE
        WHEN ext_source_2 < 0.2  THEN '1. Very Low (< 0.2)'
        WHEN ext_source_2 < 0.4  THEN '2. Low (0.2 - 0.4)'
        WHEN ext_source_2 < 0.6  THEN '3. Medium (0.4 - 0.6)'
        WHEN ext_source_2 < 0.8  THEN '4. High (0.6 - 0.8)'
        ELSE                          '5. Very High (> 0.8)'
    END                                                    AS credit_score_bucket,
    COUNT(*)                                               AS total_applications,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct,
    ROUND(AVG(amt_income_total), 0)                       AS avg_income,
    ROUND(AVG(amt_credit), 0)                             AS avg_credit_amount
FROM loan_applications
WHERE ext_source_2 IS NOT NULL
GROUP BY credit_score_bucket
ORDER BY credit_score_bucket;

-- 2.2 Loan-to-Income Ratio Risk Analysis
SELECT
    CASE
        WHEN (amt_credit / NULLIF(amt_income_total, 0)) < 0.5  THEN '1. Low LTI (< 50%)'
        WHEN (amt_credit / NULLIF(amt_income_total, 0)) < 1.0  THEN '2. Moderate LTI (50%-100%)'
        WHEN (amt_credit / NULLIF(amt_income_total, 0)) < 2.0  THEN '3. High LTI (100%-200%)'
        ELSE                                                          '4. Very High LTI (> 200%)'
    END                                                    AS lti_bucket,
    COUNT(*)                                               AS applications,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct,
    ROUND(AVG(amt_credit / NULLIF(amt_income_total, 0)), 2) AS avg_lti
FROM loan_applications
WHERE amt_income_total > 0
GROUP BY lti_bucket
ORDER BY lti_bucket;

-- ============================================================
-- SECTION 3: EMPLOYMENT ANALYSIS
-- ============================================================

-- 3.1 Default Rate by Employment Duration Buckets
SELECT
    CASE
        WHEN days_employed > 0             THEN '0. Unemployed'     -- Positive value = unemployed flag
        WHEN days_employed > -365          THEN '1. < 1 Year'
        WHEN days_employed > -1095         THEN '2. 1-3 Years'
        WHEN days_employed > -1825         THEN '3. 3-5 Years'
        WHEN days_employed > -3650         THEN '4. 5-10 Years'
        ELSE                                    '5. 10+ Years'
    END                                                    AS employment_bucket,
    COUNT(*)                                               AS total,
    SUM(target)                                            AS defaults,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct
FROM loan_applications
GROUP BY employment_bucket
ORDER BY employment_bucket;

-- 3.2 Age Group Risk Analysis (days_birth is negative)
SELECT
    CASE
        WHEN ABS(days_birth) / 365 < 25   THEN '1. Under 25'
        WHEN ABS(days_birth) / 365 < 35   THEN '2. 25-34'
        WHEN ABS(days_birth) / 365 < 45   THEN '3. 35-44'
        WHEN ABS(days_birth) / 365 < 55   THEN '4. 45-54'
        ELSE                                    '5. 55+'
    END                                                    AS age_group,
    COUNT(*)                                               AS total,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct,
    ROUND(AVG(amt_credit), 0)                             AS avg_loan_amount,
    ROUND(AVG(amt_income_total), 0)                       AS avg_income
FROM loan_applications
GROUP BY age_group
ORDER BY age_group;

-- ============================================================
-- SECTION 4: ADVANCED — CTE MULTI-FACTOR RISK ANALYSIS
-- ============================================================

-- 4.1 High-Risk Customer Profile using CTE
WITH risk_features AS (
    SELECT
        sk_id_curr,
        target,
        code_gender,
        name_education_type,
        name_income_type,
        ROUND(amt_credit / NULLIF(amt_income_total, 0), 2)  AS lti_ratio,
        ABS(days_birth) / 365                                AS age_years,
        ext_source_2,
        CASE WHEN ext_source_2 < 0.3 THEN 1 ELSE 0 END      AS low_credit_score,
        CASE WHEN amt_credit / NULLIF(amt_income_total, 0) > 2 THEN 1 ELSE 0 END AS high_lti
    FROM loan_applications
),
risk_scoring AS (
    SELECT
        *,
        (low_credit_score + high_lti) AS risk_score
    FROM risk_features
)
SELECT
    risk_score,
    COUNT(*)                                               AS total_customers,
    ROUND(AVG(target) * 100, 2)                           AS actual_default_rate,
    ROUND(AVG(lti_ratio), 2)                              AS avg_lti,
    ROUND(AVG(ext_source_2), 3)                           AS avg_credit_score,
    ROUND(AVG(age_years), 1)                              AS avg_age
FROM risk_scoring
GROUP BY risk_score
ORDER BY risk_score;

-- 4.2 Window Function: Running Default Rate by Application Date (if date available)
-- Monthly trend analysis via ranking
SELECT
    name_contract_type,
    name_income_type,
    ROUND(AVG(target) * 100, 2)                           AS default_rate_pct,
    COUNT(*)                                               AS total,
    RANK() OVER (ORDER BY AVG(target) DESC)               AS risk_rank
FROM loan_applications
GROUP BY name_contract_type, name_income_type
ORDER BY risk_rank;
