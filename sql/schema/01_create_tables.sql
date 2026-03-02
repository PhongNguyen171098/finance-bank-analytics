-- ============================================================
-- FILE: 01_create_tables.sql
-- PROJECT: Finance & Banking Analytics Portfolio
-- DESCRIPTION: Schema creation for all finance datasets
-- AUTHOR: Phong Nguyen (PhongNguyen171098)
-- DATE: 2025
-- ============================================================

-- ============================================================
-- 1. LOAN DEFAULT / CREDIT RISK TABLE
-- Source: Kaggle - Home Credit Default Risk
-- ============================================================
CREATE TABLE IF NOT EXISTS loan_applications (
    sk_id_curr          BIGINT PRIMARY KEY,
    target              SMALLINT,                   -- 1=Default, 0=No Default
    name_contract_type  VARCHAR(30),                -- Cash loans / Revolving loans
    code_gender         CHAR(1),                    -- M/F
    flag_own_car        CHAR(1),
    flag_own_realty     CHAR(1),
    cnt_children        SMALLINT,
    amt_income_total    DECIMAL(15,2),
    amt_credit          DECIMAL(15,2),
    amt_annuity         DECIMAL(15,2),
    amt_goods_price     DECIMAL(15,2),
    name_income_type    VARCHAR(50),
    name_education_type VARCHAR(80),
    name_family_status  VARCHAR(50),
    name_housing_type   VARCHAR(50),
    days_birth          INTEGER,                    -- Negative: days before application
    days_employed       INTEGER,
    days_registration   DECIMAL(8,2),
    days_id_publish     INTEGER,
    occupation_type     VARCHAR(50),
    cnt_fam_members     DECIMAL(4,1),
    region_rating_client SMALLINT,
    ext_source_1        DECIMAL(10,8),              -- External credit score 1
    ext_source_2        DECIMAL(10,8),              -- External credit score 2
    ext_source_3        DECIMAL(10,8),              -- External credit score 3
    created_at          TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- 2. CREDIT CARD FRAUD TRANSACTIONS TABLE
-- Source: Kaggle - Credit Card Fraud Detection (ULB)
-- ============================================================
CREATE TABLE IF NOT EXISTS credit_card_transactions (
    transaction_id  SERIAL PRIMARY KEY,
    time_seconds    DECIMAL(15,5),                  -- Seconds since first transaction
    v1              DECIMAL(15,8),                  -- PCA Feature 1
    v2              DECIMAL(15,8),
    v3              DECIMAL(15,8),
    v4              DECIMAL(15,8),
    v5              DECIMAL(15,8),
    v6              DECIMAL(15,8),
    v7              DECIMAL(15,8),
    v8              DECIMAL(15,8),
    v9              DECIMAL(15,8),
    v10             DECIMAL(15,8),
    v11             DECIMAL(15,8),
    v12             DECIMAL(15,8),
    v13             DECIMAL(15,8),
    v14             DECIMAL(15,8),
    v15             DECIMAL(15,8),
    v16             DECIMAL(15,8),
    v17             DECIMAL(15,8),
    v18             DECIMAL(15,8),
    v19             DECIMAL(15,8),
    v20             DECIMAL(15,8),
    v21             DECIMAL(15,8),
    v22             DECIMAL(15,8),
    v23             DECIMAL(15,8),
    v24             DECIMAL(15,8),
    v25             DECIMAL(15,8),
    v26             DECIMAL(15,8),
    v27             DECIMAL(15,8),
    v28             DECIMAL(15,8),
    amount          DECIMAL(12,2),                  -- Transaction amount
    is_fraud        SMALLINT NOT NULL               -- 1=Fraud, 0=Legitimate
);

CREATE INDEX idx_fraud ON credit_card_transactions(is_fraud);
CREATE INDEX idx_amount ON credit_card_transactions(amount);

-- ============================================================
-- 3. BANK CUSTOMER CHURN TABLE
-- Source: Kaggle - Bank Customer Churn Prediction
-- ============================================================
CREATE TABLE IF NOT EXISTS bank_customers (
    row_number          SERIAL,
    customer_id         BIGINT PRIMARY KEY,
    surname             VARCHAR(100),
    credit_score        SMALLINT,
    geography           VARCHAR(30),                -- France, Germany, Spain
    gender              VARCHAR(10),
    age                 SMALLINT,
    tenure              SMALLINT,                   -- Years as customer
    balance             DECIMAL(15,2),
    num_of_products     SMALLINT,
    has_cr_card         SMALLINT,                   -- Has credit card? 0/1
    is_active_member    SMALLINT,
    estimated_salary    DECIMAL(15,2),
    exited              SMALLINT                    -- Churned? 1=Yes, 0=No
);

CREATE INDEX idx_churn_geo ON bank_customers(geography);
CREATE INDEX idx_churn_exited ON bank_customers(exited);

-- ============================================================
-- 4. FINANCIAL TRANSACTIONS (for RFM Segmentation)
-- Source: Kaggle - Financial Transactions Dataset Analytics
-- ============================================================
CREATE TABLE IF NOT EXISTS financial_transactions (
    transaction_id      VARCHAR(50) PRIMARY KEY,
    customer_id         VARCHAR(50),
    transaction_date    DATE,
    amount              DECIMAL(15,2),
    merchant_category   VARCHAR(100),
    merchant_name       VARCHAR(200),
    transaction_type    VARCHAR(30),                -- debit/credit
    channel             VARCHAR(30),                -- online/ATM/branch
    status              VARCHAR(20),                -- completed/failed/pending
    created_at          TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_trans_customer ON financial_transactions(customer_id);
CREATE INDEX idx_trans_date ON financial_transactions(transaction_date);
CREATE INDEX idx_trans_merchant ON financial_transactions(merchant_category);
