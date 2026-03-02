# 🏦 Finance & Banking Analytics Portfolio

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![SQL](https://img.shields.io/badge/SQL-PostgreSQL-336791?style=for-the-badge&logo=postgresql)
![Pandas](https://img.shields.io/badge/Pandas-1.5%2B-150458?style=for-the-badge&logo=pandas)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12%2B-4C72B0?style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn)

**End-to-end data analytics project covering fraud detection, credit risk, customer segmentation & churn prediction in the banking domain.**

[📊 View Analysis](#-project-overview) • [📁 Dataset Sources](#-dataset-sources) • [🚀 Quick Start](#-quick-start) • [📈 Key Insights](#-key-insights)

</div>

---

## 📋 Project Overview

This portfolio project demonstrates professional data analysis skills applied to the **Finance & Banking** sector, covering:

| Module | Topic | Tools Used |
|--------|-------|-----------|
| 01 | Credit Risk & Loan Default Analysis | SQL + Python |
| 02 | Fraud Detection (Credit Card) | Python + ML |
| 03 | Customer Segmentation (RFM) | SQL + Python |
| 04 | Bank Customer Churn Prediction | Python + ML |
| 05 | Exploratory Data Analysis (EDA) | Python + Visualization |

---

## 📁 Dataset Sources

> **All datasets are publicly available and free to download.**

### 1. 🏷️ Loan Default / Credit Risk Dataset
- **Source:** Kaggle — [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
- **Alternative:** [Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **File:** `application_train.csv`, `application_test.csv`
- **Size:** ~300k rows | 122 features
- **Description:** Historical loan application data with repayment behavior, used for credit scoring models.

### 2. 💳 Credit Card Fraud Detection Dataset
- **Source:** Kaggle — [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **File:** `creditcard.csv`
- **Size:** ~284k transactions
- **Description:** Real anonymized credit card transactions labeled as fraudulent or genuine (PCA-transformed features).

### 3. 🏦 Bank Customer Churn Dataset
- **Source:** Kaggle — [Bank Customer Churn Prediction](https://www.kaggle.com/datasets/shubhammeshram579/bank-customer-churn-prediction)
- **File:** `Churn_Modelling.csv`
- **Size:** 10,000 rows | 14 features
- **Description:** Customer demographics, account info, and churn status across 3 countries.

### 4. 📊 Financial Transactions Dataset
- **Source:** Kaggle — [Financial Transactions Dataset Analytics](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets)
- **File:** `transactions_data.csv`
- **Size:** ~1M+ transactions
- **Description:** Customer spending behavior across merchants for RFM segmentation analysis.

### 5. 📈 Banking Stock Market Data (Optional)
- **Source:** Yahoo Finance API (via `yfinance` library — no account needed)
- **Tickers:** JPM, BAC, WFC, GS, C (Major US banks)
- **Description:** Historical OHLCV stock data for banking sector performance analysis.

---

## 📂 Project Structure

```
finance-bank-analytics/
│
├── 📁 data/
│   ├── raw/                    # Original downloaded datasets
│   └── processed/              # Cleaned & transformed data
│
├── 📁 sql/
│   ├── schema/
│   │   └── 01_create_tables.sql
│   ├── queries/
│   │   ├── 02_loan_analysis.sql
│   │   ├── 03_fraud_analysis.sql
│   │   ├── 04_customer_segmentation.sql
│   │   └── 05_churn_analysis.sql
│   └── views/
│       └── 06_business_views.sql
│
├── 📁 python/
│   ├── notebooks/
│   │   ├── 01_EDA_Loan_Default.ipynb
│   │   ├── 02_Fraud_Detection.ipynb
│   │   ├── 03_Customer_Segmentation_RFM.ipynb
│   │   └── 04_Churn_Prediction.ipynb
│   └── scripts/
│       ├── data_preprocessing.py
│       ├── feature_engineering.py
│       └── model_evaluation.py
│
├── 📁 reports/
│   └── Finance_Analytics_Report.pdf
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/PhongNguyen171098/finance-bank-analytics.git
cd finance-bank-analytics
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Datasets

**Option A — Kaggle CLI (recommended):**
```bash
pip install kaggle

# Bước 1: Tạo file kaggle.json với API token của bạn
# Vào https://www.kaggle.com/settings → API → Create New Token
# Sau đó đặt file kaggle.json vào đúng thư mục:

# Windows:
# Đặt file vào: C:\Users\<YourPC>\.kaggle\kaggle.json

# Mac/Linux:
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# Bước 2: Verify token hoạt động
kaggle datasets list --user phongnguye

# Bước 3: Download datasets
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/ --unzip
kaggle datasets download -d shubhammeshram579/bank-customer-churn-prediction -p data/raw/ --unzip
kaggle datasets download -d computingvictor/transactions-fraud-datasets -p data/raw/ --unzip
kaggle competitions download -c home-credit-default-risk -p data/raw/
```

**Option B — Manual:**  
Visit each Kaggle link above → Download → Place CSV files in `data/raw/`

### 4. Run SQL Analysis
```bash
# Import to PostgreSQL
psql -U postgres -f sql/schema/01_create_tables.sql
psql -U postgres -f sql/queries/02_loan_analysis.sql
```

### 5. Run Python Notebooks
```bash
jupyter notebook python/notebooks/
```

---

## 📈 Key Insights

### 💡 Credit Risk
- Customers with **external source score < 0.3** have **3.5x higher default probability**
- **Loan-to-income ratio > 40%** is the strongest predictor of default

### 💡 Fraud Detection
- Only **0.17%** of transactions are fraudulent — severe class imbalance requiring SMOTE
- **Amount and Time** features show clear fraud behavioral patterns
- XGBoost with SMOTE achieves **AUC-ROC: 0.98**, Precision: 0.94

### 💡 Customer Segmentation (RFM)
- **Champions** (18% of customers) drive **42% of total revenue**
- **At-Risk** segment: customers who were frequent buyers but haven't transacted in 60+ days

### 💡 Churn Prediction
- **German customers** churn at **32%** — 2x higher than France/Spain
- **Age 45–60** + **low activity score** = highest churn risk group
- Random Forest achieves **F1: 0.87** on test set

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Database | PostgreSQL, SQLite |
| Language | Python 3.10+ |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Imbalanced Data | Imbalanced-learn (SMOTE) |
| Notebook | Jupyter Lab |
| Version Control | Git + GitHub |

---

## 📊 Visualizations Preview

> Charts and dashboards are available in `python/notebooks/` and `reports/`

- Correlation heatmaps for loan features
- ROC-AUC curves for fraud detection models
- RFM customer segmentation scatter plots
- Churn probability distribution by country & age

---

## 👤 Author

**Phong Nguyen**  
Data Analyst | Data Governance & Financial Analytics Specialist  
📧 phongnguyen.n321@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/phong-nguyễn-988b54215/) | [GitHub](https://github.com/PhongNguyen171098) | [Kaggle](https://www.kaggle.com/phongnguye)

---

## 📜 License

This project is licensed under the MIT License. Datasets are subject to their respective Kaggle licenses.

---

<div align="center">
⭐ If you find this project useful, please give it a star!
</div>
