# ============================================================
# FILE: 01_EDA_Loan_Default.py
# PROJECT: Finance & Banking Analytics Portfolio
# DESCRIPTION: Exploratory Data Analysis — Credit Risk / Loan Default
# Source: Kaggle - Home Credit Default Risk
# ============================================================

# %% [markdown]
# # 🏦 Credit Risk & Loan Default Analysis
# **Dataset:** Home Credit Default Risk (Kaggle)
# **Goal:** Understand key drivers of loan default and build risk insights

# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# Plotting style
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 14,
    'axes.titleweight': 'bold'
})
PALETTE = ['#2563EB', '#DC2626', '#16A34A', '#D97706', '#7C3AED']
sns.set_palette(PALETTE)

# %% Load Data
print("📂 Loading dataset...")
# Download from: https://www.kaggle.com/competitions/home-credit-default-risk/data
df = pd.read_csv('data/raw/application_train.csv')
print(f"✅ Shape: {df.shape}")
print(f"✅ Columns: {df.columns.tolist()[:10]}...")

# %% ============================================================
# SECTION 1: DATA OVERVIEW
# ============================================================

print("\n" + "="*60)
print("SECTION 1: DATA OVERVIEW")
print("="*60)

# Basic Info
print(f"\n📊 Dataset Info:")
print(f"  Total Applications : {len(df):,}")
print(f"  Total Features     : {df.shape[1]}")
print(f"  Default Rate       : {df['TARGET'].mean()*100:.2f}%")
print(f"  Missing Values     : {df.isnull().sum().sum():,} ({df.isnull().mean().mean()*100:.1f}% overall)")

# Class Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Loan Application Overview', fontsize=16, fontweight='bold', y=1.02)

# Target Distribution
target_counts = df['TARGET'].value_counts()
axes[0].bar(['No Default (0)', 'Default (1)'], target_counts.values,
            color=['#2563EB', '#DC2626'], edgecolor='white', linewidth=2)
axes[0].set_title('Default Rate Distribution')
axes[0].set_ylabel('Number of Applications')
for bar, val in zip(axes[0].patches, target_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
                f'{val:,}\n({val/len(df)*100:.1f}%)', ha='center', fontweight='bold')

# Income Distribution by Target
df['AMT_INCOME_TOTAL_CLIPPED'] = df['AMT_INCOME_TOTAL'].clip(upper=500000)
df.groupby('TARGET')['AMT_INCOME_TOTAL_CLIPPED'].plot(
    kind='kde', ax=axes[1], linewidth=2.5,
    label=['No Default', 'Default'], color=PALETTE[:2])
axes[1].set_title('Income Distribution by Default Status')
axes[1].set_xlabel('Annual Income (USD)')
axes[1].legend()

plt.tight_layout()
plt.savefig('python/visualizations/01_overview.png', dpi=150, bbox_inches='tight')
plt.show()

# %% ============================================================
# SECTION 2: DEMOGRAPHIC ANALYSIS
# ============================================================

print("\n" + "="*60)
print("SECTION 2: DEMOGRAPHIC ANALYSIS")
print("="*60)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Default Rate by Demographics', fontsize=16, fontweight='bold')

# 2.1 Default by Gender
gender_default = df[df['CODE_GENDER'].isin(['M','F'])].groupby('CODE_GENDER')['TARGET'].agg(['mean','count']).reset_index()
gender_default['mean'] *= 100
bars = axes[0,0].bar(gender_default['CODE_GENDER'], gender_default['mean'],
                      color=['#2563EB', '#DC2626'], width=0.5)
axes[0,0].set_title('Default Rate by Gender')
axes[0,0].set_ylabel('Default Rate (%)')
for bar, val in zip(bars, gender_default['mean']):
    axes[0,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'{val:.1f}%', ha='center', fontweight='bold')

# 2.2 Default by Education
edu_default = df.groupby('NAME_EDUCATION_TYPE')['TARGET'].mean() * 100
edu_default = edu_default.sort_values(ascending=True)
axes[0,1].barh(edu_default.index, edu_default.values, color='#2563EB')
axes[0,1].set_title('Default Rate by Education')
axes[0,1].set_xlabel('Default Rate (%)')
for i, val in enumerate(edu_default.values):
    axes[0,1].text(val + 0.1, i, f'{val:.1f}%', va='center')

# 2.3 Age Distribution
df['AGE_YEARS'] = abs(df['DAYS_BIRTH']) / 365
age_bins = pd.cut(df['AGE_YEARS'], bins=[18, 25, 35, 45, 55, 100],
                  labels=['18-25', '26-35', '36-45', '46-55', '56+'])
age_default = df.groupby(age_bins)['TARGET'].mean() * 100
axes[1,0].bar(age_default.index, age_default.values, color=PALETTE)
axes[1,0].set_title('Default Rate by Age Group')
axes[1,0].set_ylabel('Default Rate (%)')
axes[1,0].set_xlabel('Age Group')
for i, val in enumerate(age_default.values):
    axes[1,0].text(i, val + 0.1, f'{val:.1f}%', ha='center')

# 2.4 Default by Income Type
income_default = df.groupby('NAME_INCOME_TYPE')['TARGET'].mean() * 100
income_default = income_default.sort_values(ascending=False)
axes[1,1].bar(range(len(income_default)), income_default.values, color=PALETTE * 2)
axes[1,1].set_xticks(range(len(income_default)))
axes[1,1].set_xticklabels(income_default.index, rotation=30, ha='right')
axes[1,1].set_title('Default Rate by Income Type')
axes[1,1].set_ylabel('Default Rate (%)')

plt.tight_layout()
plt.savefig('python/visualizations/02_demographics.png', dpi=150, bbox_inches='tight')
plt.show()

# %% ============================================================
# SECTION 3: CREDIT SCORE & FINANCIAL FEATURES
# ============================================================

print("\n" + "="*60)
print("SECTION 3: CREDIT SCORE & FINANCIAL FEATURES")
print("="*60)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Credit Score & Financial Risk Indicators', fontsize=16, fontweight='bold')

# External Credit Scores
for i, col in enumerate(['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']):
    df_clean = df[[col, 'TARGET']].dropna()
    for target, label, color in [(0, 'No Default', '#2563EB'), (1, 'Default', '#DC2626')]:
        axes[i].hist(df_clean[df_clean['TARGET']==target][col],
                    bins=50, alpha=0.6, density=True, label=label, color=color)
    axes[i].set_title(f'{col}\n(Credit Score Distribution)')
    axes[i].set_xlabel('Score')
    axes[i].legend()

plt.tight_layout()
plt.savefig('python/visualizations/03_credit_scores.png', dpi=150, bbox_inches='tight')
plt.show()

# Key Statistics
print("\n📊 External Credit Score Statistics:")
for col in ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']:
    stats_by_target = df.groupby('TARGET')[col].agg(['mean','median']).round(3)
    print(f"\n{col}:")
    print(stats_by_target)

# %% ============================================================
# SECTION 4: LOAN-TO-INCOME RATIO ANALYSIS
# ============================================================

print("\n" + "="*60)
print("SECTION 4: LOAN-TO-INCOME ANALYSIS")
print("="*60)

df['LTI_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
df['LTI_BUCKET'] = pd.cut(df['LTI_RATIO'],
    bins=[0, 0.5, 1.0, 2.0, 5.0, 100],
    labels=['< 0.5x', '0.5-1x', '1-2x', '2-5x', '> 5x'])

lti_analysis = df.groupby('LTI_BUCKET').agg(
    count=('TARGET', 'count'),
    default_rate=('TARGET', 'mean'),
    avg_income=('AMT_INCOME_TOTAL', 'mean'),
    avg_credit=('AMT_CREDIT', 'mean')
).reset_index()
lti_analysis['default_rate'] *= 100

fig, ax1 = plt.subplots(figsize=(12, 6))
fig.suptitle('Loan-to-Income Ratio vs Default Rate', fontsize=16, fontweight='bold')

ax2 = ax1.twinx()
bars = ax1.bar(lti_analysis['LTI_BUCKET'].astype(str), lti_analysis['count'],
               color='#93C5FD', alpha=0.7, label='# Applications')
ax2.plot(lti_analysis['LTI_BUCKET'].astype(str), lti_analysis['default_rate'],
         'o-', color='#DC2626', linewidth=2.5, markersize=8, label='Default Rate %')

ax1.set_xlabel('Loan-to-Income Ratio')
ax1.set_ylabel('Number of Applications', color='#2563EB')
ax2.set_ylabel('Default Rate (%)', color='#DC2626')
ax1.set_title('')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

plt.tight_layout()
plt.savefig('python/visualizations/04_lti_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n📊 LTI Ratio Analysis:")
print(lti_analysis.to_string(index=False))

# %% ============================================================
# SECTION 5: CORRELATION HEATMAP
# ============================================================

print("\n" + "="*60)
print("SECTION 5: CORRELATION ANALYSIS")
print("="*60)

key_features = [
    'TARGET', 'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
    'AMT_CREDIT', 'AMT_INCOME_TOTAL', 'AMT_ANNUITY',
    'DAYS_BIRTH', 'DAYS_EMPLOYED', 'CNT_CHILDREN'
]
corr_data = df[key_features].dropna()
corr_matrix = corr_data.corr()

plt.figure(figsize=(12, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap='RdBu_r', center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.5,
            annot_kws={'size': 9})
plt.title('Feature Correlation Heatmap\n(Key Risk Features)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('python/visualizations/05_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

# Correlations with TARGET
target_corr = corr_matrix['TARGET'].drop('TARGET').sort_values()
print("\n📊 Feature Correlations with Default (TARGET):")
print(target_corr.to_string())

# %% ============================================================
# SECTION 6: KEY INSIGHTS SUMMARY
# ============================================================

print("\n" + "="*60)
print("🔑 KEY INSIGHTS SUMMARY")
print("="*60)

insights = {
    "Overall Default Rate": f"{df['TARGET'].mean()*100:.2f}%",
    "Gender (Male) Default Rate": f"{df[df['CODE_GENDER']=='M']['TARGET'].mean()*100:.2f}%",
    "Gender (Female) Default Rate": f"{df[df['CODE_GENDER']=='F']['TARGET'].mean()*100:.2f}%",
    "High LTI (>2x) Default Rate": f"{df[df['LTI_RATIO']>2]['TARGET'].mean()*100:.2f}%",
    "Low Credit Score (<0.3) Default Rate": f"{df[df['EXT_SOURCE_2']<0.3]['TARGET'].mean()*100:.2f}%",
    "High Credit Score (>0.7) Default Rate": f"{df[df['EXT_SOURCE_2']>0.7]['TARGET'].mean()*100:.2f}%"
}

for k, v in insights.items():
    print(f"  ✅ {k}: {v}")

print("\n✅ Analysis Complete! Charts saved to python/visualizations/")
