# ============================================================
# FILE: 04_Customer_Segmentation_RFM.py
# PROJECT: Finance & Banking Analytics Portfolio
# DESCRIPTION: RFM Customer Segmentation for Banking
# Source: Kaggle - Financial Transactions Dataset Analytics
# ============================================================

# %% [markdown]
# # 👥 Bank Customer Segmentation — RFM Analysis
# **Dataset:** Financial Transactions Dataset Analytics (Kaggle)
# **Goal:** Segment customers using RFM methodology and identify revenue-driving tiers

# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

plt.rcParams.update({'figure.figsize': (14, 7), 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlesize': 14,
                     'axes.titleweight': 'bold'})

SEGMENT_COLORS = {
    'Champions': '#16A34A',
    'Loyal Customers': '#2563EB',
    'Recent Customers': '#7C3AED',
    'Potential Loyalists': '#059669',
    'At Risk': '#D97706',
    'Hibernating': '#9CA3AF',
    'Lost': '#DC2626',
    'Need Attention': '#F97316'
}

# %% Load Data
print("📂 Loading dataset...")
# Download from: https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets
df = pd.read_csv('data/raw/transactions_data.csv')

# Convert date column
date_col = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()][0]
df[date_col] = pd.to_datetime(df[date_col])
print(f"✅ Shape: {df.shape}")
print(f"✅ Date Range: {df[date_col].min()} → {df[date_col].max()}")
print(f"✅ Unique Customers: {df['client_id'].nunique():,}")

ANALYSIS_DATE = df[date_col].max() + pd.Timedelta(days=1)

# %% ============================================================
# SECTION 1: RFM CALCULATION
# ============================================================

print("\n" + "="*60)
print("SECTION 1: RFM CALCULATION")
print("="*60)

rfm = df.groupby('client_id').agg(
    last_purchase=(date_col, 'max'),
    frequency=('id', 'count'),
    monetary=('amount', 'sum')
).reset_index()

rfm['recency'] = (ANALYSIS_DATE - rfm['last_purchase']).dt.days
rfm = rfm[rfm['monetary'] > 0]

# RFM Scoring (quintile-based, 1-5)
rfm['R_score'] = pd.qcut(rfm['recency'], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm['F_score'] = pd.qcut(rfm['frequency'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm['M_score'] = pd.qcut(rfm['monetary'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm['RFM_score'] = rfm['R_score'] + rfm['F_score'] + rfm['M_score']
rfm['RFM_code'] = rfm['R_score'].astype(str) + rfm['F_score'].astype(str) + rfm['M_score'].astype(str)

# Segment Assignment
def assign_segment(row):
    r, f, m = row['R_score'], row['F_score'], row['M_score']
    if r >= 4 and f >= 4 and m >= 4:    return 'Champions'
    elif r >= 3 and f >= 3:              return 'Loyal Customers'
    elif r >= 4 and f <= 2:              return 'Recent Customers'
    elif r >= 3 and f <= 3 and m >= 3:   return 'Potential Loyalists'
    elif r <= 2 and f >= 4:              return 'At Risk'
    elif r <= 2 and f >= 2 and m >= 2:   return 'Hibernating'
    elif r == 1 and f == 1:              return 'Lost'
    else:                                 return 'Need Attention'

rfm['Segment'] = rfm.apply(assign_segment, axis=1)

print(f"\n✅ RFM Table Created: {len(rfm):,} customers")
print(f"\n📊 RFM Summary:")
print(rfm[['recency', 'frequency', 'monetary', 'RFM_score']].describe().round(2))

# %% ============================================================
# SECTION 2: SEGMENT ANALYSIS
# ============================================================

print("\n" + "="*60)
print("SECTION 2: SEGMENT ANALYSIS")
print("="*60)

seg_summary = rfm.groupby('Segment').agg(
    customer_count=('client_id', 'count'),
    avg_recency=('recency', 'mean'),
    avg_frequency=('frequency', 'mean'),
    avg_monetary=('monetary', 'mean'),
    total_revenue=('monetary', 'sum')
).reset_index().sort_values('total_revenue', ascending=False)

seg_summary['pct_customers'] = seg_summary['customer_count'] / seg_summary['customer_count'].sum() * 100
seg_summary['pct_revenue'] = seg_summary['total_revenue'] / seg_summary['total_revenue'].sum() * 100

print("\n📊 Segment Summary:")
print(seg_summary.round(2).to_string(index=False))

# %% ============================================================
# SECTION 3: VISUALIZATIONS
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(20, 14))
fig.suptitle('RFM Customer Segmentation Analysis', fontsize=18, fontweight='bold')

colors = [SEGMENT_COLORS.get(seg, '#9CA3AF') for seg in seg_summary['Segment']]

# 3.1 Customer Count by Segment
axes[0,0].barh(seg_summary['Segment'], seg_summary['customer_count'], color=colors)
axes[0,0].set_title('Customer Count by Segment')
axes[0,0].set_xlabel('Number of Customers')
for i, val in enumerate(seg_summary['customer_count']):
    axes[0,0].text(val + 10, i, f'{val:,}', va='center')

# 3.2 Revenue by Segment
axes[0,1].barh(seg_summary['Segment'], seg_summary['total_revenue'] / 1e6, color=colors)
axes[0,1].set_title('Total Revenue by Segment ($M)')
axes[0,1].set_xlabel('Revenue ($M)')
for i, val in enumerate(seg_summary['total_revenue'] / 1e6):
    axes[0,1].text(val + 0.1, i, f'${val:.1f}M', va='center')

# 3.3 Avg Transaction Value by Segment
axes[0,2].barh(seg_summary['Segment'], seg_summary['avg_monetary'], color=colors)
axes[0,2].set_title('Avg Customer Value by Segment')
axes[0,2].set_xlabel('Average Monetary ($)')
for i, val in enumerate(seg_summary['avg_monetary']):
    axes[0,2].text(val + 10, i, f'${val:.0f}', va='center')

# 3.4 RFM Score Distribution
axes[1,0].hist(rfm['RFM_score'], bins=12, color='#2563EB', edgecolor='white')
axes[1,0].set_title('RFM Score Distribution')
axes[1,0].set_xlabel('Total RFM Score')
axes[1,0].set_ylabel('Number of Customers')

# 3.5 Recency vs Frequency Scatter (colored by segment)
sample = rfm.sample(min(3000, len(rfm)), random_state=42)
for seg, color in SEGMENT_COLORS.items():
    mask = sample['Segment'] == seg
    if mask.any():
        axes[1,1].scatter(sample[mask]['recency'], sample[mask]['frequency'],
                          alpha=0.5, c=color, label=seg, s=30)
axes[1,1].set_title('Recency vs Frequency by Segment')
axes[1,1].set_xlabel('Recency (days since last purchase)')
axes[1,1].set_ylabel('Frequency (number of transactions)')
axes[1,1].legend(fontsize=7, ncol=2)

# 3.6 Revenue & Customer Share (Pareto-style)
pie_data = seg_summary[['Segment', 'pct_revenue']].set_index('Segment')
pie_colors = [SEGMENT_COLORS.get(s, '#9CA3AF') for s in pie_data.index]
axes[1,2].pie(pie_data['pct_revenue'], labels=pie_data.index,
              colors=pie_colors, autopct='%1.1f%%',
              startangle=90, wedgeprops={'linewidth': 1.5, 'edgecolor': 'white'})
axes[1,2].set_title('Revenue Share by Segment')

plt.tight_layout()
plt.savefig('python/visualizations/12_rfm_segmentation.png', dpi=150, bbox_inches='tight')
plt.show()

# %% ============================================================
# SECTION 4: TREEMAP-STYLE SEGMENT VIEW
# ============================================================

fig, ax = plt.subplots(figsize=(16, 9))
fig.suptitle('Customer Segmentation — Revenue & Count Treemap', fontsize=16, fontweight='bold')

# Simple treemap using matplotlib patches
sorted_seg = seg_summary.sort_values('total_revenue', ascending=False)
max_rev = sorted_seg['total_revenue'].max()

x_positions = np.linspace(0, 1, len(sorted_seg) + 1)
for i, (_, row) in enumerate(sorted_seg.iterrows()):
    width = row['pct_revenue'] / 100
    height = row['pct_customers'] / 100 * 3
    color = SEGMENT_COLORS.get(row['Segment'], '#9CA3AF')
    rect = patches.FancyBboxPatch((x_positions[i], 0.2), width * 0.9, min(height, 0.7),
                                   boxstyle="round,pad=0.01",
                                   facecolor=color, alpha=0.85, edgecolor='white', linewidth=2)
    ax.add_patch(rect)
    cx = x_positions[i] + width * 0.45
    cy = 0.2 + min(height, 0.7) / 2
    ax.text(cx, cy + 0.05, row['Segment'], ha='center', va='center',
            fontsize=8, fontweight='bold', color='white', wrap=True)
    ax.text(cx, cy - 0.08, f"{row['pct_revenue']:.1f}% Rev\n{row['customer_count']:,} Customers",
            ha='center', va='center', fontsize=7, color='white', alpha=0.9)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
plt.tight_layout()
plt.savefig('python/visualizations/13_rfm_treemap.png', dpi=150, bbox_inches='tight')
plt.show()

# %% ============================================================
# SECTION 5: ACTION RECOMMENDATIONS
# ============================================================

print("\n" + "="*60)
print("🎯 SEGMENT ACTION RECOMMENDATIONS")
print("="*60)

recommendations = {
    'Champions': '🎁 Reward them. Ask for reviews, referrals. Launch loyalty program.',
    'Loyal Customers': '💎 Upsell premium products. Offer exclusive perks.',
    'Recent Customers': '📧 Onboard with welcome journey. Encourage first repeat purchase.',
    'Potential Loyalists': '🌟 Offer loyalty membership. Personalized recommendations.',
    'At Risk': '⚠️ Send win-back campaigns. Offer special discounts. Urgent retention.',
    'Hibernating': '😴 Re-engage with "We miss you" campaign. Share new features.',
    'Lost': '💀 Low ROI. Try one last promotion or accept as churned.',
    'Need Attention': '📊 Increase transaction frequency. Product education campaigns.'
}

for seg, rec in recommendations.items():
    if seg in rfm['Segment'].values:
        count = (rfm['Segment'] == seg).sum()
        print(f"\n  {seg} ({count:,} customers)")
        print(f"  → {rec}")

# Save segmented data
rfm.to_csv('data/processed/rfm_segments.csv', index=False)
print(f"\n✅ RFM segments saved to data/processed/rfm_segments.csv")
print("\n✅ Customer Segmentation Complete!")
