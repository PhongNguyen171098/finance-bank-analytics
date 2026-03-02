# ============================================================
# FILE: 03_Churn_Prediction.py
# PROJECT: Finance & Banking Analytics Portfolio
# DESCRIPTION: Bank Customer Churn Prediction — ML + EDA
# Source: Kaggle - Bank Customer Churn Prediction
# ============================================================

# %% [markdown]
# # 🏦 Bank Customer Churn Prediction
# **Dataset:** Bank Customer Churn Prediction (Kaggle)
# **Goal:** Identify customers likely to churn and surface actionable retention insights

# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings

warnings.filterwarnings('ignore')

COLORS = {'Exited': '#DC2626', 'Stayed': '#2563EB'}
plt.rcParams.update({'figure.figsize': (12, 6), 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlesize': 14,
                     'axes.titleweight': 'bold'})

# %% Load Data
print("📂 Loading dataset...")
# Download from: https://www.kaggle.com/datasets/shubhammeshram579/bank-customer-churn-prediction
df = pd.read_csv('data/raw/Churn_Modelling.csv')
df = df.drop(columns=['RowNumber', 'CustomerId', 'Surname'])
print(f"✅ Shape: {df.shape}")
print(f"✅ Churn Rate: {df['Exited'].mean()*100:.2f}%")

# %% ============================================================
# SECTION 1: COMPREHENSIVE EDA
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Bank Customer Churn — Exploratory Analysis', fontsize=18, fontweight='bold')

# 1.1 Churn Distribution
churn_counts = df['Exited'].value_counts()
axes[0,0].pie(churn_counts.values,
              labels=['Retained', 'Churned'],
              colors=['#2563EB', '#DC2626'],
              autopct='%1.1f%%',
              startangle=90,
              wedgeprops={'linewidth': 2, 'edgecolor': 'white'})
axes[0,0].set_title('Overall Churn Rate')

# 1.2 Churn by Geography
geo_churn = df.groupby('Geography')['Exited'].mean() * 100
geo_churn.sort_values(ascending=False, inplace=True)
bars = axes[0,1].bar(geo_churn.index, geo_churn.values,
                     color=['#DC2626', '#D97706', '#2563EB'])
axes[0,1].set_title('Churn Rate by Country')
axes[0,1].set_ylabel('Churn Rate (%)')
for bar, val in zip(bars, geo_churn.values):
    axes[0,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                   f'{val:.1f}%', ha='center', fontweight='bold')

# 1.3 Age Distribution
for exited, label, color in [(0, 'Stayed', '#2563EB'), (1, 'Exited', '#DC2626')]:
    axes[0,2].hist(df[df['Exited']==exited]['Age'], bins=40, alpha=0.6,
                   label=label, color=color, density=True)
axes[0,2].set_title('Age Distribution by Churn Status')
axes[0,2].set_xlabel('Age')
axes[0,2].legend()

# 1.4 Balance vs Churn
for exited, label, color in [(0, 'Stayed', '#2563EB'), (1, 'Exited', '#DC2626')]:
    axes[1,0].hist(df[df['Exited']==exited]['Balance'], bins=50, alpha=0.6,
                   label=label, color=color, density=True)
axes[1,0].set_title('Account Balance vs Churn')
axes[1,0].set_xlabel('Balance ($)')
axes[1,0].legend()

# 1.5 Churn by Number of Products
prod_churn = df.groupby('NumOfProducts')['Exited'].agg(['mean', 'count'])
prod_churn['mean'] *= 100
color_by_product = ['#16A34A', '#D97706', '#DC2626', '#7C3AED']
bars2 = axes[1,1].bar(prod_churn.index, prod_churn['mean'],
                      color=color_by_product[:len(prod_churn)])
axes[1,1].set_title('Churn Rate by Number of Products')
axes[1,1].set_xlabel('Number of Products')
axes[1,1].set_ylabel('Churn Rate (%)')
for bar, val in zip(bars2, prod_churn['mean']):
    axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f'{val:.1f}%', ha='center', fontweight='bold')

# 1.6 Active Member vs Churn
activity_churn = df.groupby('IsActiveMember')['Exited'].mean() * 100
axes[1,2].bar(['Inactive', 'Active'], activity_churn.values, color=['#DC2626', '#16A34A'])
axes[1,2].set_title('Churn Rate: Active vs Inactive')
axes[1,2].set_ylabel('Churn Rate (%)')
for i, val in enumerate(activity_churn.values):
    axes[1,2].text(i, val + 0.3, f'{val:.1f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('python/visualizations/10_churn_eda.png', dpi=150, bbox_inches='tight')
plt.show()

# %% ============================================================
# SECTION 2: FEATURE ENGINEERING
# ============================================================

print("\n" + "="*60)
print("SECTION 2: FEATURE ENGINEERING")
print("="*60)

df_model = df.copy()

# Encode categorical variables
le_geo = LabelEncoder()
le_gender = LabelEncoder()
df_model['Geography_enc'] = le_geo.fit_transform(df_model['Geography'])
df_model['Gender_enc'] = le_gender.fit_transform(df_model['Gender'])

# New features
df_model['Balance_to_Salary'] = df_model['Balance'] / (df_model['EstimatedSalary'] + 1)
df_model['Products_per_Tenure'] = df_model['NumOfProducts'] / (df_model['Tenure'] + 1)
df_model['Age_Group'] = pd.cut(df_model['Age'],
    bins=[17, 29, 39, 49, 59, 100],
    labels=[1, 2, 3, 4, 5]).astype(int)

feature_cols = [
    'CreditScore', 'Geography_enc', 'Gender_enc', 'Age', 'Tenure',
    'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember',
    'EstimatedSalary', 'Balance_to_Salary', 'Products_per_Tenure', 'Age_Group'
]

X = df_model[feature_cols]
y = df_model['Exited']

print(f"✅ Features created: {X.shape[1]}")
print(f"✅ Churn Rate: {y.mean()*100:.2f}%")

# %% ============================================================
# SECTION 3: MODEL TRAINING
# ============================================================

print("\n" + "="*60)
print("SECTION 3: MODEL TRAINING")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced',
                                             random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                                      max_depth=5, random_state=42)
}

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'auc': roc_auc_score(y_test, y_prob),
        'report': classification_report(y_test, y_pred)
    }
    print(f"  ✅ {name}: AUC-ROC = {results[name]['auc']:.4f}")

# %% ============================================================
# SECTION 4: VISUALIZATION — RESULTS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Churn Prediction — Model Performance', fontsize=16, fontweight='bold')

# ROC Curves
colors = ['#2563EB', '#DC2626', '#16A34A']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    axes[0].plot(fpr, tpr, lw=2.5, color=color,
                label=f"{name} (AUC={res['auc']:.3f})")
axes[0].plot([0,1],[0,1],'k--', alpha=0.5)
axes[0].set_title('ROC Curves')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].legend(fontsize=9)

# Feature Importance (Random Forest)
rf = results['Random Forest']['model']
feat_imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)
feat_imp.tail(12).plot(kind='barh', ax=axes[1], color='#2563EB')
axes[1].set_title('Feature Importances\n(Random Forest)')
axes[1].set_xlabel('Importance')

# Confusion Matrix
best = max(results.items(), key=lambda x: x[1]['auc'])
cm = confusion_matrix(y_test, best[1]['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', ax=axes[2], cmap='Blues',
            cbar=False,
            xticklabels=['Predicted Stay', 'Predicted Churn'],
            yticklabels=['Actual Stay', 'Actual Churn'],
            annot_kws={'size': 13})
axes[2].set_title(f'Confusion Matrix\n({best[0]})')

plt.tight_layout()
plt.savefig('python/visualizations/11_churn_model.png', dpi=150, bbox_inches='tight')
plt.show()

# %% ============================================================
# SECTION 5: CHURN RISK SCORING (Business Output)
# ============================================================

print("\n" + "="*60)
print("SECTION 5: CHURN RISK SCORING")
print("="*60)

best_model = results['Random Forest']['model']
churn_proba = best_model.predict_proba(X_test_scaled)[:, 1]

risk_df = X_test.copy().reset_index(drop=True)
risk_df['churn_probability'] = churn_proba
risk_df['risk_segment'] = pd.cut(churn_proba,
    bins=[0, 0.3, 0.6, 0.8, 1.0],
    labels=['🟢 Low Risk', '🟡 Medium Risk', '🟠 High Risk', '🔴 Critical Risk'])
risk_df['actual_churn'] = y_test.reset_index(drop=True)

segment_summary = risk_df.groupby('risk_segment').agg(
    count=('churn_probability', 'count'),
    avg_probability=('churn_probability', 'mean'),
    actual_churn_rate=('actual_churn', 'mean')
).round(3)
segment_summary['actual_churn_rate'] *= 100

print("\n📊 Churn Risk Segment Summary:")
print(segment_summary.to_string())

# Save high-risk customers
high_risk = risk_df[risk_df['risk_segment'].isin(['🟠 High Risk', '🔴 Critical Risk'])].copy()
high_risk = high_risk.sort_values('churn_probability', ascending=False)
high_risk.to_csv('data/processed/high_risk_customers.csv', index=False)
print(f"\n✅ {len(high_risk):,} high-risk customers saved to data/processed/high_risk_customers.csv")

# Model Report
for name, res in results.items():
    print(f"\n📊 {name}:")
    print(res['report'])

print("\n✅ Churn Prediction Complete!")
