# ============================================================
# FILE: 02_Fraud_Detection.py
# PROJECT: Finance & Banking Analytics Portfolio
# DESCRIPTION: Credit Card Fraud Detection — ML Pipeline
# Source: Kaggle - Credit Card Fraud Detection (ULB)
# ============================================================

# %% [markdown]
# # 💳 Credit Card Fraud Detection
# **Dataset:** Credit Card Fraud Detection — ULB (Kaggle)
# **Goal:** Build ML model to detect fraudulent transactions with high precision

# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.pipeline import Pipeline
# imblearn optional: pip install imbalanced-learn
# Fallback: using class_weight='balanced' (same effect for most cases)
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    USE_SMOTE = True
except ImportError:
    USE_SMOTE = False
    print("  ⚠️  imbalanced-learn not installed. Using class_weight='balanced' instead.")
    print("     To install: pip install imbalanced-learn")
import warnings

warnings.filterwarnings('ignore')

PALETTE = ['#2563EB', '#DC2626', '#16A34A', '#D97706', '#7C3AED']
plt.rcParams.update({'figure.figsize': (12, 6), 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlesize': 14,
                     'axes.titleweight': 'bold'})

# %% Load Data
print("📂 Loading dataset...")
# Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
df = pd.read_csv('data/raw/creditcard.csv')
print(f"✅ Shape: {df.shape}")
print(f"✅ Fraud Rate: {df['Class'].mean()*100:.4f}%")
print(f"✅ Fraud Count: {df['Class'].sum():,} / {len(df):,} transactions")

# %% ============================================================
# SECTION 1: EDA — CLASS IMBALANCE & DISTRIBUTIONS
# ============================================================

print("\n" + "="*60)
print("SECTION 1: FRAUD EDA")
print("="*60)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Credit Card Fraud — Data Overview', fontsize=16, fontweight='bold')

# Class Distribution
class_counts = df['Class'].value_counts()
wedge_props = {'linewidth': 3, 'edgecolor': 'white'}
axes[0].pie(class_counts.values,
            labels=['Legitimate', 'Fraudulent'],
            colors=['#2563EB', '#DC2626'],
            autopct='%1.3f%%',
            startangle=90,
            wedgeprops=wedge_props)
axes[0].set_title('Transaction Class Distribution')

# Amount Distribution: Fraud vs Legit
for cls, label, color in [(0, 'Legitimate', '#2563EB'), (1, 'Fraud', '#DC2626')]:
    subset = df[df['Class'] == cls]['Amount'].clip(upper=2000)
    axes[1].hist(subset, bins=100, alpha=0.7, label=label, color=color, density=True)
axes[1].set_title('Transaction Amount Distribution')
axes[1].set_xlabel('Amount ($)')
axes[1].legend()

# Time Patterns
df['Hour'] = (df['Time'] % 86400 / 3600).astype(int)
fraud_by_hour = df.groupby(['Hour', 'Class'])['Class'].count().unstack(fill_value=0)
fraud_by_hour.columns = ['Legitimate', 'Fraud']
fraud_rate_by_hour = (fraud_by_hour['Fraud'] / fraud_by_hour.sum(axis=1) * 100)
axes[2].plot(fraud_rate_by_hour.index, fraud_rate_by_hour.values,
             color='#DC2626', linewidth=2.5)
axes[2].fill_between(fraud_rate_by_hour.index, fraud_rate_by_hour.values, alpha=0.3, color='#DC2626')
axes[2].set_title('Fraud Rate by Hour of Day')
axes[2].set_xlabel('Hour of Day')
axes[2].set_ylabel('Fraud Rate (%)')

plt.tight_layout()
plt.savefig('python/visualizations/06_fraud_overview.png', dpi=150, bbox_inches='tight')
plt.show()

# Amount Statistics
print("\n📊 Amount Statistics by Class:")
print(df.groupby('Class')['Amount'].describe().round(2))

# %% ============================================================
# SECTION 2: FEATURE ANALYSIS
# ============================================================

print("\n" + "="*60)
print("SECTION 2: FEATURE ANALYSIS")
print("="*60)

# Most discriminating PCA features
feature_cols = [c for c in df.columns if c.startswith('V')]
correlations = df[feature_cols + ['Class']].corr()['Class'].drop('Class').abs().sort_values(ascending=False)
top_features = correlations.head(10).index.tolist()

print(f"\n🔝 Top 10 Most Discriminating Features:")
print(correlations.head(10).to_string())

# Visualize top features distribution
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
fig.suptitle('Top 10 PCA Features: Fraud vs Legitimate', fontsize=16, fontweight='bold')

for idx, (ax, feat) in enumerate(zip(axes.flatten(), top_features)):
    for cls, label, color in [(0, 'Legit', '#2563EB'), (1, 'Fraud', '#DC2626')]:
        data = df[df['Class'] == cls][feat].clip(-10, 10)
        ax.hist(data, bins=50, alpha=0.6, density=True, label=label, color=color)
    ax.set_title(f'{feat}', fontsize=10)
    ax.set_xlabel('')
    if idx == 0:
        ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('python/visualizations/07_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.show()

# %% ============================================================
# SECTION 3: ML MODEL PIPELINE
# ============================================================

print("\n" + "="*60)
print("SECTION 3: MODEL TRAINING")
print("="*60)

# Feature Engineering
df['Amount_Log'] = np.log1p(df['Amount'])
df['Hour'] = (df['Time'] % 86400 / 3600).astype(int)

feature_cols = [c for c in df.columns if c.startswith('V')] + ['Amount_Log', 'Hour']
X = df[feature_cols]
y = df['Class']

print(f"\n📊 Dataset Stats:")
print(f"  Features: {X.shape[1]}")
print(f"  Fraud: {y.sum():,} ({y.mean()*100:.4f}%)")
print(f"  Legitimate: {(y==0).sum():,}")

# Train/Test Split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train size: {len(X_train):,} | Test size: {len(X_test):,}")

# Models to evaluate
from sklearn.pipeline import Pipeline

if USE_SMOTE:
    models = {
        'Logistic Regression': ImbPipeline([
            ('smote', SMOTE(random_state=42, sampling_strategy=0.3)),
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(C=0.01, max_iter=1000, random_state=42))
        ]),
        'Random Forest': ImbPipeline([
            ('smote', SMOTE(random_state=42, sampling_strategy=0.3)),
            ('model', RandomForestClassifier(
                n_estimators=100, max_depth=10, min_samples_leaf=5,
                class_weight='balanced', random_state=42, n_jobs=-1
            ))
        ]),
        'Gradient Boosting': ImbPipeline([
            ('smote', SMOTE(random_state=42, sampling_strategy=0.3)),
            ('model', GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
            ))
        ])
    }
else:
    # Fallback: no SMOTE, use class_weight='balanced'
    scaler_pipe = StandardScaler()
    X_train = scaler_pipe.fit_transform(X_train)
    X_test = scaler_pipe.transform(X_test)
    models = {
        'Logistic Regression': Pipeline([
            ('model', LogisticRegression(class_weight='balanced', C=0.01, max_iter=1000, random_state=42))
        ]),
        'Random Forest': Pipeline([
            ('model', RandomForestClassifier(
                n_estimators=100, max_depth=10, min_samples_leaf=5,
                class_weight='balanced', random_state=42, n_jobs=-1
            ))
        ]),
        'Gradient Boosting': Pipeline([
            ('model', GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
            ))
        ])
    }

results = {}
print("\n🚀 Training models...")

for name, pipeline in models.items():
    print(f"\n  🔄 Training {name}...")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    results[name] = {
        'model': pipeline,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'auc_roc': roc_auc_score(y_test, y_prob),
        'avg_precision': average_precision_score(y_test, y_prob),
        'report': classification_report(y_test, y_pred, target_names=['Legit', 'Fraud'])
    }
    print(f"  ✅ AUC-ROC: {results[name]['auc_roc']:.4f}")
    print(f"  ✅ Avg Precision: {results[name]['avg_precision']:.4f}")

# %% ============================================================
# SECTION 4: MODEL EVALUATION VISUALIZATION
# ============================================================

print("\n" + "="*60)
print("SECTION 4: MODEL EVALUATION")
print("="*60)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Fraud Detection — Model Comparison', fontsize=16, fontweight='bold')

colors = ['#2563EB', '#DC2626', '#16A34A']

# ROC Curves
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    axes[0].plot(fpr, tpr, lw=2.5, color=color,
                label=f"{name} (AUC={res['auc_roc']:.3f})")
axes[0].plot([0,1], [0,1], 'k--', alpha=0.5)
axes[0].set_title('ROC Curves')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].legend(loc='lower right', fontsize=9)

# Precision-Recall Curves
for (name, res), color in zip(results.items(), colors):
    precision, recall, _ = precision_recall_curve(y_test, res['y_prob'])
    axes[1].plot(recall, precision, lw=2.5, color=color,
                label=f"{name} (AP={res['avg_precision']:.3f})")
axes[1].set_title('Precision-Recall Curves')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].legend(fontsize=9)

# Best Model Confusion Matrix
best_model_name = max(results.items(), key=lambda x: x[1]['auc_roc'])[0]
best_res = results[best_model_name]
cm = confusion_matrix(y_test, best_res['y_pred'])
sns.heatmap(cm, annot=True, fmt=',d', ax=axes[2],
            cmap='Blues', cbar=False,
            xticklabels=['Predicted Legit', 'Predicted Fraud'],
            yticklabels=['Actual Legit', 'Actual Fraud'],
            annot_kws={'size': 12})
axes[2].set_title(f'Confusion Matrix\n({best_model_name})')

plt.tight_layout()
plt.savefig('python/visualizations/08_model_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()

# Print Reports
for name, res in results.items():
    print(f"\n📊 {name} Classification Report:")
    print(res['report'])

# %% Feature Importance (Best Model)
if 'Random Forest' in results:
    rf_pipeline = results['Random Forest']['model']
    rf_model = rf_pipeline.named_steps['model']
    importances = pd.Series(rf_model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False).head(15)

    plt.figure(figsize=(12, 6))
    importances.plot(kind='bar', color='#2563EB')
    plt.title('Top 15 Feature Importances — Random Forest', fontsize=14, fontweight='bold')
    plt.ylabel('Importance Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('python/visualizations/09_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.show()

print("\n✅ Fraud Detection Analysis Complete!")
print(f"🏆 Best Model: {best_model_name} | AUC-ROC: {results[best_model_name]['auc_roc']:.4f}")
