"""
=============================================================
  LIVER DISEASE CLASSIFICATION using Polynomial-SHAP
  Based on: Ejiyi et al., Computers in Biology and Medicine (2024)
  
  STEP-BY-STEP PROJECT:
  1. Load & Explore Dataset
  2. Preprocessing (Label Encoding, Normalization, Imputation)
  3. Data Rebalancing with SMOTE
  4. Polynomial Features + SHAP (Poly-SHAP)
  5. Train ML Models (ET, LR, RF, AdaBoost, LGBM, SVM)
  6. Evaluate & Compare Results
  7. Visualizations (Confusion Matrix, ROC, SHAP plots)
=============================================================
"""

# ─────────────────────────────────────────
# STEP 0: Import Libraries
# ─────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, confusion_matrix,
                             roc_curve, auc)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import label_binarize

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                               AdaBoostClassifier)
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

from imblearn.over_sampling import SMOTE
import shap

print("=" * 60)
print("  LIVER DISEASE CLASSIFICATION - Polynomial-SHAP Method")
print("=" * 60)


# ─────────────────────────────────────────
# STEP 1: LOAD THE DATASET
# ─────────────────────────────────────────
print("\nSTEP 1: Loading Dataset")
print("-" * 40)

df = pd.read_csv("hcv_data.csv")

# Clean up column names: remove or rename problematic columns
df = df.drop('Unnamed: 0', axis=1, errors='ignore')
df.columns = df.columns.str.replace(':', '_', regex=False).str.replace(' ', '_', regex=False)

print(f"  Dataset Shape  : {df.shape}")
print(f"  Columns        : {list(df.columns)}")
print(f"\n  Class Distribution:")
print(df['Category'].value_counts().to_string())
print(f"\n  Missing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0].to_string())
print(f"\n  Dataset Preview:")
print(df.head(3).to_string())


# ─────────────────────────────────────────
# STEP 2: PREPROCESSING
# ─────────────────────────────────────────
print("\n\nSTEP 2: Preprocessing")
print("-" * 40)

df_proc = df.copy()

# 2a. Encode categorical: Sex (f=0, m=1)
le_sex = LabelEncoder()
df_proc['Sex'] = le_sex.fit_transform(df_proc['Sex'])
print("  [OK] Label Encoded 'Sex': f=0, m=1")

# 2b. Encode target: Category → 0,1,2,3
le_cat = LabelEncoder()
df_proc['Category'] = le_cat.fit_transform(df_proc['Category'])
class_names = le_cat.classes_
print(f"  [OK] Label Encoded 'Category': {dict(enumerate(class_names))}")

# 2c. Impute missing values with column mean (all columns)
from sklearn.impute import SimpleImputer
num_cols = df_proc.select_dtypes(include='number').columns
imputer = SimpleImputer(strategy='mean')
df_proc[num_cols] = imputer.fit_transform(df_proc[num_cols])
print('  [OK] All missing values imputed with column mean')

# 2d. Separate features & target
X = df_proc.drop('Category', axis=1)
y = df_proc['Category']
assert X.isnull().sum().sum() == 0, 'Still has NaN!'
print('  [OK] Verified: No missing values remain')

# 2e. Standard Scaling (zero mean, unit variance)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
print(f"  [OK] Standard Scaling applied to {X_scaled.shape[1]} features")


# ─────────────────────────────────────────
# STEP 3: DATA REBALANCING WITH SMOTE
# ─────────────────────────────────────────
print("\n\nSTEP 3: Data Rebalancing with SMOTE")
print("-" * 40)

print(f"  Before SMOTE class counts:")
for i, name in enumerate(class_names):
    print(f"    {name}: {(y == i).sum()}")

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

print(f"\n  After SMOTE class counts (each ~25%):")
for i, name in enumerate(class_names):
    count = (y_resampled == i).sum()
    pct = count / len(y_resampled) * 100
    print(f"    {name}: {count}  ({pct:.1f}%)")

print(f"\n  Total samples after SMOTE: {len(X_resampled)}")


# ─────────────────────────────────────────
# STEP 4: POLYNOMIAL-SHAP FEATURE ENGINEERING
# ─────────────────────────────────────────
print("\n\nSTEP 4: Polynomial-SHAP Feature Engineering")
print("-" * 40)

# 4a. Generate polynomial interaction features (degree=2, no bias)
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_poly = poly.fit_transform(X_resampled)
poly_feature_names = poly.get_feature_names_out(X.columns)

# Sanitize feature names: replace special characters for LightGBM compatibility
poly_feature_names = [name.replace(' ', '_').replace(':', '_').replace('*', 'x') for name in poly_feature_names]

print(f"  Original features  : {X_resampled.shape[1]}")
print(f"  After Polynomial   : {X_poly.shape[1]} features generated")

X_poly_df = pd.DataFrame(X_poly, columns=poly_feature_names)

# 4b. Train LGBM on polynomial features to compute SHAP values
print("\n  Training LGBM for SHAP value computation...")

# Train/val split for SHAP selection
X_tr, X_val, y_tr, y_val = train_test_split(
    X_poly_df, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled)

lgbm_shap = LGBMClassifier(
    boosting_type='gbdt', num_leaves=30, max_depth=7,
    learning_rate=0.5, n_estimators=800,
    min_split_gain=0.001, min_child_samples=5,
    subsample=0.8, colsample_bytree=0.75,
    random_state=42, verbose=-1
)
lgbm_shap.fit(X_tr, y_tr)

# 4c. Compute feature importance via SHAP (robust multiclass handling)
print("  Computing SHAP values (this may take a moment)...")
explainer = shap.TreeExplainer(lgbm_shap)
shap_vals_raw = explainer.shap_values(X_val)

# Handle different SHAP output shapes robustly
sv = np.array(shap_vals_raw)
if sv.ndim == 3 and sv.shape[0] == len(X_val):  # (n_samples, n_features, n_classes)
    mean_shap = np.abs(sv).mean(axis=(0, 2))
elif sv.ndim == 3:  # (n_classes, n_samples, n_features)
    mean_shap = np.abs(sv).mean(axis=(0, 1))
elif sv.ndim == 2:  # (n_samples, n_features)
    mean_shap = np.abs(sv).mean(axis=0)
else:
    # Fallback: use LGBM feature importances
    mean_shap = lgbm_shap.feature_importances_.astype(float)
assert mean_shap.shape == (X_val.shape[1],), f"SHAP shape mismatch: {mean_shap.shape} vs features {X_val.shape[1]}"

# 4d. Select features where SHAP contribution >= 1%
shap_pct = (mean_shap.flatten() / mean_shap.flatten().sum() * 100)
poly_feature_names_arr = np.array(list(poly_feature_names))
selected_mask = shap_pct >= 1.0
selected_features = list(poly_feature_names_arr[selected_mask])
print(f"\n  Features with SHAP >= 1% contribution:")
shap_selected = pd.DataFrame({
    'Feature': list(poly_feature_names_arr[selected_mask]),
    'SHAP_pct': list(shap_pct[selected_mask])
}).sort_values('SHAP_pct', ascending=False)
print(shap_selected.to_string(index=False))
print(f"\n  Selected {len(selected_features)} / {X_poly_df.shape[1]} features")

X_final = X_poly_df[selected_features]


# ─────────────────────────────────────────
# STEP 5: TRAIN/VAL/TEST SPLIT (60/20/20)
# ─────────────────────────────────────────
print("\n\nSTEP 5: Train / Validation / Test Split (60/20/20)")
print("-" * 40)

X_temp, X_test, y_temp, y_test = train_test_split(
    X_final, y_resampled, test_size=0.20, random_state=42, stratify=y_resampled)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

print(f"  Training   : {X_train.shape[0]} samples")
print(f"  Validation : {X_val.shape[0]} samples")
print(f"  Test       : {X_test.shape[0]} samples")
print(f"  Features   : {X_train.shape[1]}")


# ─────────────────────────────────────────
# STEP 6: DEFINE MODELS WITH HYPERPARAMETERS
# ─────────────────────────────────────────
print("\n\n🤖 STEP 6: Defining ML Models (Paper Hyperparameters)")
print("-" * 40)

models = {
    "Extra Trees (ET)": ExtraTreesClassifier(
        n_estimators=500, criterion='entropy', max_depth=20,
        min_samples_split=2, min_samples_leaf=4,
        max_features=None, max_leaf_nodes=20,
        min_impurity_decrease=0.001, bootstrap=True,
        random_state=42, n_jobs=-1
    ),
    "Logistic Regression (LR)": LogisticRegression(
        C=0.1, max_iter=1000, random_state=42
    ),
    "Random Forest (RF)": RandomForestClassifier(
        n_estimators=500, criterion='gini', max_depth=14,
        min_samples_split=2, min_samples_leaf=3,
        max_features='sqrt', max_leaf_nodes=20,
        min_impurity_decrease=0.001, bootstrap=True,
        random_state=42, n_jobs=-1
    ),
    "AdaBoost (Ada)": AdaBoostClassifier(
        n_estimators=300, learning_rate=0.75, random_state=42
    ),
    "LightGBM (LGBM)": LGBMClassifier(
        boosting_type='gbdt', num_leaves=30, max_depth=7,
        learning_rate=0.5, n_estimators=800,
        min_split_gain=0.001, min_child_samples=5,
        subsample=0.8, colsample_bytree=0.75,
        random_state=42, verbose=-1
    ),
    "SVM": SVC(
        kernel='linear', C=1.0, probability=True, random_state=42
    )
}

print(f"  Models defined: {list(models.keys())}")


# ─────────────────────────────────────────
# STEP 7: TRAIN & EVALUATE MODELS
# ─────────────────────────────────────────
print("\n\n📊 STEP 7: Training & Evaluating All Models")
print("-" * 40)

results = {}
trained_models = {}

for name, model in models.items():
    print(f"\n  🔄 Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100
    rec = recall_score(y_test, y_pred, average='weighted') * 100
    f1 = f1_score(y_test, y_pred, average='weighted') * 100
    mcc = matthews_corrcoef(y_test, y_pred) * 100

    results[name] = {
        'Accuracy': acc, 'Precision': prec,
        'Recall': rec, 'F1 Score': f1, 'MCC': mcc
    }
    trained_models[name] = model
    print(f"     Acc={acc:.2f}%  Prec={prec:.2f}%  Rec={rec:.2f}%  F1={f1:.2f}%  MCC={mcc:.2f}%")

results_df = pd.DataFrame(results).T.round(2)
print("\n\n📋 FINAL RESULTS TABLE:")
print("=" * 75)
print(results_df.to_string())
print("=" * 75)
print(f"\n  🏆 Best Model: {results_df['Accuracy'].idxmax()} "
      f"({results_df['Accuracy'].max():.2f}% accuracy)")


# ─────────────────────────────────────────
# STEP 8: VISUALIZATIONS
# ─────────────────────────────────────────
print("\n\n🎨 STEP 8: Generating Visualizations...")

plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})
colors = ['#2196F3','#4CAF50','#FF9800','#E91E63','#9C27B0','#00BCD4']

# ── FIG 1: Correlation Matrix ──────────────────────────
print("  Plotting correlation matrix...")
fig1, ax = plt.subplots(figsize=(12, 9))
corr_data = df_proc.drop('Category', axis=1)
corr = corr_data.corr()
mask = np.zeros_like(corr, dtype=bool)
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, square=True, ax=ax,
            linewidths=0.5, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 8})
ax.set_title('Correlation Matrix Heatmap - Liver Disease Features',
             fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('fig1_correlation_matrix.png', bbox_inches='tight')
plt.close()
print("  [OK] Saved: fig1_correlation_matrix.png")

# ── FIG 2: Class Distribution Before/After SMOTE ──────
print("  Plotting class distribution...")
fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
before_counts = [int((y == i).sum()) for i in range(len(class_names))]
after_counts  = [int((y_resampled == i).sum()) for i in range(len(class_names))]

axes[0].bar(class_names, before_counts, color=colors[:4], edgecolor='black', alpha=0.85)
axes[0].set_title('Before SMOTE\n(Imbalanced)', fontweight='bold')
axes[0].set_ylabel('Number of Samples')
for i, v in enumerate(before_counts):
    axes[0].text(i, v + 2, str(v), ha='center', fontweight='bold')

axes[1].bar(class_names, after_counts, color=colors[:4], edgecolor='black', alpha=0.85)
axes[1].set_title('After SMOTE\n(Balanced - each ~25%)', fontweight='bold')
axes[1].set_ylabel('Number of Samples')
for i, v in enumerate(after_counts):
    axes[1].text(i, v + 5, str(v), ha='center', fontweight='bold')

fig2.suptitle('Class Distribution: Before vs After SMOTE', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig2_smote_distribution.png', bbox_inches='tight')
plt.close()
print("  [OK] Saved: fig2_smote_distribution.png")

# ── FIG 3: SHAP Feature Importance ────────────────────
print("  Plotting SHAP importance...")
fig3, ax = plt.subplots(figsize=(11, 7))
top_n = min(20, len(shap_selected))
top_shap = shap_selected.head(top_n)
bars = ax.barh(range(top_n), top_shap['SHAP_pct'].values,
               color=colors[0], alpha=0.85, edgecolor='black')
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_shap['Feature'].values, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('SHAP Contribution (%)', fontsize=12)
ax.set_title('Top Polynomial-SHAP Feature Importances\n(Features ≥ 3% contribution selected)',
             fontsize=13, fontweight='bold')
ax.axvline(x=3, color='red', linestyle='--', alpha=0.7, label='1% threshold')
ax.legend()
for i, bar in enumerate(bars):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
            f"{top_shap['SHAP_pct'].values[i]:.1f}%",
            va='center', fontsize=8)
plt.tight_layout()
plt.savefig('fig3_shap_importance.png', bbox_inches='tight')
plt.close()
print("  [OK] Saved: fig3_shap_importance.png")

# ── FIG 4: Confusion Matrices ──────────────────────────
print("  Plotting confusion matrices...")
fig4, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, (name, model) in enumerate(trained_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, cbar=False)
    acc = accuracy_score(y_test, y_pred) * 100
    short = name.split('(')[-1].replace(')', '') if '(' in name else name
    axes[idx].set_title(f'{short}\nAcc: {acc:.1f}%', fontweight='bold', fontsize=11)
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')

fig4.suptitle('Confusion Matrices – All ML Models (with Polynomial-SHAP)',
              fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig4_confusion_matrices.png', bbox_inches='tight')
plt.close()
print("  [OK] Saved: fig4_confusion_matrices.png")

# ── FIG 5: ROC Curves ─────────────────────────────────
print("  Plotting ROC curves...")
y_bin = label_binarize(y_test, classes=list(range(len(class_names))))

fig5, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

roc_colors = ['#E91E63','#2196F3','#4CAF50','#FF9800','#9C27B0']

for idx, (name, model) in enumerate(trained_models.items()):
    ax = axes[idx]
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    else:
        y_score = model.decision_function(X_test)
        if y_score.ndim == 1:
            y_score = np.column_stack([-y_score, y_score])

    aucs = []
    for i, cls_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        ax.plot(fpr, tpr, color=roc_colors[i], lw=2,
                label=f'{cls_name} (AUC={roc_auc:.2f})')

    ax.plot([0,1],[0,1],'k--', lw=1, alpha=0.5)
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    short = name.split('(')[-1].replace(')','') if '(' in name else name
    avg_auc = np.mean(aucs)
    ax.set_title(f'{short}\nAvg AUC = {avg_auc:.3f}', fontweight='bold', fontsize=10)
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(alpha=0.3)

fig5.suptitle('ROC Curves – All ML Models (with Polynomial-SHAP)',
              fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig5_roc_curves.png', bbox_inches='tight')
plt.close()
print("  [OK] Saved: fig5_roc_curves.png")

# ── FIG 6: Model Performance Bar Chart ────────────────
print("  Plotting performance comparison...")
fig6, ax = plt.subplots(figsize=(14, 7))
metrics = ['Accuracy','Precision','Recall','F1 Score','MCC']
x = np.arange(len(results_df))
width = 0.15

for i, metric in enumerate(metrics):
    vals = results_df[metric].values
    bars = ax.bar(x + i*width, vals, width, label=metric,
                  color=colors[i], alpha=0.85, edgecolor='black')

short_names = [n.split('(')[-1].replace(')','').strip() if '(' in n else n.split()[0]
               for n in results_df.index]
ax.set_xticks(x + width*2)
ax.set_xticklabels(short_names, rotation=0, fontsize=11)
ax.set_ylabel('Score (%)', fontsize=12)
ax.set_ylim([50, 105])
ax.set_title('Model Performance Comparison (with Polynomial-SHAP Features)',
             fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.axhline(y=90, color='gray', linestyle=':', alpha=0.5)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('fig6_model_comparison.png', bbox_inches='tight')
plt.close()
print("  [OK] Saved: fig6_model_comparison.png")

# ── FIG 7: Summary Dashboard ──────────────────────────
print("  Plotting summary dashboard...")
fig7, axes = plt.subplots(1, 3, figsize=(18, 6))

# Panel 1: Accuracy heatmap
acc_data = results_df[['Accuracy','F1 Score','MCC']].T
sns.heatmap(acc_data, annot=True, fmt='.1f', cmap='YlOrRd',
            ax=axes[0], vmin=50, vmax=100,
            xticklabels=short_names, linewidths=0.5)
axes[0].set_title('Key Metrics Heatmap (%)', fontweight='bold')

# Panel 2: Radar-like spider data as bar
categories = list(results_df.index)
best_model_name = results_df['Accuracy'].idxmax()
best_vals = results_df.loc[best_model_name, metrics].values
axes[1].barh(metrics, best_vals, color=colors[0], alpha=0.85, edgecolor='black')
axes[1].set_xlim([0,105])
for i, v in enumerate(best_vals):
    axes[1].text(v+0.5, i, f'{v:.1f}%', va='center', fontweight='bold')
axes[1].set_title(f'Best Model: {best_model_name}\nAll Metrics', fontweight='bold')

# Panel 3: Features selected
feat_labels = [f.replace(' ','_') for f in shap_selected.head(10)['Feature']]
feat_vals = shap_selected.head(10)['SHAP_pct'].values
axes[2].barh(feat_labels, feat_vals, color=colors[1], alpha=0.85, edgecolor='black')
axes[2].invert_yaxis()
axes[2].set_xlabel('SHAP Contribution (%)')
axes[2].set_title('Top 10 Poly-SHAP Features', fontweight='bold')

fig7.suptitle('LIVER DISEASE CLASSIFICATION – Summary Dashboard',
              fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig7_dashboard.png', bbox_inches='tight')
plt.close()
print("  [OK] Saved: fig7_dashboard.png")


# ─────────────────────────────────────────
# STEP 9: SAVE RESULTS & DATASET
# ─────────────────────────────────────────
print("\n\n💾 STEP 9: Saving Results")
print("-" * 40)

results_df.to_csv('model_results.csv')
print("  [OK] Saved: model_results.csv")

# Save processed dataset
processed_df = pd.DataFrame(X_final)
processed_df['target'] = y_resampled.values
processed_df.to_csv('processed_dataset.csv', index=False)
print("  [OK] Saved: processed_dataset.csv")

print("\n")
print("=" * 60)
print("  [OK] PROJECT COMPLETE!")
print("=" * 60)
print(f"\n  📊 Results Summary:")
print(results_df[['Accuracy','F1 Score']].to_string())
print(f"\n  🏆 Best Accuracy : {results_df['Accuracy'].max():.2f}% "
      f"({results_df['Accuracy'].idxmax()})")
print(f"\n  📁 Output Files:")
print("     hcv_data.csv               ← Raw dataset")
print("     processed_dataset.csv      ← Preprocessed + Poly-SHAP features")
print("     model_results.csv          ← All model scores")
print("     fig1_correlation_matrix.png")
print("     fig2_smote_distribution.png")
print("     fig3_shap_importance.png")
print("     fig4_confusion_matrices.png")
print("     fig5_roc_curves.png")
print("     fig6_model_comparison.png")
print("     fig7_dashboard.png")
