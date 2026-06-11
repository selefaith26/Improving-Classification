"""
Improving Classification
KNN vs SVM Classifiers
Data Mining Assignment
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (confusion_matrix, classification_report,
                              precision_score, recall_score, f1_score)
import warnings
warnings.filterwarnings('ignore')
import os

os.makedirs('outputs', exist_ok=True)


# LOAD DATA

print("\n  IMPROVING CLASSIFICATION")
print("  KNN vs SVM Classifiers")
print("  ----------\n")

print("  [1] Loading Data")

df = pd.read_csv('star_classification.csv')

print(f"  Dataset shape  : {df.shape}")
print(f"  Classes        : {df['class'].value_counts().to_dict()}")

# Use a stratified sample of ~10,000 for speed
df = df.sample(n=10000, random_state=42).reset_index(drop=True)

print(f"  Sampled shape  : {df.shape}")
print(f"  Classes        : {df['class'].value_counts().to_dict()}")


# MISSING DATA TECHNIQUE — SimpleImputer

print("\n  [2a] Missing Data Technique — SimpleImputer")

# Save target before dropping columns
target = df['class'].copy()

# Drop ID columns not useful for classification
drop_cols = ['obj_ID', 'run_ID', 'rerun_ID', 'cam_col',
             'field_ID', 'spec_obj_ID', 'plate', 'MJD', 'fiber_ID', 'class']
df = df.drop(columns=drop_cols)

# Introduce missing values artificially to demonstrate the technique
np.random.seed(42)
for col in ['u', 'g', 'r']:
    idx = np.random.choice(df.index, size=50, replace=False)
    df.loc[idx, col] = np.nan

print(f"  Missing values introduced : {df.isnull().sum().sum()}")

# Apply median imputation
imputer = SimpleImputer(strategy='median')
feature_cols = ['alpha', 'delta', 'u', 'g', 'r', 'i', 'z', 'redshift']
df[feature_cols] = imputer.fit_transform(df[feature_cols])

print(f"  After imputation          : {df.isnull().sum().sum()} missing values")


#  Color Indices

print("\n  [2b] Feature Engineering — Color Indices")

# Astronomical color indices are standard derived features in stellar physics
# They represent the difference in magnitude between photometric bands
df['u_g'] = df['u'] - df['g']   # UV to green
df['g_r'] = df['g'] - df['r']   # Green to red
df['r_i'] = df['r'] - df['i']   # Red to near-IR
df['i_z'] = df['i'] - df['z']   # Near-IR bands

print("  Created color indices: u_g, g_r, r_i, i_z")
print(f"  New shape: {df.shape}")


#  Log Redshift

print("\n  [2c] Feature Engineering — Log Transform of Redshift")

# Redshift is highly skewed — log transform normalizes the distribution
df['log_redshift'] = np.log1p(df['redshift'].clip(lower=0))

print("  Created log_redshift (log1p transform)")
print(f"  Redshift range    : {df['redshift'].min():.3f} to {df['redshift'].max():.3f}")
print(f"  Log redshift range: {df['log_redshift'].min():.3f} to {df['log_redshift'].max():.3f}")


# FEATURE SELECTION — SelectKBest

print("\n  [2d] Feature Selection — SelectKBest (f_classif)")

all_features = ['alpha', 'delta', 'u', 'g', 'r', 'i', 'z',
                'redshift', 'u_g', 'g_r', 'r_i', 'i_z', 'log_redshift']

le = LabelEncoder()
y_all = le.fit_transform(target)

selector = SelectKBest(score_func=f_classif, k=8)
selector.fit(df[all_features], y_all)

scores     = pd.Series(selector.scores_, index=all_features).sort_values(ascending=False)
selected   = scores.head(8).index.tolist()

print(f"  Feature scores (top 8 selected):")
for feat, score in scores.items():
    marker = " ✓" if feat in selected else ""
    print(f"    {feat:<18} {score:>10.2f}{marker}")


# SUBSET AND SPLIT DATA

print("\n  [3] Subsetting and Splitting Data")

X = df[selected].values
y = le.transform(target)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler      = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std  = scaler.transform(X_test)

print(f"  Selected features : {selected}")
print(f"  Training samples  : {X_train.shape[0]}")
print(f"  Test samples      : {X_test.shape[0]}")
print(f"  Classes           : {le.classes_}")


# CLASSIFIER 1 — KNN

print("\n  [4] Building Classifier 1 — KNN (k=5)")

knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train_std, y_train)
y_pred_knn = knn.predict(X_test_std)

acc_knn  = (y_pred_knn == y_test).mean()
prec_knn = precision_score(y_test, y_pred_knn, average='weighted')
rec_knn  = recall_score(y_test, y_pred_knn, average='weighted')
f1_knn   = f1_score(y_test, y_pred_knn, average='weighted')
cm_knn   = confusion_matrix(y_test, y_pred_knn)

print(f"  Accuracy  : {acc_knn*100:.1f}%")
print(f"  Precision : {prec_knn:.3f}")
print(f"  Recall    : {rec_knn:.3f}")
print(f"  F-Measure : {f1_knn:.3f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred_knn,
      target_names=le.classes_))


# CLASSIFIER 2 — SVM

print("\n  [5] Building Classifier 2 — SVM (RBF kernel)")

svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm.fit(X_train_std, y_train)
y_pred_svm = svm.predict(X_test_std)

acc_svm  = (y_pred_svm == y_test).mean()
prec_svm = precision_score(y_test, y_pred_svm, average='weighted')
rec_svm  = recall_score(y_test, y_pred_svm, average='weighted')
f1_svm   = f1_score(y_test, y_pred_svm, average='weighted')
cm_svm   = confusion_matrix(y_test, y_pred_svm)

print(f"  Accuracy  : {acc_svm*100:.1f}%")
print(f"  Precision : {prec_svm:.3f}")
print(f"  Recall    : {rec_svm:.3f}")
print(f"  F-Measure : {f1_svm:.3f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred_svm,
      target_names=le.classes_))


# PLOT 1 — CONFUSION MATRICES

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
class_names = le.classes_

for ax, cm, title in zip(axes,
                          [cm_knn, cm_svm],
                          ['KNN (k=5)', 'SVM (RBF)']):
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(class_names, rotation=15)
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix\n{title}')
    thresh = cm.max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=11,
                    color='white' if cm[i, j] > thresh else 'black')

plt.tight_layout()
plt.savefig('outputs/plot1_confusion_matrices.png')
plt.close()
print("\n  Plot saved: plot1_confusion_matrices.png")


# PLOT 2 — FEATURE IMPORTANCE SCORES

plt.figure(figsize=(9, 5))
colors = ['steelblue' if f in selected else 'lightgray' for f in all_features]
plt.barh(scores.index, scores.values, color=colors, edgecolor='white')
plt.axvline(x=scores[selected[-1]], color='red', linestyle='--',
            label='Selection threshold')
plt.xlabel('F-Score')
plt.title('Feature Selection Scores\n(Blue = selected, Gray = dropped)')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/plot2_feature_scores.png')
plt.close()
print("  Plot saved: plot2_feature_scores.png")


# PLOT 3 — METRICS COMPARISON

metrics   = ['Accuracy', 'Precision', 'Recall', 'F-Measure']
knn_vals  = [acc_knn, prec_knn, rec_knn, f1_knn]
svm_vals  = [acc_svm, prec_svm, rec_svm, f1_svm]
x         = np.arange(len(metrics))
width     = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, knn_vals, width, label='KNN',
        color='steelblue', edgecolor='white')
plt.bar(x + width/2, svm_vals, width, label='SVM',
        color='tomato', edgecolor='white')
plt.xticks(x, metrics)
plt.ylabel('Score')
plt.title('KNN vs SVM — Performance Comparison')
plt.legend()
plt.ylim(0, 1.15)
for i, (kv, sv) in enumerate(zip(knn_vals, svm_vals)):
    plt.text(i - width/2, kv + 0.02, f'{kv:.3f}',
             ha='center', fontsize=9)
    plt.text(i + width/2, sv + 0.02, f'{sv:.3f}',
             ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('outputs/plot3_metrics_comparison.png')
plt.close()
print("  Plot saved: plot3_metrics_comparison.png")


# FINAL SUMMARY

print(f"\n  ----------")
print(f"  FINAL COMPARISON SUMMARY")
print(f"  ----------")
print(f"  {'Metric':<12} {'KNN':>10} {'SVM':>10}")
print(f"  {'─'*34}")
print(f"  {'Accuracy':<12} {acc_knn*100:>9.1f}% {acc_svm*100:>9.1f}%")
print(f"  {'Precision':<12} {prec_knn:>10.3f} {prec_svm:>10.3f}")
print(f"  {'Recall':<12} {rec_knn:>10.3f} {rec_svm:>10.3f}")
print(f"  {'F-Measure':<12} {f1_knn:>10.3f} {f1_svm:>10.3f}")
print(f"  {'─'*34}")

winner = 'SVM' if f1_svm > f1_knn else 'KNN'
print(f"\n  Best classifier  : {winner}")
print(f"\n  Done. Plots saved to outputs/ folder.\n")
