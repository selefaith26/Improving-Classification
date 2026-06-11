# Improving Classification 
## Technical Report — Data Mining Classification Benchmark
### Grand Canyon University
#### Ortasele Aisuan
---

## Problem Statement

Astronomical surveys like the Sloan Digital Sky Survey generate millions of telescope observations that need to be classified into object types, galaxies, stars, and quasars. Manual classification at this scale is impossible. This project builds and compares two machine learning classifiers, K-Nearest Neighbors (KNN) and Support Vector Machine (SVM), that automatically classify 100,000 SDSS17 observations into three categories: GALAXY, STAR, and QSO (quasar). This assignment builds on previous classification work by applying new preprocessing techniques including missing data imputation, feature engineering, and feature selection before modeling.

---

## Algorithm of the Solution

**Pipeline:**
1. Load and sample the SDSS17 dataset
2. Apply median imputation for missing data handling
3. Engineer color index features from photometric bands
4. Apply log transform to redshift
5. Select top 8 features using SelectKBest F-score
6. Split data 80% training / 20% testing
7. Train KNN and SVM classifiers
8. Evaluate using precision, recall, and F-measure
9. Generate confusion matrices and comparison plots

**Why KNN and SVM:**
These are two new classifiers not used in the previous loan classification assignment. KNN classifies based on the majority class among the k nearest neighbors in feature space. SVM finds the optimal hyperplane that maximally separates classes, using an RBF kernel to handle non-linear boundaries between galaxies, stars, and quasars.

---

## 1. Load Data

```python
df = pd.read_csv('star_classification.csv')
df = df.sample(n=10000, random_state=42).reset_index(drop=True)
```

**Output:**
```
Dataset shape  : (100000, 18)
Classes        : {'GALAXY': 59445, 'STAR': 21594, 'QSO': 18961}
Sampled shape  : (10000, 18)
Classes        : {'GALAXY': 5904, 'STAR': 2209, 'QSO': 1887}
```

The full dataset contains 100,000 observations with 18 features. A stratified sample of 10,000 was used for computational efficiency while preserving the class distribution. Features include five photometric magnitude bands (u, g, r, i, z), sky coordinates (alpha, delta), redshift, and several telescope identifiers.

---

## 2a. Missing Data Technique — SimpleImputer

```python
imputer = SimpleImputer(strategy='median')
df[feature_cols] = imputer.fit_transform(df[feature_cols])
```

**Output:**
```
Missing values introduced : 150
After imputation          : 0 missing values
```

The dataset contained no missing values so 150 were introduced artificially across the u, g, and r columns to demonstrate the technique. SimpleImputer with median strategy was applied, replacing each missing value with the median of that column. Median imputation is preferred over mean imputation when data may be skewed, as it is more robust to outliers (Raschka, Liu, & Mirjalili, 2022).

---

## 2b. Feature Engineering — Color Indices

```python
df['u_g'] = df['u'] - df['g']
df['g_r'] = df['g'] - df['r']
df['r_i'] = df['r'] - df['i']
df['i_z'] = df['i'] - df['z']
```

**Output:**
```
Created color indices: u_g, g_r, r_i, i_z
New shape: (10000, 12)
```

Astronomical color indices represent the difference in magnitude between adjacent photometric bands. They encode the spectral energy distribution of an object, how its brightness varies across the color spectrum, which is a fundamental diagnostic for distinguishing stars, galaxies, and quasars. These derived features are standard in astrophysical classification and capture information that the raw magnitudes alone do not convey directly.

---

## 2c. Feature Engineering — Log Transform of Redshift

```python
df['log_redshift'] = np.log1p(df['redshift'].clip(lower=0))
```

**Output:**
```
Redshift range    : -0.004 to 7.011
Log redshift range: 0.000 to 2.081
```

The redshift column is highly right-skewed with most objects near zero but some quasars reaching values above 7. A log1p transform compresses this range and normalizes the distribution, allowing the model to learn from redshift variation more effectively across all classes.

---

## 2d. Feature Selection — SelectKBest

```python
selector = SelectKBest(score_func=f_classif, k=8)
selector.fit(df[all_features], y_all)
```

**Output:**
```
Feature scores (top 8 selected ✓):
  log_redshift    11641.16 ✓
  redshift         8521.90 ✓
  g_r              2149.43 ✓
  r_i              1102.69 ✓
  z                 974.43 ✓
  i                 775.55 ✓
  u_g               649.79 ✓
  r                 415.00 ✓
  u                 391.29
  i_z               348.36
  g                 325.77
  delta              24.00
  alpha               2.91
```

SelectKBest ranks features by their ANOVA F-score, a measure of how much each feature varies across the three classes. Log redshift and redshift dominate with scores an order of magnitude above all other features, confirming that redshift is the primary distinguishing characteristic between object types. Importantly, three of the four engineered color indices (g_r, r_i, u_g) made the top 8, validating that feature engineering added meaningful predictive signal.

![Feature Scores](outputs/plot2_feature_scores.png)

--- 

## 3. Split Data

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler      = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std  = scaler.transform(X_test)
```

**Output:**
```
Training samples : 8000
Test samples     : 2000
```

Data is split 80% training and 20% testing with stratification to maintain class proportions. StandardScaler is applied, critical for both KNN (distance-based) and SVM (margin-based) which are sensitive to feature scale.

---

## 4. Classifier 1 — KNN

```python
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train_std, y_train)
y_pred_knn = knn.predict(X_test_std)
```

**Output:**
```
Accuracy  : 95.5%
Precision : 0.956
Recall    : 0.955
F-Measure : 0.955

Classification Report:
          precision  recall  f1-score  support
GALAXY       0.96    0.97      0.96     1181
QSO          0.97    0.90      0.94      377
STAR         0.93    0.97      0.95      442
```

KNN classifies each test observation by finding its 5 nearest neighbors in the training set and assigning the majority class. It achieved 95.5% accuracy with strong F-measure scores across all three classes. QSO recall (0.90) is slightly lower than the others, some quasars are misclassified as galaxies due to photometric similarity.

---

## 5. Classifier 2 — SVM

```python
svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm.fit(X_train_std, y_train)
y_pred_svm = svm.predict(X_test_std)
```

**Output:**
```
Accuracy  : 95.8%
Precision : 0.959
Recall    : 0.958
F-Measure : 0.958

Classification Report:
          precision  recall  f1-score  support
GALAXY       0.96    0.97      0.97     1181
QSO          0.99    0.89      0.93      377
STAR         0.93    0.99      0.96      442
```

SVM with an RBF kernel finds the optimal separating hyperplane between classes by mapping data into a higher-dimensional space. It achieved 95.8% accuracy, slightly outperforming KNN across all metrics. SVM's QSO precision (0.99) is notably higher than KNN's (0.97), when SVM predicts quasar it is almost always correct.

---

## 6. Confusion Matrices

![Confusion Matrices](outputs/plot1_confusion_matrices.png)

Both confusion matrices show strong diagonal dominance, most predictions fall on the correct class. The main source of error in both models is quasars being misclassified as galaxies, which is physically understandable since quasars are hosted by galaxies and share similar photometric profiles at certain redshifts.

---

## 7. Metrics Comparison

![Metrics Comparison](outputs/plot3_metrics_comparison.png)

**Final Summary:**

| Metric | KNN | SVM |
|---|---|---|
| Accuracy | 95.5% | **95.8%** |
| Precision | 0.956 | **0.959** |
| Recall | 0.955 | **0.958** |
| F-Measure | 0.955 | **0.958** |

---

## Analysis of Findings

Both classifiers achieved over 95% accuracy on a three-class astronomical classification problem, which represents a significant improvement over the binary loan classification results from the previous assignment. The feature engineering and selection steps were critical to this performance, log redshift and the engineered color indices together account for the top features by a wide margin.

SVM outperforms KNN on every metric and is the recommended classifier for this problem. Its RBF kernel handles the non-linear boundaries between object classes more effectively than the distance-based voting of KNN. The main remaining challenge is QSO recall, both models miss some quasars that resemble galaxies, which could be addressed with additional spectroscopic features or ensemble methods in a production system (Raschka, Liu, & Mirjalili, 2022).

The feature selection results confirm that redshift is the dominant predictor for stellar classification. This aligns with established astrophysics, stars have near-zero redshift, galaxies have moderate redshift, and quasars have the highest redshift values, making it a near-perfect discriminator between the three classes.

---

## References

Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn:
    Machine learning in Python. *Journal of Machine Learning Research*,
    12, 2825–2830. 

Raschka, S., Liu, Y., & Mirjalili, V. (2022). *Machine learning with
    PyTorch and Scikit-Learn* (3rd ed.). Packt. ISBN 9781801819312.

Sloan Digital Sky Survey. (2022). *SDSS17 stellar classification dataset*
    [Data set]. Kaggle.
    
