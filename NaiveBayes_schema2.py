import pandas as pd
import numpy as np
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize, StandardScaler
 
 
# ─────────────────────────────────────────────
# 1. Load data
# ─────────────────────────────────────────────
print("=" * 60)
print("Loading data …")
 
bow_df   = pd.read_csv("data/bow_features_Schema2.csv")
glove_df = pd.read_csv("data/glove_features_schema2.csv")
 
# Labels live in glove_df['target']  (positive / negative / neutral)
y_raw = glove_df["target"]
 
le = LabelEncoder()
y  = le.fit_transform(y_raw)          # encode to 0 / 1 / 2
 
print(f"Samples : {len(y)}")
print(f"Classes : {le.classes_}  →  {dict(zip(le.classes_, le.transform(le.classes_)))}")
print(f"Distribution:\n{y_raw.value_counts()}\n")
 
# ─────────────────────────────────────────────
# 2. Build feature matrices
# ─────────────────────────────────────────────
 
# BOW  – drop 'target' word-column (it is a real vocabulary word, value 0/1, NOT the label)
#         All BOW columns are word-count integers → safe for MultinomialNB
bow_feature_cols = [c for c in bow_df.columns if c != "target"]   # DO NOT include target in features
X_bow   = bow_df[bow_feature_cols].values         # shape (200, 2051)
 
# GloVe – drop 'target' label column, keep the 25 embedding dimensions
glove_feature_cols = [c for c in glove_df.columns if c != "target"]
X_glove = glove_df[glove_feature_cols].values     # shape (200, 25)
 
print(f"BOW  feature matrix : {X_bow.shape}")
print(f"GloVe feature matrix: {X_glove.shape}\n")
 
# ─────────────────────────────────────────────
# 3. Train / test split  (80/20, stratified)
# ─────────────────────────────────────────────
X_bow_train,   X_bow_test,   y_train, y_test = train_test_split(
    X_bow,   y, test_size=0.2, random_state=42, stratify=y
)
X_glove_train, X_glove_test, _,       _      = train_test_split(
    X_glove, y, test_size=0.2, random_state=42, stratify=y
)
 
print(f"Train size: {len(y_train)}  |  Test size: {len(y_test)}\n")
 
# ─────────────────────────────────────────────────────────────────────────────
# 4. Helper – evaluate a trained model
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, label_names, title):
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print("─" * 60)
    print(f"  {title}")
    print("─" * 60)
    print(f"  Accuracy : {acc:.4f}  ({acc*100:.2f} %)\n")
    print("  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_names))
    print("  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    print(cm_df, "\n")
    return acc
 
 
# ─────────────────────────────────────────────────────────────────────────────
# 5.  PREPROCESSING SCHEME 1 – Raw features (no extra preprocessing)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("SCHEME 1 – Raw features")
print("=" * 60)
 
# 5a. MultinomialNB on BOW
mnb_raw = MultinomialNB()
mnb_raw.fit(X_bow_train, y_train)
acc_bow_raw = evaluate(mnb_raw, X_bow_test, y_test, le.classes_,
                       "MultinomialNB  |  BOW  |  Raw")
 
# 5b. GaussianNB on GloVe
gnb_raw = GaussianNB()
gnb_raw.fit(X_glove_train, y_train)
acc_glove_raw = evaluate(gnb_raw, X_glove_test, y_test, le.classes_,
                         "GaussianNB  |  GloVe  |  Raw")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# 6.  PREPROCESSING SCHEME 2 – TF-IDF style normalisation for BOW
#                              (divide each row by its L1 norm → relative freq)
#     GloVe: standardise each dimension to zero-mean, unit-variance
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("SCHEME 2 – Normalised features")
print("=" * 60)
 

# BOW: L1-normalise rows → term frequencies (floats 0-1 per row)
# MultinomialNB requires non-negative; term-freq values are non-negative ✓
X_bow_train_norm = normalize(X_bow_train.astype(float), norm="l1")
X_bow_test_norm  = normalize(X_bow_test.astype(float),  norm="l1")
 
mnb_norm = MultinomialNB()
mnb_norm.fit(X_bow_train_norm, y_train)
acc_bow_norm = evaluate(mnb_norm, X_bow_test_norm, y_test, le.classes_,
                        "MultinomialNB  |  BOW  |  L1-normalised")
 
# GloVe: StandardScaler
scaler = StandardScaler()
X_glove_train_std = scaler.fit_transform(X_glove_train)
X_glove_test_std  = scaler.transform(X_glove_test)
 
gnb_norm = GaussianNB()
gnb_norm.fit(X_glove_train_std, y_train)
acc_glove_norm = evaluate(gnb_norm, X_glove_test_std, y_test, le.classes_,
                          "GaussianNB  |  GloVe  |  StandardScaled")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# 7.  PREPROCESSING SCHEME 3 – Feature selection: top-K BOW terms by χ²
#                              GloVe: PCA to retain top components
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("SCHEME 3 – Feature selection / dimensionality reduction")
print("=" * 60)
 

 
# BOW: keep top 500 features by chi-squared score
K = 500
selector = SelectKBest(chi2, k=K)
X_bow_train_sel = selector.fit_transform(X_bow_train, y_train)
X_bow_test_sel  = selector.transform(X_bow_test)
 
print(f"  BOW: reduced from {X_bow_train.shape[1]} → {K} features via χ²\n")
 
mnb_sel = MultinomialNB()
mnb_sel.fit(X_bow_train_sel, y_train)
acc_bow_sel = evaluate(mnb_sel, X_bow_test_sel, y_test, le.classes_,
                       f"MultinomialNB  |  BOW  |  Top-{K} χ² features")
 
# GloVe: PCA (keep 15 of 25 dims, ~90 % variance typically)
pca = PCA(n_components=15, random_state=42)
X_glove_train_pca = pca.fit_transform(X_glove_train)
X_glove_test_pca  = pca.transform(X_glove_test)
explained = pca.explained_variance_ratio_.sum()
print(f"  GloVe PCA: 25 → 15 dims | variance retained: {explained:.2%}\n")
 
gnb_pca = GaussianNB()
gnb_pca.fit(X_glove_train_pca, y_train)
acc_glove_pca = evaluate(gnb_pca, X_glove_test_pca, y_test, le.classes_,
                         "GaussianNB  |  GloVe  |  PCA 15 components")

import joblib
joblib.dump(gnb_pca, 'models/gnb_glove_pca_model.pkl')
joblib.dump(pca, 'models/glove_pca_transformer.pkl')
joblib.dump(le, 'models/label_encoder.pkl')
print("\n  -> Saved 'models/gnb_glove_pca_model.pkl', 'models/glove_pca_transformer.pkl', and 'models/label_encoder.pkl' for Flask API!\n")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# 8.  5-Fold Cross-Validation summary (best scheme per feature set)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("5-Fold Cross-Validation  (on full dataset)")
print("=" * 60)
 
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
 
scores_bow_raw   = cross_val_score(MultinomialNB(), X_bow,   y, cv=cv, scoring="accuracy")
scores_glove_raw = cross_val_score(GaussianNB(),    X_glove, y, cv=cv, scoring="accuracy")
 
print(f"\n  MultinomialNB | BOW  | Raw")
print(f"    Fold accuracies: {scores_bow_raw.round(3)}")
print(f"    Mean ± Std     : {scores_bow_raw.mean():.4f} ± {scores_bow_raw.std():.4f}")
 
print(f"\n  GaussianNB | GloVe | Raw")
print(f"    Fold accuracies: {scores_glove_raw.round(3)}")
print(f"    Mean ± Std     : {scores_glove_raw.mean():.4f} ± {scores_glove_raw.std():.4f}")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# 9.  Summary table
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY – Test-set Accuracy")
print("=" * 60)
 
results = {
    "MultinomialNB | BOW   | Raw":          acc_bow_raw,
    "MultinomialNB | BOW   | L1-norm":      acc_bow_norm,
    f"MultinomialNB | BOW   | χ² Top-{K}":  acc_bow_sel,
    "GaussianNB    | GloVe | Raw":          acc_glove_raw,
    "GaussianNB    | GloVe | StandardScaled": acc_glove_norm,
    "GaussianNB    | GloVe | PCA-15":       acc_glove_pca,
}
 
for name, acc in results.items():
    bar = "█" * int(acc * 30)
    print(f"  {name:<42}  {acc:.4f}  {bar}")
 
best_name = max(results, key=results.get)
print(f"\n  ✓ Best configuration : {best_name}  ({results[best_name]:.4f})")
print("=" * 60)