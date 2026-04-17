import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA

# Load Text and Features
text_df = pd.read_csv("data/scheme3.csv")
glove_df = pd.read_csv("data/glove_features_schema3.csv")

# Ensure text is loaded alignment
text_df['ground_truth'] = text_df['ground_truth'].str.capitalize()
reviews = text_df["Review"].fillna("").values

# Labels
y_raw = glove_df["target"].astype(str)
le = LabelEncoder()
y = le.fit_transform(y_raw)

# Features
glove_feature_cols = [c for c in glove_df.columns if c != "target"]
X_glove = glove_df[glove_feature_cols].values

# Split identically to NaiveBayes_schema3.py
indices = np.arange(len(y))
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X_glove, y, indices, test_size=0.2, random_state=42, stratify=y
)

# PCA - 15 components
pca = PCA(n_components=15, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# Train GNB
gnb_pca = GaussianNB()
gnb_pca.fit(X_train_pca, y_train)

# Predict
y_pred = gnb_pca.predict(X_test_pca)

# Find misclassifications
errors = []
for i, (true_idx, pred_idx, orig_idx) in enumerate(zip(y_test, y_pred, idx_test)):
    if true_idx != pred_idx:
        errors.append({
            "Review": reviews[orig_idx],
            "True_Label": le.classes_[true_idx],
            "Predicted_Label": le.classes_[pred_idx]
        })

err_df = pd.DataFrame(errors)
err_df.to_csv("docs/gnb_pca_errors.csv", index=False)

print(f"Total misclassifications: {len(err_df)} out of {len(y_test)}")
print("-" * 80)
for idx, row in err_df.iterrows():
    print(f"[{idx+1}] TRUE: {row['True_Label']:<8} | PRED: {row['Predicted_Label']:<8}")
    print(f"    TEXT: {row['Review']}")
    print("-" * 80)
