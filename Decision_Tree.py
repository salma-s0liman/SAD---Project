# -*- coding: utf-8 -*-

"""

Decision Tree Sentiment Analysis

Task 3 - Part 1: Machine Learning-Based Modelling

Uses pre-generated BoW and GloVe feature CSVs across 3 preprocessing schemes:

  Uncleaned | Cleaned | Lemmatized

"""



import os

import warnings

import joblib

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import matplotlib.gridspec as gridspec

import seaborn as sns



from sklearn.tree import DecisionTreeClassifier

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.metrics import (

    accuracy_score, precision_score, recall_score,

    f1_score, classification_report, confusion_matrix

)



warnings.filterwarnings("ignore")



# ─────────────────────────────────────────────

#  PATHS

# ─────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))



GROUND_TRUTH_CSV     = os.path.join(BASE_DIR, "data", "final_ground_truth.csv")

OUTPUT_MODEL_DIR     = BASE_DIR          # save winning model here



# BoW feature files (3 preprocessing schemes)

BOW_FILES = {

    "Uncleaned":   os.path.join(BASE_DIR, "data", "bow_features_schema1.csv"), #remove puncutiuation 

    "Cleaned":     os.path.join(BASE_DIR, "data", "bow_features_schema2.csv"),#remove stopwords

    "Lemmatized":  os.path.join(BASE_DIR, "data", "bow_features_schema3.csv"),#lemmatization

}



# GloVe feature files (3 preprocessing schemes, target column already included)

GLOVE_FILES = {

    "Uncleaned":   os.path.join(BASE_DIR, "data", "glove_features_schema1.csv"),

    "Cleaned":     os.path.join(BASE_DIR, "data", "glove_features_schema2.csv"),

    "Lemmatized":  os.path.join(BASE_DIR, "data", "glove_features_schema3.csv"),

}



RANDOM_STATE = 42

TEST_SIZE    = 0.20



# ─────────────────────────────────────────────

#  HELPER: Styled separator

# ─────────────────────────────────────────────

def section(title):

    width = 60

    print("\n" + "=" * width)

    print(f"  {title}")

    print("=" * width)



# ─────────────────────────────────────────────

#  STEP 1 – Load ground truth labels

# ─────────────────────────────────────────────

section("STEP 1 | Loading Ground Truth Labels")



gt_df  = pd.read_csv(GROUND_TRUTH_CSV)

labels = gt_df["ground_truth"].map(lambda x: 1 if str(x).lower().strip() == 'positive' else 0)

print(f"  Loaded {len(labels)} labels   |  Positive (1): {labels.sum()}  |  Negative (0): {(labels==0).sum()}")



# ─────────────────────────────────────────────

#  STEP 2 – Training utility

# ─────────────────────────────────────────────



def build_and_evaluate(name, X, y, feature_type):

    """

    Splits data, tunes a Decision Tree with GridSearchCV, evaluates on test set.

    Returns a dict with metrics & trained model.

    """

    X_train, X_test, y_train, y_test = train_test_split(

        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y

    )



    # Hyperparameter grid – prevents over-fitting while keeping tree interpretable

    param_grid = {

        "max_depth":        [3, 5, 7, 10, None],

        "min_samples_split": [2, 5, 10],

        "criterion":        ["gini", "entropy"],

    }



    grid_search = GridSearchCV(

        DecisionTreeClassifier(random_state=RANDOM_STATE),

        param_grid,

        cv=5,

        scoring="f1",

        n_jobs=None,

        verbose=0,

    )

    grid_search.fit(X_train, y_train)



    best_model = grid_search.best_estimator_

    y_pred     = best_model.predict(X_test)



    acc  = accuracy_score(y_test, y_pred)

    prec = precision_score(y_test, y_pred, zero_division=0)

    rec  = recall_score(y_test, y_pred, zero_division=0)

    f1   = f1_score(y_test, y_pred, zero_division=0)

    cm   = confusion_matrix(y_test, y_pred)



    print(f"\n  [{feature_type}] {name}")

    print(f"    Best params : {grid_search.best_params_}")

    print(f"    Accuracy    : {acc:.4f}")

    print(f"    Precision   : {prec:.4f}")

    print(f"    Recall      : {rec:.4f}")

    print(f"    F1-Score    : {f1:.4f}")

    print()

    print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))



    return {

        "name":         name,

        "feature_type": feature_type,

        "model":        best_model,

        "params":       grid_search.best_params_,

        "accuracy":     acc,

        "precision":    prec,

        "recall":       rec,

        "f1":           f1,

        "cm":           cm,

        "y_test":       y_test,

        "y_pred":       y_pred,

    }



# ─────────────────────────────────────────────

#  STEP 3 – Train on BoW features

# ─────────────────────────────────────────────

section("STEP 2 | Training Decision Trees on BoW Features")



bow_results = {}

for scheme, fpath in BOW_FILES.items():

    print(f"  Loading {os.path.basename(fpath)} …")

    bow_df = pd.read_csv(fpath)

    if "target" in bow_df.columns:
        bow_y = bow_df["target"].map(lambda x: 1 if str(x).lower().strip() in ['1', 'true', 'positive'] else 0)
        bow_X = bow_df.drop(columns=["target"])
    else:
        bow_y = labels
        bow_X = bow_df

    bow_X = bow_X.reset_index(drop=True)
    bow_y = bow_y.reset_index(drop=True)

    result = build_and_evaluate(scheme, bow_X, bow_y, "BoW")

    bow_results[scheme] = result



# ─────────────────────────────────────────────

#  STEP 4 – Train on GloVe features

# ─────────────────────────────────────────────

section("STEP 3 | Training Decision Trees on GloVe Features")



glove_results = {}

for scheme, fpath in GLOVE_FILES.items():

    print(f"  Loading {os.path.basename(fpath)} …")

    glove_df = pd.read_csv(fpath)

    glove_y  = glove_df["target"].map(lambda x: 1 if str(x).lower().strip() in ['1', 'true', 'positive'] else 0).reset_index(drop=True)

    glove_X  = glove_df.drop(columns=["target"]).reset_index(drop=True)

    result   = build_and_evaluate(scheme, glove_X, glove_y, "GloVe")

    glove_results[scheme] = result



# ─────────────────────────────────────────────

#  STEP 5 – Confusion Matrix Grid

# ─────────────────────────────────────────────

section("STEP 4 | Generating Confusion Matrices")



all_results = {**{f"BoW_{k}": v for k, v in bow_results.items()},

               **{f"GloVe_{k}": v for k, v in glove_results.items()}}



fig, axes = plt.subplots(2, 3, figsize=(18, 10))

fig.suptitle("Decision Tree – Confusion Matrices\n(BoW top row | GloVe bottom row)",

             fontsize=16, fontweight="bold", y=1.01)



palette = {"BoW": "#4C72B0", "GloVe": "#DD8452"}



for ax, (key, res) in zip(axes.flatten(), all_results.items()):

    color = palette[res["feature_type"]]

    sns.heatmap(

        res["cm"],

        annot=True,

        fmt="d",

        cmap=sns.light_palette(color, as_cmap=True),

        ax=ax,

        linewidths=0.5,

        linecolor="gray",

        xticklabels=["Neg", "Pos"],

        yticklabels=["Neg", "Pos"],

        cbar=False,

    )

    ax.set_title(f"{res['feature_type']} – {res['name']}\nF1={res['f1']:.3f}  Acc={res['accuracy']:.3f}",

                 fontsize=11)

    ax.set_xlabel("Predicted", fontsize=9)

    ax.set_ylabel("Actual",    fontsize=9)



plt.tight_layout()

cm_path = os.path.join(BASE_DIR, "docs", "dt_confusion_matrices.png")

plt.savefig(cm_path, dpi=150, bbox_inches="tight")

plt.close()

print(f"  Saved -> {cm_path}")



# ─────────────────────────────────────────────

#  STEP 6 – Summary comparison table

# ─────────────────────────────────────────────

section("STEP 5 | Comparison Summary")



summary_rows = []

for key, res in all_results.items():

    summary_rows.append({

        "Feature Type":  res["feature_type"],

        "Scheme":        res["name"],

        "Accuracy":      round(res["accuracy"],  4),

        "Precision":     round(res["precision"], 4),

        "Recall":        round(res["recall"],    4),

        "F1-Score":      round(res["f1"],        4),

        "Best Params":   str(res["params"]),

    })



summary_df = pd.DataFrame(summary_rows)

summary_df = summary_df.sort_values("F1-Score", ascending=False).reset_index(drop=True)



print(summary_df.to_string(index=False))

summary_csv = os.path.join(BASE_DIR, "data", "dt_comparison_summary.csv")

summary_df.to_csv(summary_csv, index=False)

print(f"\n  Saved -> {summary_csv}")



# ─────────────────────────────────────────────

#  STEP 7 – Bar-chart visualisation

# ─────────────────────────────────────────────

section("STEP 6 | Metrics Bar Chart")



metrics   = ["Accuracy", "Precision", "Recall", "F1-Score"]

x         = np.arange(len(summary_df))

width     = 0.20

colors    = ["#4C72B0", "#55A868", "#C44E52", "#DD8452"]



fig, ax = plt.subplots(figsize=(14, 6))

for i, metric in enumerate(metrics):

    bars = ax.bar(x + i * width, summary_df[metric], width, label=metric, color=colors[i], alpha=0.87)

    for bar in bars:

        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,

                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)



ax.set_xticks(x + width * 1.5)

ax.set_xticklabels(

    [f"{r['Feature Type']}\n{r['Scheme']}" for _, r in summary_df.iterrows()],

    fontsize=9

)

ax.set_ylim(0, 1.15)

ax.set_ylabel("Score", fontsize=11)

ax.set_title("Decision Tree – Performance Across Preprocessing Schemes & Feature Types",

             fontsize=13, fontweight="bold")

ax.legend(fontsize=10)

ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()



bar_path = os.path.join(BASE_DIR, "docs", "dt_metrics_bar_chart.png")

plt.savefig(bar_path, dpi=150, bbox_inches="tight")

plt.close()

print(f"  Saved -> {bar_path}")



# ─────────────────────────────────────────────

#  STEP 8 – Export winning model

# ─────────────────────────────────────────────

section("STEP 7 | Exporting Best Model")



best_key = summary_df.iloc[0]

winner_key  = f"{best_key['Feature Type']}_{best_key['Scheme']}"

winner_res  = all_results[winner_key]



print(f"  WINNER : {winner_res['feature_type']} - {winner_res['name']}")

print(f"     F1     : {winner_res['f1']:.4f}")

print(f"     Params : {winner_res['params']}")



model_filename = f"dt_best_model_{winner_res['feature_type']}_{winner_res['name']}.pkl"

model_path     = os.path.join(OUTPUT_MODEL_DIR, model_filename)

joblib.dump(winner_res["model"], model_path)

print(f"\n  Saved -> {model_path}")

print("  (Pair this file with the corresponding vectorizer .pkl to complete the production pipeline)")



# ─────────────────────────────────────────────

#  DONE

# ─────────────────────────────────────────────

section("ALL DONE")

print(f"  Output files:")

print(f"    • dt_confusion_matrices.png")

print(f"    • dt_metrics_bar_chart.png")

print(f"    • dt_comparison_summary.csv")

print(f"    • {model_filename}")

