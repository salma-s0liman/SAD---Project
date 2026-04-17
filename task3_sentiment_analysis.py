import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import sentiwordnet as swn
from nltk.corpus import wordnet, opinion_lexicon
from nltk.tokenize import word_tokenize
from statsmodels.stats.inter_rater import fleiss_kappa
import spacy
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# SETUP & NLTK DOWNLOADS
# ---------------------------------------------------------
nltk.download('sentiwordnet', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('opinion_lexicon', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

# ---------------------------------------------------------
# LOAD DATASET (Focusing on Top 200 records as required)
# ---------------------------------------------------------
print("1. Loading the preprocessed dataset from Task 2 alongside raw reviews...")
df = pd.read_csv("data/cleaned_data.csv")
df_raw = pd.read_csv("data/All_Steam_reviews.csv")

# Ensure 'Review' is in df from the raw data
df['Review'] = df_raw['Review']

# We need at least 3 preprocessing schemes:
# Scheme 1: Raw Review
# Scheme 2: Cleaned_Review (Lowercased, unpunctuated)
# Scheme 3: Lemmatized_Review (Lemmatized)
df = df.dropna(subset=['Review', 'Cleaned_Review', 'Lemmatized_Review'])
df_sample = df.head(200).copy()
print(f"   => Successfully loaded {len(df_sample)} records.\n")


# ---------------------------------------------------------
# STEP 1: GROUND TRUTH LABELING & FLEISS KAPPA (Using OpenRouter API / Mistral Free)
# ---------------------------------------------------------
print("2. Generating Ground Truth Annotations using Ollama Local AI (3 different prompts)...")
import os
import time
import requests
import json

# =========================================================================
# IMPORTANT: Put your downloaded Ollama model name here (e.g. "llama3", "mistral")
# Make sure Ollama is open and running in the background before running this!
# =========================================================================
OLLAMA_MODEL = "llama3.2:1b"

# --- API TRACING & DEBUGGING ---
print("\n--- API TRACING INFO ---")
try:
    response = requests.post(
        url="http://localhost:11434/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": "Hello",
            "stream": False
        }
    )
    if response.status_code == 200:
        print(f"[TRACE] SUCCESS! Ollama is running locally and working with '{OLLAMA_MODEL}'.")
    elif response.status_code == 404:
        print(f"[TRACE] ERROR! You don't have the model '{OLLAMA_MODEL}' downloaded! Run `ollama run {OLLAMA_MODEL}` in a terminal first.")
    else:
        print(f"[TRACE] ERROR! API responded with status {response.status_code}: {response.text}")
except Exception as e:
    print(f"[TRACE] ERROR! Could not connect to local Ollama. Details:\n{e}\nMake sure the Ollama app is open and running in your taskbar!")
print("------------------------\n")

# We define 3 distinct prompts to act as 3 separate annotators as required.
prompts = [
    "Classify the sentiment of the following game review as exactly one of: Positive, Negative, or Neutral. Respond with ONLY the exact class name. Review: '{text}'",
    "Based on the context of this game review, judge the player's overall experience. Is it Positive, Negative, or Neutral? Output ONLY the single word. Review: '{text}'",
    "Would the author of this review recommend the game? Based on that, classify the review as Positive, Negative, or Neutral. Provide ONLY the exact word of the sentiment. Review: '{text}'"
]

def get_ollama_labels(text):
    labels = []
    for prompt in prompts:
        try:
            response = requests.post(
                url="http://localhost:11434/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt.format(text=text),
                    "stream": False,
                    "options": {"temperature": 0.0}
                }
            )
            
            if response.status_code == 200:
                pred = response.json().get('response', '').strip().lower()
                # Clean up and normalize the model outputs
                if "positive" in pred: labels.append("Positive")
                elif "negative" in pred: labels.append("Negative")
                else: labels.append("Neutral")
            else:
                labels.append("Neutral")
        except Exception as e:
            # If we get a network error, handle it cleanly
            labels.append("Neutral")
            
    return pd.Series(labels)

# Assuming df_sample has 200 rows as established.
print("   => Requesting predictions from local Ollama API for the reviews...")

from tqdm import tqdm
tqdm.pandas(desc="Labeling with Ollama API")

# Create columns for the 3 generated labels using the raw 'Review' text
df_sample[['Prompt1_Label', 'Prompt2_Label', 'Prompt3_Label']] = df_sample['Review'].progress_apply(get_ollama_labels)

# We take the majority vote as the 'ground_truth_api'
df_sample['ground_truth_api'] = df_sample[['Prompt1_Label', 'Prompt2_Label', 'Prompt3_Label']].mode(axis=1)[0]

# Compute Fleiss' Kappa for inter-annotator agreement
categories = ['Positive', 'Negative', 'Neutral']
subject_category_matrix = []

for idx, row in df_sample.iterrows():
    counts = [0, 0, 0] # Pos, Neg, Neu
    for label in [row['Prompt1_Label'], row['Prompt2_Label'], row['Prompt3_Label']]:
        if label in categories:
            counts[categories.index(label)] += 1
        else:
            counts[2] += 1 # Default to Neutral if output is mangled
    subject_category_matrix.append(counts)

kappa_score = fleiss_kappa(subject_category_matrix, method='fleiss')
print(f"   => Fleiss' Kappa Inter-Annotator Agreement Score: {kappa_score:.4f}")

# Map final labels to binary label_text (neutral mapped to negative for binary training)
def map_to_binary(label):
    if label == "Positive":
        return 1
    else:  # 'Negative' or 'Neutral'
        return 0

df_sample['label_text'] = df_sample['ground_truth_api'].apply(map_to_binary)
print("   => Final labeled dataset contains mapped binary target `label_text` (Positive=1, Negative/Neutral=0).\n")

# SAVE OLLAMA'S OUTPUT TO A CSV SO WE DON'T HAVE TO WAIT FOR IT AGAIN
df_sample.to_csv("data/final_ground_truth.csv", index=False)
print("   => SUCCESS: Ollama's predictions have been saved to 'data/final_ground_truth.csv' so they can be reused instantly!\n")

# ---------------------------------------------------------
# STEP 2 & 4: TEXT REPRESENTATION & ML MODELLING
# ---------------------------------------------------------
print("3. Text Representation & ML Modelling (Naive Bayes & Decision Tree)...")
# We will evaluate Naive Bayes and Decision Tree on BoW and GloVe across 3 preprocessing schemes.

# Setup GloVe (using SpaCy's medium word vectors which are GloVe-based/similar word2vec)
try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    print("   [!] SpaCy medium model not found. Proceeding to download it silently...")
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_md"], check=True)
    nlp = spacy.load("en_core_web_md")

def get_glove_embeddings(texts):
    embeddings = []
    for doc in nlp.pipe(texts):
        embeddings.append(doc.vector)
    return np.array(embeddings)

import importlib.util
from nltk.corpus import stopwords

# Dynamically load pipeline.py
spec = importlib.util.spec_from_file_location("pipeline_module", "pipeline.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)

stopword_set = set(stopwords.words("english"))
lemmatizer = pipeline.WordNetLemmatizer()

def scheme1_clean(text):
    text = pipeline.step_lowercase(str(text))
    text = pipeline.step_remove_punct(text)
    return pipeline.step_normalize_whitespace(text)

def scheme2_clean(text): # Scheme 2 explicitly removes stopwords as mandated
    text = scheme1_clean(text)
    return pipeline.step_remove_stopwords(text, stopword_set)

def scheme3_clean(text):
    text = scheme2_clean(text)
    tokens = pipeline.step_tokenize(text)
    tokens = pipeline.step_lemmatize(tokens, lemmatizer)
    return " ".join(tokens)

print("   => Computing 3 custom schemes using functions from 'pipeline (1).py'...")
df_sample['Scheme1_Review'] = df_sample['Review'].apply(scheme1_clean)
df_sample['Scheme2_Review'] = df_sample['Review'].apply(scheme2_clean)
df_sample['Scheme3_Review'] = df_sample['Review'].apply(scheme3_clean)

schemes = {
    "Scheme 1 (Lowercase + NoPunct)": "Scheme1_Review",
    "Scheme 2 (Above + NoStopwords)": "Scheme2_Review",
    "Scheme 3 (Above + Lemmatized)": "Scheme3_Review"
}

ml_models = {
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

# The target variable was generated as 'ground_truth_api' in Step 1.
# If you want to train on the mapped binary labels (1=Positive, 0=Negative/Neutral) use 'label_text'.
# Currently using the multi-class (Positive/Negative/Neutral) ground truth:
y = df_sample['ground_truth_api']

for scheme_name, column in schemes.items():
    print(f"\n--- Evaluating {scheme_name} ---")
    X_text = df_sample[column].astype(str)
    
    # Text Representation: Bag of Words
    vectorizer = CountVectorizer(max_features=1000)
    X_bow = vectorizer.fit_transform(X_text).toarray()
    
    # Text Representation: GloVe
    X_glove = get_glove_embeddings(X_text)
    
    # Train/Test Split (Note: Dataset is 200 rows, so testing is very small, 80/20)
    X_bow_train, X_bow_test, y_train, y_test = train_test_split(X_bow, y, test_size=0.2, random_state=42)
    X_glove_train, X_glove_test, _, _ = train_test_split(X_glove, y, test_size=0.2, random_state=42)
    
    # Evaluate Models
    for model_name, model in ml_models.items():
        if model_name == "Naive Bayes":
            # Naive Bayes doesn't work with negative values in embeddings usually (GloVe has them)
            # We will use BoW for Naive Bayes
            model.fit(X_bow_train, y_train)
            preds = model.predict(X_bow_test)
            acc = accuracy_score(y_test, preds)
            print(f"   => {model_name} (BoW) Accuracy: {acc:.2f}")
        
        elif model_name == "Decision Tree":
            # We'll use GloVe for Decision Tree as requested by standard pipelines combining dense vectors to Trees.
            model.fit(X_glove_train, y_train)
            preds = model.predict(X_glove_test)
            acc = accuracy_score(y_test, preds)
            print(f"   => {model_name} (GloVe) Accuracy: {acc:.2f}")

print("\n")
