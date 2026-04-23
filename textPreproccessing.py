import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import importlib.util
from nltk.corpus import stopwords
import spacy
import sys
import subprocess
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# LOAD DATASET (Using pre-generated ground truth)
# ---------------------------------------------------------
print("1. Loading the pre-labeled dataset...")
df_sample = pd.read_csv("data/final_ground_truth.csv")
# Drop rows with null reviews
df_sample = df_sample.dropna(subset=['Review'])
print(f"   => Successfully loaded {len(df_sample)} records.\n")

# Map final labels to binary label_text if needed (though we'll use 'ground_truth' directly)
df_sample['ground_truth'] = df_sample['ground_truth'].str.capitalize()

# ---------------------------------------------------------
# STEP 2: SETUP NLP PIPELINE & GLOVE EMBEDDINGS
# ---------------------------------------------------------
print("2. Setting up Text Representation tools...")

# Setup GloVe (using SpaCy's medium word vectors which are GloVe-based/similar word2vec)
try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    print("   [!] SpaCy medium model not found. Proceeding to download it silently...")
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_md"], check=True)
    nlp = spacy.load("en_core_web_md")

def get_glove_embeddings(texts):
    embeddings = []
    for doc in nlp.pipe(texts):
        embeddings.append(doc.vector)
    return np.array(embeddings)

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
    text = str(text)
    text = pipeline.step_normalize_whitespace(text)
    text = pipeline.step_normalize_unicode_punct(text)
    text = pipeline.step_remove_html(text)
    text = pipeline.step_remove_urls(text)
    text = pipeline.step_remove_mentions(text)
    text = pipeline.step_remove_hashtags(text)
    text = pipeline.step_demojize(text)
    text = pipeline.step_expand_abbreviations(text)
    text = pipeline.step_expand_contractions(text)
    text = pipeline.step_remove_numbers(text)
    text = pipeline.step_remove_punct(text)
    text = pipeline.step_lowercase(text)
    text = pipeline.step_remove_stopwords(text, stopword_set)
    text = pipeline.step_normalize_whitespace(text)
    
    tokens = pipeline.step_tokenize(text)
    tokens = pipeline.step_filter_tokens(tokens)
    tokens = pipeline.step_lemmatize(tokens, lemmatizer)
    return " ".join(tokens)

# ---------------------------------------------------------
# STEP 3: APPLY PREPROCESSING SCHEMES
# ---------------------------------------------------------
print("   => Computing 3 custom schemes using functions from 'pipeline (1).py'...")
df_sample['Scheme1_Review'] = df_sample['Review'].apply(scheme1_clean)
df_sample['Scheme2_Review'] = df_sample['Review'].apply(scheme2_clean)
df_sample['Scheme3_Review'] = df_sample['Review'].apply(scheme3_clean)

schemes = {
    "Scheme 1 (Lowercase + NoPunct)": "Scheme1_Review",
    "Scheme 2 (Above + NoStopwords)": "Scheme2_Review",
    "Scheme 3 (Above + Lemmatized)": "Scheme3_Review"
}

# Save each computed scheme to its own CSV file (Only containing the processed Review and ground_truth)
for scheme_col, filename in zip(['Scheme1_Review', 'Scheme2_Review', 'Scheme3_Review'], ['scheme1.csv', 'scheme2.csv', 'scheme3.csv']):
    temp_df = df_sample[[scheme_col, 'ground_truth']].rename(columns={scheme_col: 'Review'}).copy()
    # Remove nulls or empty reviews after preprocessing
    temp_df = temp_df.dropna(subset=['Review'])
    temp_df['Review'] = temp_df['Review'].astype(str).str.strip()
    temp_df = temp_df[(temp_df['Review'] != "") & (temp_df['Review'].str.lower() != "nan")]
    temp_df.to_csv(f"data/{filename}", index=False)

print("   => Saved independent scheme datasets to 'scheme1.csv', 'scheme2.csv', and 'scheme3.csv'.")

#
