from flask import Flask, request, jsonify
import numpy as np
import re
import joblib
import pandas as pd
import gensim.downloader as api
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
import warnings
import os
import importlib.util
import sys

warnings.filterwarnings('ignore')

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)



app = Flask(__name__)

# -------------------------------------------------------------
# 1. Pipeline Cleaning (Using pipeline.py directly)
# -------------------------------------------------------------
# Dynamically load the pipeline script because it had spaces/parentheses in the filename
pipeline_path = os.path.join(os.path.dirname(__file__), "pipeline.py")
spec = importlib.util.spec_from_file_location("cleaning_pipeline", pipeline_path)
cleaning_pipeline = importlib.util.module_from_spec(spec)
sys.modules["cleaning_pipeline"] = cleaning_pipeline
spec.loader.exec_module(cleaning_pipeline)

def clean_text(text):
    if not isinstance(text, str):
        text = ""

    text = cleaning_pipeline.step_normalize_whitespace(text)
    text = cleaning_pipeline.step_normalize_unicode_punct(text)
    text = cleaning_pipeline.step_remove_html(text)
    text = cleaning_pipeline.step_remove_urls(text)
    text = cleaning_pipeline.step_remove_mentions(text)
    text = cleaning_pipeline.step_remove_hashtags(text)
    text = cleaning_pipeline.step_demojize(text)
    text = cleaning_pipeline.step_expand_abbreviations(text)
    text = cleaning_pipeline.step_expand_contractions(text)
    text = cleaning_pipeline.step_remove_numbers(text)
    text = cleaning_pipeline.step_remove_punct(text)
    text = cleaning_pipeline.step_lowercase(text)
    
    stopword_set = set(stopwords.words('english'))
    text = cleaning_pipeline.step_remove_stopwords(text, stopword_set)
    text = cleaning_pipeline.step_normalize_whitespace(text)
    
    tokens = cleaning_pipeline.step_tokenize(text)
    tokens = cleaning_pipeline.step_filter_tokens(tokens)
    
    lemmatizer = WordNetLemmatizer()
    tokens = cleaning_pipeline.step_lemmatize(tokens, lemmatizer)
    
    return " ".join(tokens)

# -------------------------------------------------------------
# 2. Initialization: Load Saved Models via Joblib
# -------------------------------------------------------------
print("[INFO] Downloading/Loading GloVe model (glove-twitter-25)...")
glove = api.load("glove-twitter-25")

print("[INFO] Loading saved models and transformers...")
try:
    gnb = joblib.load("models/gnb_glove_pca_model.pkl")
    pca = joblib.load("models/glove_pca_transformer.pkl")
    le = joblib.load("models/label_encoder.pkl")
    print("[INFO] All models loaded successfully!")
# Catch exact FileNotFoundError or fallback properly so we print exactly what caused the crash
except Exception as e:
    import os
    print(f"[ERROR] Loading failed: {e}")
    print(f"[ERROR] Current working directory is: {os.getcwd()}")
    print("[ERROR] Ensure you have run 'NaiveBayes_schema2.py' first!")
    gnb, pca, le = None, None, None

# -------------------------------------------------------------
# 3. API Endpoints
# -------------------------------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    if gnb is None or pca is None:
        return jsonify({"error": "Models are not loaded. Ensure pickle files exist."}), 500
        
    data = request.get_json(force=True)
    text = data.get("text", "")
    
    if not text:
        return jsonify({"error": "No text provided"}), 400

    # 1. Clean Text via Custom Pipeline
    cleaned = clean_text(text)
    
    # 2. Get GloVe Vectors via raw gensim model
    words = cleaned.split()
    vecs = [glove[w] for w in words if w in glove]
    
    if len(vecs) == 0:
        vec_final = np.zeros(glove.vector_size)
    else:
        vec_final = np.mean(vecs, axis=0)
    
    # 3. PCA Transform (requires 2D array, so we wrap it in an extra list bracket)
    vec_pca = pca.transform([vec_final])
    
    # 4. Predict using GaussianNB
    pred_idx = gnb.predict(vec_pca)[0]
    probas = gnb.predict_proba(vec_pca)[0]
    
    pred_class = le.inverse_transform([pred_idx])[0]
    confidence = float(np.max(probas))
    
    return jsonify({
        "sentiment": str(pred_class),
        "confidence": round(confidence, 2),
        "cleaned_text_used": cleaned
    })

if __name__ == '__main__':
    # Run API on port 5000
    app.run(debug=True, host='127.0.0.1', port=5000)
