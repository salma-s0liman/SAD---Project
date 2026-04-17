# -*- coding: utf-8 -*-

import pandas as pd
import joblib
import numpy as np
import gensim.downloader as api
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.base import BaseEstimator, TransformerMixin

# Load the GloVe model once to save time
try:
    print("Loading GloVe model... please wait.")
    glove_model = api.load("glove-twitter-25")
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    glove_model = None

# Create a scikit-learn compatible transformer for GloVe to use in Flask Pipelines
class GloVeTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, model_name="glove-twitter-25"):
        self.model_name = model_name
        self.model = None

    def fit(self, X, y=None):
        if self.model is None:
            self.model = api.load(self.model_name)
        return self

    def transform(self, X):
        if self.model is None:
            self.model = api.load(self.model_name)
        
        return np.array([self._get_review_vector(text) for text in X])

    def _get_review_vector(self, review):
        words = str(review).lower().split()
        vectors = [self.model[word] for word in words if word in self.model]
        if len(vectors) == 0:
            return np.zeros(self.model.vector_size)
        return np.mean(vectors, axis=0)

def get_review_vector(review, model):
    """
    Converts a single review into a mean vector of its word embeddings.
    """
    words = str(review).lower().split()
    # Extract vectors only for words that exist in the GloVe vocabulary
    vectors = [model[word] for word in words if word in model]

    if len(vectors) == 0:
        # Return a vector of zeros if no words are found in the model
        return np.zeros(model.vector_size)

    # Calculate the average vector for the entire review
    return np.mean(vectors, axis=0)

schemas = [
    {'file': 'data/scheme1.csv', 'text_col': 'Review', 'target_col': 'ground_truth', 'name': 'schema1'},
    {'file': 'data/scheme2.csv', 'text_col': 'Review', 'target_col': 'ground_truth', 'name': 'schema2'},
    {'file': 'data/scheme3.csv', 'text_col': 'Review', 'target_col': 'ground_truth', 'name': 'schema3'}
]

for schema in schemas:
    print(f"\nProcessing {schema['name']}...")
    df = pd.read_csv(schema['file'])
    
    # Handle missing values in the review column
    reviews = df[schema['text_col']].fillna('')
    target = df[schema['target_col']].values
    
    #####################################
    # 1- Apply BOW (Bag of Words)
    #####################################
    print(f"Applying Bag of Words to {schema['name']}...")
    vectorizer = CountVectorizer()
    bow_matrix = vectorizer.fit_transform(reviews)
    
    bow_df = pd.DataFrame(bow_matrix.toarray(), columns=vectorizer.get_feature_names_out())
    # Add target column to BOW df
    bow_df['target'] = target
    
    bow_df.to_csv(f'data/bow_features_{schema["name"]}.csv', index=False)
    joblib.dump(vectorizer, f'models/bow_vectorizer_{schema["name"]}.pkl')
    print(f"BOW features for {schema['name']} saved.")
    
    #####################################
    # 2- Apply GloVe
    #####################################
    if glove_model:
        print(f"Applying GloVe to {schema['name']}...")
        df['review_vector'] = reviews.apply(lambda x: get_review_vector(x, glove_model))
        
        glove_features = pd.DataFrame(df['review_vector'].tolist())
        glove_features['target'] = target
        
        glove_features.to_csv(f'data/glove_features_{schema["name"]}.csv', index=False)
        
        # Save Scikit-Learn Pipeline compatible GloVe Transformer for Flask
        glove_transformer = GloVeTransformer()
        joblib.dump(glove_transformer, f'models/glove_transformer_{schema["name"]}.pkl')
        print(f"GloVe features & pipeline transformer for {schema['name']} saved.")
