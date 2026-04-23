import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import sentiwordnet as swn, wordnet, opinion_lexicon
from nltk.tokenize import word_tokenize
import warnings

warnings.filterwarnings('ignore')

print("Starting Comprehensive Model Comparison...\n")

# Store results
leaderboard = []

def add_result(category, model, scheme, feature, accuracy):
    leaderboard.append({
        "Category": category,
        "Model": model,
        "Scheme": scheme,
        "Features": feature,
        "Accuracy": accuracy
    })

# ==========================================
# 1. SETUP LEXICAL MODELS
# ==========================================
print("1. Setting up Lexical Models...")

negations = ["not", "no", "never", "n't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't"]
positive_words = set(opinion_lexicon.positive())
negative_words = set(opinion_lexicon.negative())

gaming_positive_words = {"masterpiece", "sick", "addictive", "addicting", "fun", "amazing", "epic", "recommend", "recommended", "worth", "great", "awesome", "perfect", "flawless", "10/10", "love", "enjoy", "enjoyable", "good", "best", "superb", "brilliant", "outstanding", "solid", "master", "hooked"}
gaming_negative_words = {"boring", "buggy", "crash", "crashes", "unplayable", "refund", "terrible", "trash", "garbage", "p2w", "pay-to-win", "grindy", "nerfed", "broken", "worst", "hate", "stutter", "lag", "awful", "shit", "crap", "suck", "sucks", "disappointing", "ruined", "bland", "unresponsive", "broken", "glitch", "glitchy"}
intensifiers = {"very", "extremely", "incredibly", "really", "so", "super", "highly", "absolutely", "tooo"}
diminishers = {"slightly", "somewhat", "barely", "kinda", "kind", "little", "bit", "partially"}

positive_words.update(gaming_positive_words)
negative_words.update(gaming_negative_words)

def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'): return wordnet.ADJ
    elif treebank_tag.startswith('V'): return wordnet.VERB
    elif treebank_tag.startswith('N'): return wordnet.NOUN
    elif treebank_tag.startswith('R'): return wordnet.ADV
    else: return None

def predict_sentiment_swn(text):
    words = word_tokenize(str(text).lower())
    tagged_words = nltk.pos_tag(words)
    total_score = 0
    negation_window = 0
    for word, tag in tagged_words:
        if word in negations:
            negation_window = 3 
            continue
        wn_tag = get_wordnet_pos(tag)
        synsets = list(wordnet.synsets(word, pos=wn_tag)) if wn_tag else list(wordnet.synsets(word))
        if synsets:
            swn_synset = swn.senti_synset(synsets[0].name())
            score = swn_synset.pos_score() - swn_synset.neg_score()
            if negation_window > 0: score *= -1
            total_score += score
        if negation_window > 0: negation_window -= 1
    if total_score > 0.1: return "Positive"
    elif total_score < -0.1: return "Negative"
    else: return "Neutral"

def predict_sentiment_bing_liu(text):
    words = word_tokenize(str(text).lower())
    score = 0
    negation_window = 0
    modifier = 1.0
    for word in words:
        if word in negations:
            negation_window = 3
            continue
        if word in intensifiers:
            modifier = 2.0
            continue
        if word in diminishers:
            modifier = 0.5
            continue
        if word in positive_words:
            # Positive match
            word_score = 1 * modifier
            score += -word_score if negation_window > 0 else word_score
            modifier = 1.0
        elif word in negative_words:
            # Negative match
            word_score = 1 * modifier
            score += word_score if negation_window > 0 else -word_score
            modifier = 1.0
        if negation_window > 0:
            negation_window -= 1
    if score > 0.5: return "Positive"
    elif score < -0.5: return "Negative"
    else: return "Neutral"

# Run Lexical Models
print("   -> Evaluating Lexical Models on all schemes...")
for i in range(1, 4):
    scheme = f"Scheme {i}"
    filename = f"data/scheme{i}.csv"
    try:
        df = pd.read_csv(filename)
        df['ground_truth'] = df['ground_truth'].str.capitalize()
        
        df['swn'] = df['Review'].apply(predict_sentiment_swn)
        df['bing'] = df['Review'].apply(predict_sentiment_bing_liu)
        
        acc_swn = accuracy_score(df['ground_truth'], df['swn'])
        acc_bing = accuracy_score(df['ground_truth'], df['bing'])
        
        add_result("Lexical", "SentiWordNet", scheme, "Text Rules", acc_swn)
        add_result("Lexical", "Bing Liu Custom", scheme, "Text Rules", acc_bing)
    except FileNotFoundError:
        print(f"      [!] Missing {filename}")

# ==========================================
# 2. SETUP MACHINE LEARNING MODELS
# ==========================================
print("\n2. Evaluating Machine Learning Models...")
le = LabelEncoder()

ml_models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Gaussian Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

for i in range(1, 4):
    scheme = f"Scheme {i}"
    bow_file = f"data/bow_features_schema{i}.csv"
    glove_file = f"data/glove_features_schema{i}.csv"
    
    # BOW Evaluation
    try:
        df_bow = pd.read_csv(bow_file)
        if "target" in df_bow.columns:
            y = le.fit_transform(df_bow["target"].astype(str))
            X = df_bow.drop(columns=["target"]).values
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # Predict
            for name, model in ml_models.items():
                if name == "Gaussian Naive Bayes": continue # Gaussian used for dense GloVe
                model.fit(X_train, y_train)
                acc = accuracy_score(y_test, model.predict(X_test))
                add_result("Machine Learning", name, scheme, "Bag of Words", acc)
    except FileNotFoundError:
        pass

    # GLOVE Evaluation
    try:
        df_glove = pd.read_csv(glove_file)
        if "target" in df_glove.columns:
            y = le.fit_transform(df_glove["target"].astype(str))
            X = df_glove.drop(columns=["target"]).values
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # Predict
            for name, model in ml_models.items():
                if name == "Multinomial Naive Bayes": continue # MNB requires positive vals, GloVe has negatives
                model.fit(X_train, y_train)
                acc = accuracy_score(y_test, model.predict(X_test))
                add_result("Machine Learning", name, scheme, "GloVe Vectors", acc)
    except FileNotFoundError:
        pass


# ==========================================
# 3. LEADERBOARD & SELECTION
# ==========================================
print("\n" + "="*80)
print("🏆 OVERALL LEADERBOARD 🏆")
print("="*80)

results_df = pd.DataFrame(leaderboard).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)
pd.set_option('display.colheader_justify', 'left')
print(results_df.to_string())

print("\n" + "="*80)
best_model = results_df.iloc[0]
print("🎉 WINNING CONFIGURATION 🎉")
print(f"Category: {best_model['Category']}")
print(f"Model:    {best_model['Model']}")
print(f"Scheme:   {best_model['Scheme']}")
print(f"Features: {best_model['Features']}")
print(f"Score:    {best_model['Accuracy']*100:.2f}% Accuracy")
print("="*80)
