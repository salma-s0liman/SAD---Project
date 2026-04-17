# Social Data Analytics Project Processing & Explanation

## 1. The Dataset (`All_Steam_reviews.csv`)
**What it is:** 
This dataset contains a collection of user reviews scraped directly from the Steam gaming platform. Each row represents a single user's feedback for a particular game. 
**Key components generally found in such datasets:**
- **Author/User ID:** The user who published the review.
- **Review Text:** The actual textual feedback submitted by the user.
- **Recommended Label:** A boolean/flag (e.g., `True` or `False`) indicating whether the user ultimately recommends the game. 
- **Playtime:** How many hours the player spent in the game.
- **Game Name:** The title of the game being reviewed.

**How we treat it to understand it:**
Raw scraped text is extremely noisy. Gamers use slang (e.g., "gg", "idk"), repeat punctuation (e.g., "!!!!"), add emojis, swear (which Steam censors with "♥♥♥"), and often introduce spelling mistakes. Before any meaningful sentiment or statistical analysis can be safely performed, the dataset requires an extensive NLP (Natural Language Processing) text-cleaning pipeline to extract the actual vocabulary features.

---

## 2. Task 2: Data Preprocessing Pipeline (`pipeline.py`)
**What Task 2 is about:**
Task 2's main objective is to design a configurable Text Preprocessing Pipeline that cleans the raw `All_Steam_reviews.csv` data and standardizes it into a model-ready format. 

**What is done in the Python file (`pipeline.py`):**
The script effectively builds a CLI (Command Line Interface) orchestrator that applies various step-by-step cleaning functions:
1. **Unicode/Noise Normalization:** Removes HTML, URLs, Hashtags, steam censorships (♥♥♥) and normalizes strange Unicode punctuation.
2. **Demojize:** Instead of deleting emojis, it converts them into text (e.g., 😃 becomes "smiley face").
3. **Abbreviations & Contractions:** Expands gamer terms ("idk" -> "i do not know") and grammatical contractions ("you're" -> "you are").
4. **Core NLP Processing:** Tokenizes sentences into words, removes common English stopwords (e.g., "the", "a"), and lemmatizes words to their dictionary root format (e.g., "running" -> "run", "better" -> "good").
5. **Translation & Tagging:** It has a built-in module to detect and translate non-English reviews using Google Translator. Additionally, it tags the review into discrete categories (Gameplay, Graphics, Story, etc.) based on keyword dictionaries.

**Is it correct?**
Yes! The script is robustly built. It isolates every preprocessing task into its own function, carefully leverages NLTK elements (like setting `WordNetLemmatizer` positional tags correctly instead of defaulting to Nouns), prevents null-value crashing, and even builds an advanced statistical reporting function (`_sentiment_suitability_report`) at the end. The output is successfully saved into a new file: `cleaned_data.csv`.

---

## 3. Task 3: Sentiment Analysis Pipeline
**What is required in Task 3?**
Task 3 is where we transition from "Data Cleaning" into "Data Modeling". The main requirements are divided into four stages:
1. **Ground Truth Labeling (Annotation):** Since textual reviews can be complex (e.g., sarcasm), we need human or LLM-level labels (Positive, Negative, Neutral) to use as a "Ground Truth". The requirement is to run 100-200 records through LLMs (GPT-4, Claude, Gemini, Free instances) to fetch labels based on 2-3 prompts, and then measure how much the models agree with each other using the mathematical **Fleiss' Kappa** metric. 
2. **Text Representation:** Machine Learning models don't read text; they read matrices of numbers. We must convert the cleaned text into numerical vectors using two strategies: 
   - **Bag-of-Words (CountVectorizer):** A sparse matrix counting the frequency of words.
   - **GloVe (Global Vectors):** Pre-trained dense word embeddings that capture semantic context.
3. **Lexical-Based Modelling:** Build rule-based dictionary models without machine learning algorithms. 
   - **SentiWordNet:** Utilizing the NLTK SentiWordNet network.
   - **Bing Liu:** Building a custom word-counter from scratch using positive/negative dictionaries, specifically factoring in structural negation words (e.g., reversing the score if the word "not" appears right before a positive term).
4. **Machine Learning-Based Modelling:** Train two traditional ML models utilizing the Bag-of-Words/GloVe vectors. The requested models are **Naive Bayes** and **Decision Trees**. These models must be trained across at least three different variations of the preprocessed datasets generated from Task 2 (e.g., Lemmatized version, Stopwords-Removed version, etc.).
