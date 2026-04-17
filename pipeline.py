import argparse
import re
import string
import sys
import pandas as pd
import nltk
import emoji
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Translation / language-detection — imported lazily inside the step function
# so the rest of the pipeline still works if they are not installed.
_TRANSLATION_AVAILABLE = False
try:
    from langdetect import detect, LangDetectException
    from deep_translator import GoogleTranslator
    _TRANSLATION_AVAILABLE = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# NLTK resource bootstrap (download silently if missing)
# ---------------------------------------------------------------------------

def _ensure_nltk_resources():
    resources = {
        "corpora/stopwords":                     "stopwords",
        "tokenizers/punkt_tab":                  "punkt_tab",
        "corpora/wordnet":                       "wordnet",
        "corpora/omw-1.4":                       "omw-1.4",
        "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
    }
    for path, pkg in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                # No network or download failed — if the resource is already on disk
                # from a previous run the pipeline will still work fine.
                pass


# ---------------------------------------------------------------------------
# Category keywords for review tagging
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS = {
    "gameplay":    [
        "gameplay", "mechanic", "control", "level", "mission", "quest", "play",
        "fun", "boring", "combat", "fight", "battle", "skill", "difficulty",
        "weapon", "map", "mode", "multiplayer", "singleplayer", "co-op", "coop",
        "pvp", "pve", "grind", "grinding", "loot", "upgrade", "unlock", "ability",
        "class", "build", "boss", "enemy", "ai", "stealth", "parkour", "combo",
        "move", "counter", "block", "dodge", "attack", "defend", "strategy",
        "tactical", "challenge", "reward", "progression", "tutorial", "mechanic",
        "objective", "checkpoint", "respawn", "krypt", "tower", "arcade",
        "fatality", "brutality", "finisher", "kombat", "match", "round",
        "assassin", "odyssey", "shadow", "samurai", "shinobi", "heist",
    ],
    "graphics":    [
        "graphic", "visual", "art", "texture", "resolution", "look", "design",
        "beautiful", "color", "animation", "engine", "cutscene", "frame", "fps",
        "stunning", "gorgeous", "ugly", "realistic", "render", "detail",
        "lighting", "shadow", "model", "environment", "scenery", "landscape",
        "cinematic", "style", "artistic", "photorealistic", "pixel",
    ],
    "story":       [
        "story", "narrative", "plot", "character", "dialog", "ending", "lore",
        "world", "immersive", "written", "campaign", "prologue", "chapter",
        "protagonist", "villain", "npc", "quest line", "cutscene", "dialogue",
        "choice", "decision", "branching", "timeline", "sequel", "prequel",
        "universe", "ancient", "mythology", "history", "era", "japan", "greece",
        "rome", "multiverse", "reboot", "DLC story", "expansion", "act",
        "relationship", "romance", "betrayal", "twist", "reveal",
    ],
    "performance": [
        "lag", "fps", "frame", "crash", "bug", "glitch", "optimization",
        "loading", "server", "connection", "stuttering", "freeze", "error",
        "stutter", "drop", "spike", "latency", "ping", "disconnect", "timeout",
        "patch", "update", "fix", "broken", "unplayable", "terrible", "issue",
        "problem", "unstable", "stable", "smooth", "fast", "slow", "heavy",
        "memory", "cpu", "gpu", "ram", "pc", "console", "port", "porting",
        "resolution drop", "anti-cheat", "always online", "drm",
    ],
    "audio":       [
        "sound", "music", "soundtrack", "audio", "voice", "effect", "loud",
        "quiet", "sfx", "mixing", "score", "theme", "song", "track", "bgm",
        "ambient", "immersive audio", "voice acting", "dubbing", "subtitles",
        "narrator", "dialogue audio", "silence",
    ],
    "value":       [
        "price", "worth", "money", "dlc", "content", "value", "buy", "cheap",
        "expensive", "refund", "microtransaction", "season pass", "cost",
        "paid", "free", "sale", "discount", "full price", "overpriced",
        "underpriced", "wallet", "purchase", "recommend", "not recommend",
        "waste", "investment", "hours", "playtime", "replayability", "replay",
        "endgame", "end game", "complete", "completion", "100%",
    ],
}


# ===========================================================================
# CLEANING FUNCTIONS  (each step is an independent function)
# ===========================================================================

# Steam uses ♥ (U+2665) repeatedly as a profanity censor — remove before demojize
_STEAM_CENSOR_RE = re.compile(r'[\u2665\u2660\u2663\u2666]+')
# After demojize, :emoji_name: tokens → readable words (remove colons, spaces for underscores)
_DEMOJIZE_TOKEN_RE = re.compile(r':([a-zA-Z0-9_]+):')

# Unicode → ASCII punctuation normalization map
_UNICODE_PUNCT_MAP = str.maketrans({
    '\u2018': "'",   # left single quotation mark
    '\u2019': "'",   # right single quotation mark  ← main culprit for ['i',"'","m"]
    '\u201c': '"',   # left double quotation mark
    '\u201d': '"',   # right double quotation mark
    '\u2013': ' ',   # en dash
    '\u2014': ' ',   # em dash
    '\u2026': ' ',   # ellipsis
    '\u2022': ' ',   # bullet
    '\u00b7': ' ',   # middle dot
    '\u2665': ' ',   # ♥ Steam censor
    '\u2660': ' ',   # ♠ Steam censor
    '\u2663': ' ',   # ♣ Steam censor
    '\u2666': ' ',   # ♦ Steam censor
})

# Hyphens between word characters → should become spaces, not vanish
_HYPHEN_BETWEEN_WORDS_RE = re.compile(r'(?<=\w)-(?=\w)')

# Contractions dictionary (lowercase keys, both straight and curly apostrophe handled)
CONTRACTIONS = {
    "i'm": "i am",       "i've": "i have",     "i'll": "i will",    "i'd": "i would",
    "you're": "you are", "you've": "you have",  "you'll": "you will", "you'd": "you would",
    "he's": "he is",     "he'll": "he will",    "he'd": "he would",
    "she's": "she is",   "she'll": "she will",  "she'd": "she would",
    "it's": "it is",     "it'll": "it will",    "it'd": "it would",
    "we're": "we are",   "we've": "we have",    "we'll": "we will",   "we'd": "we would",
    "they're": "they are", "they've": "they have", "they'll": "they will", "they'd": "they would",
    "that's": "that is",  "there's": "there is",  "who's": "who is",
    "what's": "what is",  "how's": "how is",      "when's": "when is",  "where's": "where is",
    "don't": "do not",    "doesn't": "does not",  "didn't": "did not",
    "won't": "will not",  "wouldn't": "would not", "can't": "cannot",
    "couldn't": "could not", "shouldn't": "should not", "mustn't": "must not",
    "isn't": "is not",   "aren't": "are not",   "wasn't": "was not",  "weren't": "were not",
    "haven't": "have not", "hasn't": "has not",  "hadn't": "had not",
    "let's": "let us",   "who've": "who have",  "ain't": "is not",
    "y'all": "you all",  "gonna": "going to",   "wanna": "want to",
    "gotta": "got to",   "kinda": "kind of",    "sorta": "sort of",
    "dunno": "do not know", "lemme": "let me",   "'cause": "because",  "cuz": "because",
    "it's": "it is",     "he's": "he is",       "she's": "she is",
}
# Regex that matches all contractions (longest first, handles both ' and ')
_CONTRA_RE = re.compile(
    r'\b(' + '|'.join(
        re.escape(k).replace("'", "[\u2019']") for k in sorted(CONTRACTIONS, key=len, reverse=True)
    ) + r')\b',
    re.IGNORECASE,
)


def step_demojize(text: str) -> str:
    """Remove Steam censor chars, convert emoji to readable words, clean up artifacts."""
    # Strip Steam profanity-censor characters (♥♥♥♥ etc.) before demojizing
    text = _STEAM_CENSOR_RE.sub(' ', text)
    # Convert real emojis to :name: form
    text = emoji.demojize(text)
    # Replace :emoji_name: → "emoji name" (prevents punct-removal from merging them)
    text = _DEMOJIZE_TOKEN_RE.sub(lambda m: m.group(1).replace('_', ' '), text)
    return text


def step_remove_mentions(text: str) -> str:
    """Remove @username mentions."""
    return re.sub(r"@\w+", "", text)


def step_remove_hashtags(text: str) -> str:
    """Remove #hashtag tokens."""
    return re.sub(r"#\w+", "", text)


def step_remove_urls(text: str) -> str:
    """Remove HTTP/HTTPS URLs and bare www.* addresses."""
    return re.compile(r"https?://\S+|www\.\S+").sub("", text)


def step_remove_html(text: str) -> str:
    """Strip HTML/XML tags."""
    return re.compile(r"<.*?>").sub("", text)


def step_remove_numbers(text: str) -> str:
    """Remove all digit sequences."""
    return re.compile(r"\d+").sub("", text)


def step_remove_punct(text: str) -> str:
    """Replace hyphenated-compounds with spaces, then strip all punctuation."""
    # Split hyphenated words into separate tokens (arcade-style → arcade style)
    text = _HYPHEN_BETWEEN_WORDS_RE.sub(' ', text)
    # Remove ASCII punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove any remaining non-ASCII, non-word, non-space characters
    text = re.sub(r'[^\w\s]', ' ', text)
    return text


def step_lowercase(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()


def step_remove_stopwords(text: str, stopword_set: set) -> str:
    """Remove common English stopwords."""
    return " ".join(w for w in text.split() if w not in stopword_set)


def step_normalize_whitespace(text: str) -> str:
    """Replace line endings / tabs with space and collapse multiple spaces."""
    text = re.sub(r'[\r\n\t]+', ' ', text)
    return re.sub(r' {2,}', ' ', text).strip()


def step_normalize_unicode_punct(text: str) -> str:
    """Normalize Unicode punctuation to ASCII equivalents before further cleaning."""
    return text.translate(_UNICODE_PUNCT_MAP)


# ---------------------------------------------------------------------------
# Gaming / internet abbreviations
# ---------------------------------------------------------------------------

GAMING_ABBREVIATIONS = {
    # Knowledge / opinion
    "idk":   "i do not know",
    "imo":   "in my opinion",
    "imho":  "in my humble opinion",
    "irl":   "in real life",
    "tbh":   "to be honest",
    "ngl":   "not going to lie",
    "fwiw":  "for what it is worth",
    "afaik": "as far as i know",
    "tl;dr": "too long did not read",
    "tldr":  "too long did not read",
    "iirc":  "if i recall correctly",
    "afaict":"as far as i can tell",
    # Reactions / emotions
    "lol":   "laughing out loud",
    "lmao":  "laughing my ass off",
    "lmfao": "laughing my freaking ass off",
    "rofl":  "rolling on the floor laughing",
    "omg":   "oh my god",
    "omfg":  "oh my freaking god",
    "wtf":   "what the heck",
    "wth":   "what the heck",
    "smh":   "shaking my head",
    "ffs":   "for goodness sake",
    "fml":   "this ruined my day",
    "rip":   "rest in peace",
    "gg":    "good game",
    "ggwp":  "good game well played",
    "wp":    "well played",
    "gl":    "good luck",
    "glhf":  "good luck have fun",
    "hf":    "have fun",
    "gj":    "good job",
    "ez":    "easy",
    "rekt":  "wrecked",
    "rng":   "random number generator",
    # Communication shortcuts
    "nvm":   "never mind",
    "imo":   "in my opinion",
    "btw":   "by the way",
    "fyi":   "for your information",
    "iirc":  "if i recall correctly",
    "afk":   "away from keyboard",
    "brb":   "be right back",
    "bbl":   "be back later",
    "ttyl":  "talk to you later",
    "np":    "no problem",
    "yw":    "you are welcome",
    "ty":    "thank you",
    "thx":   "thanks",
    "pls":   "please",
    "plz":   "please",
    "u":     "you",
    "ur":    "your",
    "r":     "are",
    "b4":    "before",
    "2":     "to",
    "4":     "for",
    "cya":   "see you",
    "w/":    "with",
    "w/o":   "without",
    # Game-specific
    "pvp":   "player versus player",
    "pve":   "player versus environment",
    "npc":   "non playable character",
    "op":    "overpowered",
    "nerf":  "weaken",
    "buff":  "strengthen",
    "meta":  "most effective tactic available",
    "fps":   "frames per second",
    "rpg":   "role playing game",
    "mmo":   "massively multiplayer online",
    "mmorpg":"massively multiplayer online role playing game",
    "dlc":   "downloadable content",
    "hud":   "heads up display",
    "ui":    "user interface",
    "ai":    "artificial intelligence",
    "hp":    "health points",
    "mp":    "mana points",
    "xp":    "experience points",
    "aoe":   "area of effect",
    "cc":    "crowd control",
    "cd":    "cooldown",
    "afk":   "away from keyboard",
    "lfg":   "looking for group",
    "gg":    "good game",
    "noob":  "beginner",
    "n00b":  "beginner",
    "tryhard":"someone who tries very hard",
    "p2w":   "pay to win",
    "f2p":   "free to play",
    "aaa":   "triple a",
    # Sentiment / quality
    "goat":  "greatest of all time",
    "oat":   "of all time",
    "af":    "very",
    "imo":   "in my opinion",
    "nah":   "no",
    "yea":   "yes",
    "yep":   "yes",
    "nope":  "no",
    "legit": "legitimate",
    "lit":   "excellent",
    "fire":  "excellent",
    "trash": "terrible",
    "garbage":"terrible",
    "mid":   "mediocre",
    "meh":   "mediocre",
    "overhyped":"over hyped",
}

# Build a regex that matches whole-word abbreviations (longest first to avoid
# partial matches, e.g. "lmfao" before "lmao").
_ABBREV_RE = re.compile(
    r'(?<![\w/])(' +
    '|'.join(re.escape(k) for k in sorted(GAMING_ABBREVIATIONS, key=len, reverse=True)) +
    r')(?![\w/])',
    re.IGNORECASE,
)


def step_expand_abbreviations(text: str) -> str:
    """Replace common gaming / internet abbreviations with their full forms."""
    return _ABBREV_RE.sub(
        lambda m: GAMING_ABBREVIATIONS[m.group(0).lower()], text
    )


def step_expand_contractions(text: str) -> str:
    """Expand English contractions so they clean and tokenize correctly."""
    def _replace(match):
        token = match.group(0).lower().replace('\u2019', "'")
        return CONTRACTIONS.get(token, match.group(0))
    return _CONTRA_RE.sub(_replace, text)


def step_filter_tokens(tokens: list) -> list:
    """Remove empty, single-character (except 'a'/'i'), and non-alphabetic tokens."""
    result = []
    for t in tokens:
        if not t:
            continue
        if not any(c.isalpha() for c in t):   # skip pure-digit / punct tokens
            continue
        if len(t) == 1 and t not in ('a', 'i'):  # skip lone letters
            continue
        result.append(t)
    return result


def _nltk_pos_to_wordnet(nltk_pos: str) -> str:
    """Map an NLTK POS tag to the corresponding WordNet POS constant."""
    if nltk_pos.startswith('J'):
        return wordnet.ADJ
    if nltk_pos.startswith('V'):
        return wordnet.VERB
    if nltk_pos.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN   # default — also covers nouns starting with 'N'


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

# Matches any character outside the basic ASCII range (Cyrillic, CJK, Arabic, etc.)
_NON_ASCII_RE = re.compile(r'[^\x00-\x7F]')


def step_translate_to_english(text: str) -> str:
    """
    Detect the language of *text* and translate it to English when it is not
    already English.  Returns the original text if:
      - the library is not installed
      - the text is too short to detect reliably (< 10 chars)
      - detection or translation fails for any reason
    Also translates whenever non-ASCII characters are present (e.g. mixed
    Japanese/English text that langdetect wrongly classifies as English).
    """
    if not _TRANSLATION_AVAILABLE:
        return text
    if not isinstance(text, str) or len(text.strip()) < 10:
        return text

    has_non_ascii = bool(_NON_ASCII_RE.search(text))

    try:
        lang = detect(text)
    except Exception:
        lang = 'unknown'

    # Skip translation only when langdetect is confident it's English AND
    # there are no non-ASCII characters in the text.
    if lang == 'en' and not has_non_ascii:
        return text

    try:
        translated = GoogleTranslator(source='auto', target='en').translate(text)
        return translated if translated else text
    except Exception:
        return text


def step_fix_spelling(text: str) -> str:
    """
    Correct spelling using TextBlob.
    Requires: pip install textblob
    """
    try:
        from textblob import TextBlob
    except ImportError:
        print(
            "[WARNING] textblob is not installed. Skipping spell correction.\n"
            "          Install it with: pip install textblob",
            file=sys.stderr,
        )
        return text
    return str(TextBlob(text).correct())


def step_tokenize(text: str) -> list:
    """Tokenize text into a list of word tokens using NLTK's word_tokenize."""
    return word_tokenize(text)


def step_lemmatize(tokens: list, lemmatizer: WordNetLemmatizer) -> list:
    """Reduce each token to its base form using POS-aware lemmatization.

    Without POS tags, WordNetLemmatizer defaults to NOUN, which causes
    verb forms like 'has' → 'ha' (wrong).  Passing the correct POS fixes this.
    """
    if not tokens:
        return tokens
    tagged = pos_tag(tokens)
    return [lemmatizer.lemmatize(tok, pos=_nltk_pos_to_wordnet(pos)) for tok, pos in tagged]


def step_extract_tags(text: str) -> str:
    """
    Assign a single category tag to the review based on dominant keyword group.
    Returns one of: gameplay | graphics | story | performance | audio | value | general
    """
    text_lower = text.lower()
    scores = {
        cat: sum(1 for kw in kws if kw in text_lower)
        for cat, kws in CATEGORY_KEYWORDS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"


# ===========================================================================
# PIPELINE ORCHESTRATOR
# ===========================================================================

def run_pipeline(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """
    Apply the selected cleaning steps to the 'Review' column of *df*.
    Adds new columns: Cleaned_Review, Tokens, Lemmatized_Tokens,
                      Lemmatized_Review, Category_Tag (as applicable).
    """
    _ensure_nltk_resources()

    # Work on a copy so the raw data is never mutated
    df = df.copy()

    # Initialise helpers lazily
    # BUG FIX: stopword_set must also be populated when --all is passed
    stopword_set = set(stopwords.words("english")) if (args.remove_stopwords or args.all) else set()
    lemmatizer   = WordNetLemmatizer() if (args.lemmatize or args.all) else None

    def process_text(text):
        if not isinstance(text, str):
            text = ""

        # 1. Normalize whitespace first (\r\n → space, collapse spaces)
        text = step_normalize_whitespace(text)
        # 2. Strip/replace Unicode punctuation (smart quotes, Steam ♥♥♥, em-dashes)
        text = step_normalize_unicode_punct(text)
        if args.remove_html     or args.all: text = step_remove_html(text)
        if args.remove_urls     or args.all: text = step_remove_urls(text)
        if args.remove_mentions or args.all: text = step_remove_mentions(text)
        if args.remove_hashtags or args.all: text = step_remove_hashtags(text)
        if args.demojize        or args.all: text = step_demojize(text)
        # 3a. Expand gaming/internet abbreviations (idk → i do not know)
        if args.expand_abbrevs or args.all: text = step_expand_abbreviations(text)
        # 3b. Expand contractions BEFORE punctuation removal (i'm → i am)
        if args.expand_contractions or args.all: text = step_expand_contractions(text)
        if args.remove_numbers  or args.all: text = step_remove_numbers(text)
        # 4. Remove punctuation — hyphens become spaces, rest removed
        if args.remove_punct    or args.all: text = step_remove_punct(text)
        if args.lowercase       or args.all: text = step_lowercase(text)
        if args.fix_spelling                : text = step_fix_spelling(text)
        if args.remove_stopwords or args.all: text = step_remove_stopwords(text, stopword_set)

        # Final whitespace pass
        text = step_normalize_whitespace(text)
        return text

    # Translation runs on RAW text before any cleaning so the translator
    # receives the richest possible input for language detection.
    if args.translate or args.all:
        if not _TRANSLATION_AVAILABLE:
            print("[WARNING] deep-translator / langdetect not installed. "
                  "Skipping translation. Install with: "
                  "pip install deep-translator langdetect", file=sys.stderr)
        else:
            print("[INFO] Detecting languages and translating non-English reviews …")
            df["Review"] = df["Review"].apply(step_translate_to_english)

    print("[INFO] Applying text cleaning …")
    df["Cleaned_Review"] = df["Review"].apply(process_text)

    if args.tokenize or args.lemmatize or args.all:
        print("[INFO] Tokenizing …")
        df["Tokens"] = df["Cleaned_Review"].apply(step_tokenize)
        # Filter out punct-only tokens, single chars, etc.
        df["Tokens"] = df["Tokens"].apply(step_filter_tokens)

    if args.lemmatize or args.all:
        print("[INFO] Lemmatizing …")
        df["Lemmatized_Tokens"] = df["Tokens"].apply(
            lambda toks: step_lemmatize(toks, lemmatizer)
        )
        df["Lemmatized_Review"] = df["Lemmatized_Tokens"].apply(
            lambda toks: " ".join(toks)
        )

    if args.extract_tags or args.all:
        print("[INFO] Extracting category tags …")
        source_col = "Lemmatized_Review" if "Lemmatized_Review" in df.columns else "Cleaned_Review"
        df["Category_Tag"] = df[source_col].apply(step_extract_tags)

    return df


# ===========================================================================
# ARGUMENT PARSER
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline.py",
        description="Configurable text preprocessing pipeline for gaming reviews.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # I/O
    parser.add_argument(
        "--input", required=True,
        help="Path to input CSV file. Must contain a 'Review' column.",
    )
    parser.add_argument(
        "--output", default="cleaned_output.csv",
        help="Path for the output CSV file (default: cleaned_output.csv).",
    )
    parser.add_argument(
        "--review_col", default="Review",
        help="Name of the column containing raw review text (default: Review).",
    )

    # ── Convenience flag ────────────────────────────────────────────────────
    parser.add_argument(
        "--all", action="store_true", default=False,
        help="Enable ALL cleaning steps (overrides individual flags).",
    )

    # ── Individual cleaning flags (all default False) ────────────────────────
    parser.add_argument("--demojize",         action="store_true", default=False,
                        help="Convert emojis to their text representation.")
    parser.add_argument("--remove_mentions",  action="store_true", default=False,
                        help="Remove @username mentions.")
    parser.add_argument("--remove_hashtags",  action="store_true", default=False,
                        help="Remove #hashtag tokens.")
    parser.add_argument("--remove_urls",      action="store_true", default=False,
                        help="Remove HTTP/HTTPS URLs.")
    parser.add_argument("--remove_html",      action="store_true", default=False,
                        help="Strip HTML tags.")
    parser.add_argument("--remove_numbers",   action="store_true", default=False,
                        help="Remove digit sequences.")
    parser.add_argument("--remove_punct",     action="store_true", default=False,
                        help="Remove punctuation.")
    parser.add_argument("--lowercase",        action="store_true", default=False,
                        help="Convert text to lowercase.")
    parser.add_argument("--expand_abbrevs",     action="store_true", default=False,
                        help="Expand gaming/internet abbreviations (e.g. idk → i do not know, gg → good game).")
    parser.add_argument("--expand_contractions", action="store_true", default=False,
                        help="Expand contractions (e.g. don't → do not, it's → it is).")
    parser.add_argument("--remove_stopwords", action="store_true", default=False,
                        help="Remove common English stopwords.")
    parser.add_argument("--fix_spelling",     action="store_true", default=False,
                        help="Correct spelling (requires: pip install textblob).")
    parser.add_argument("--tokenize",         action="store_true", default=False,
                        help="Tokenize cleaned text into word lists.")
    parser.add_argument("--lemmatize",        action="store_true", default=False,
                        help="Lemmatize tokens to base forms (implies --tokenize).")
    parser.add_argument("--extract_tags",     action="store_true", default=False,
                        help="Assign a category tag to each review (gameplay / graphics / story / …).")
    parser.add_argument("--translate",         action="store_true", default=False,
                        help="Translate non-English reviews to English before cleaning "
                             "(requires: pip install deep-translator langdetect).")
    parser.add_argument("--analyse",           action="store_true", default=False,
                        help="Print a sentiment-analysis suitability report after processing.")

    return parser


# ===========================================================================
# SENTIMENT ANALYSIS SUITABILITY REPORT
# ===========================================================================

def _sentiment_suitability_report(df: pd.DataFrame) -> None:
    """
    Analyse the cleaned output and print a detailed suitability report for
    downstream sentiment analysis.  Checks cover:
      1. Dataset size
      2. Label balance  (Recommended True/False)
      3. Review length distribution
      4. Empty / very-short review rate
      5. Language homogeneity (if langdetect available)
      6. Vocabulary richness (type-token ratio)
      7. Overall verdict with actionable recommendations
    """
    sep = "=" * 65

    text_col = "Lemmatized_Review" if "Lemmatized_Review" in df.columns else "Cleaned_Review"
    reviews  = df[text_col].fillna("").astype(str)
    lengths  = reviews.str.split().apply(len)

    print(f"\n{sep}")
    print("  SENTIMENT ANALYSIS SUITABILITY REPORT")
    print(sep)

    # ── 1. Dataset size ──────────────────────────────────────────────────────
    n = len(df)
    print(f"\n[1] Dataset size: {n:,} reviews")
    if n < 200:
        print("    ⚠  Small dataset — consider gathering more reviews for robust training.")
    elif n < 1000:
        print("    ✓  Adequate for prototyping; 1 000+ recommended for production models.")
    else:
        print("    ✓  Good dataset size.")

    # ── 2. Label balance ─────────────────────────────────────────────────────
    print(f"\n[2] Label balance (Recommended column):")
    if "Recommended" in df.columns:
        vc = df["Recommended"].value_counts(normalize=True) * 100
        for label, pct in vc.items():
            print(f"    {str(label):<8} {pct:5.1f}%")
        ratio = vc.max() / vc.min() if vc.min() > 0 else float("inf")
        if ratio > 3:
            print(f"    ⚠  Imbalanced labels (ratio {ratio:.1f}x). "
                  "Use oversampling / class weights.")
        else:
            print("    ✓  Labels are reasonably balanced.")
    else:
        print("    ⚠  No 'Recommended' column found — no sentiment label to train on.")

    # ── 3. Review length distribution ────────────────────────────────────────
    print(f"\n[3] Token length distribution (after cleaning):")
    print(f"    Mean   : {lengths.mean():.1f} tokens")
    print(f"    Median : {lengths.median():.1f} tokens")
    print(f"    Min    : {lengths.min()}")
    print(f"    Max    : {lengths.max()}")
    if lengths.median() < 5:
        print("    ⚠  Median review is very short — many reviews may carry little signal.")
    else:
        print("    ✓  Review lengths provide sufficient context for sentiment models.")

    # ── 4. Empty / very-short review rate ────────────────────────────────────
    empty       = (lengths == 0).sum()
    very_short  = (lengths <= 2).sum()
    print(f"\n[4] Content quality:")
    print(f"    Empty reviews      : {empty}  ({empty/n*100:.1f}%)")
    print(f"    ≤2 token reviews   : {very_short}  ({very_short/n*100:.1f}%)")
    if very_short / n > 0.20:
        print("    ⚠  >20% of reviews are too short — filter them before training.")
    else:
        print("    ✓  Low rate of uninformative reviews.")

    # ── 5. Language homogeneity ───────────────────────────────────────────────
    print(f"\n[5] Language check (sample of up to 100 reviews):")
    if _TRANSLATION_AVAILABLE:
        sample = reviews[lengths > 5].sample(min(100, (lengths > 5).sum()), random_state=42)
        lang_counts: dict = {}
        for txt in sample:
            try:
                from langdetect import detect, LangDetectException
                lang = detect(txt)
            except Exception:
                lang = "unknown"
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
        top = sorted(lang_counts.items(), key=lambda x: -x[1])[:5]
        for lang, cnt in top:
            print(f"    {lang:<10} {cnt:>4} ({cnt/len(sample)*100:.1f}%)")
        non_en = sum(v for k, v in lang_counts.items() if k != "en")
        if non_en / len(sample) > 0.05:
            print(f"    ⚠  {non_en/len(sample)*100:.1f}% non-English detected. "
                  "Re-run with --translate to normalise.")
        else:
            print("    ✓  Dataset is predominantly English.")
    else:
        print("    ⚠  langdetect not installed — skipping language check.")
        print("       Install with: pip install langdetect")

    # ── 6. Vocabulary richness (type-token ratio) ─────────────────────────────
    all_tokens = " ".join(reviews).split()
    ttr = len(set(all_tokens)) / len(all_tokens) if all_tokens else 0
    print(f"\n[6] Vocabulary richness:")
    print(f"    Total tokens  : {len(all_tokens):,}")
    print(f"    Unique tokens : {len(set(all_tokens)):,}")
    print(f"    Type-Token Ratio (TTR) : {ttr:.3f}")
    if ttr < 0.05:
        print("    ⚠  Low TTR — high repetition; may limit model generalisation.")
    else:
        print("    ✓  Healthy vocabulary diversity.")

    # ── 7. Overall verdict ───────────────────────────────────────────────────
    print(f"\n[7] Overall verdict:")
    issues = []
    if n < 500:
        issues.append("dataset is small (< 500 rows)")
    if "Recommended" not in df.columns:
        issues.append("no sentiment label column")
    if very_short / n > 0.20:
        issues.append("high rate of very-short reviews (> 20%)")

    if not issues:
        print("    ✅  Data is SUITABLE for sentiment analysis.")
        print("    Recommended next steps:")
        print("       • Map Recommended → 1/0 as the target label")
        print("       • Apply TF-IDF or word embeddings (Word2Vec / BERT)")
        print("       • Train a classifier (Logistic Regression, SVM, or fine-tuned BERT)")
    else:
        print("    ⚠  Data is PARTIALLY suitable. Issues found:")
        for i in issues:
            print(f"       - {i}")
        print("    Address the issues above before training a production model.")

    print(f"\n{sep}\n")


# ===========================================================================
# ENTRY POINT
# ===========================================================================

def main():
    parser = build_parser()
    args   = parser.parse_args()

    # Validate that at least one step is requested
    flags = [
        args.all, args.demojize, args.remove_mentions, args.remove_hashtags,
        args.remove_urls, args.remove_html, args.remove_numbers, args.remove_punct,
        args.lowercase, args.remove_stopwords, args.fix_spelling, args.expand_contractions,
        args.expand_abbrevs, args.tokenize, args.lemmatize, args.extract_tags,
        args.translate, args.analyse,
    ]
    if not any(flags):
        parser.error(
            "No cleaning step selected. Pass at least one flag (e.g. --lowercase) "
            "or use --all to apply every step."
        )

    # Load data
    print(f"[INFO] Loading data from: {args.input}")
    try:
        df = pd.read_csv(args.input)
    except FileNotFoundError:
        sys.exit(f"[ERROR] Input file not found: {args.input}")

    if args.review_col not in df.columns:
        sys.exit(
            f"[ERROR] Column '{args.review_col}' not found in {args.input}.\n"
            f"        Available columns: {list(df.columns)}"
        )

    # Rename if user specified a different column name
    if args.review_col != "Review":
        df = df.rename(columns={args.review_col: "Review"})

    # Replace raw Steam Author IDs with sequential integers (1, 2, 3, …)
    unique_authors = df["Author"].astype(str).unique()
    author_id_map  = {old_id: i + 1 for i, old_id in enumerate(unique_authors)}
    df["Author"]   = df["Author"].astype(str).map(author_id_map)

    # Fill missing reviews based on the Recommended label
    df.loc[df["Review"].isnull() & (df["Recommended"] == True),  "Review"] = "good"
    df.loc[df["Review"].isnull() & (df["Recommended"] == False), "Review"] = "bad"

    print(f"[INFO] Loaded {len(df):,} rows.")

    # Run pipeline
    df_cleaned = run_pipeline(df, args)

    # Backfill reviews that became empty AFTER cleaning (e.g. single-char reviews
    # that were filtered out by step_filter_tokens). Use the sentiment label as a
    # minimal placeholder so downstream models always have a non-empty input.
    empty_mask = df_cleaned["Cleaned_Review"].fillna("").str.strip() == ""
    df_cleaned.loc[empty_mask & (df_cleaned["Recommended"] == True),  "Cleaned_Review"] = "good"
    df_cleaned.loc[empty_mask & (df_cleaned["Recommended"] == False), "Cleaned_Review"] = "bad"

    # Drop the raw Review column — Cleaned_Review is the authoritative text column
    df_cleaned = df_cleaned.drop(columns=["Review"], errors="ignore")

    # Save results
    df_cleaned.to_csv(args.output, index=False)
    print(f"[INFO] Saved {len(df_cleaned):,} rows → {args.output}")
    print(f"[INFO] Output columns: {list(df_cleaned.columns)}")

    if args.analyse or args.all:
        _sentiment_suitability_report(df_cleaned)


if __name__ == "__main__":
    main()
