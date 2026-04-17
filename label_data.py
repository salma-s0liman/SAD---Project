import pandas as pd
import requests
import time
import re
import os

# =========================
# Load Data
# =========================
df = pd.read_csv("Sample_200.csv").reset_index(drop=True)

TOTAL = len(df)
MODEL = "llama3"
URL = "http://localhost:11434/api/generate"
MAX_WORDS = 120
OUTPUT_FILE = "labeled_200.csv"


def truncate(text, max_words=MAX_WORDS):
    words = str(text).split()
    if len(words) > max_words:
        print(f"  ✂️ Truncated from {len(words)} → {max_words} words")
    return " ".join(words[:max_words])


# =========================
# Different Prompts
# =========================
def prompt_1(text):
    return f"""You are a balanced human annotator reviewing game reviews.

Your task: classify the sentiment as EXACTLY one of: positive, negative, neutral

Rules:
- Sarcasm or mockery (e.g. "rolling on the floor laughing" about a bad game) → negative
- Gibberish or random characters → neutral
- Mixed reviews with more complaints than praise → negative
- Reply with ONE word only. No explanation. No punctuation.

Text: {text}

Answer:"""


def prompt_2(text):
    return f"""You are a strict sentiment classifier for game reviews.

Rules:
- any complaint or criticism → negative
- any praise or satisfaction → positive
- sarcasm or irony used to mock the game → negative
- gibberish/meaningless text → neutral
- neutral ONLY if there is truly no emotional signal

Reply with ONE word only: positive, negative, or neutral
No explanation. No punctuation.

Text: {text}

Answer:"""


def prompt_3(text):
    return f"""You are an emotion-based sentiment analyzer for game reviews.

Focus on: emotional tone, sarcasm, frustration, excitement, irony.
- "rolling on the floor laughing" in a negative context = sarcasm = negative
- Random/meaningless text = neutral

Reply with ONE word only: positive, negative, or neutral
No explanation. No punctuation.

Text: {text}

Answer:"""


# =========================
# Call Ollama
# =========================
def get_label(prompt):
    try:
        response = requests.post(
            URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": 10,
                    "temperature": 0
                }
            },
            timeout=60
        )

        raw = response.json()["response"].strip().lower()
        match = re.search(r'\b(positive|negative|neutral)\b', raw)
        if match:
            return match.group(1)
        else:
            print(f"  ⚠️ Unexpected response: '{raw[:60]}' → defaulting to neutral")
            return "neutral"

    except requests.exceptions.Timeout:
        print("  ⏱️ Timeout! → returning neutral")
        return "neutral"
    except Exception as e:
        print("  ❌ Error:", e)
        return "neutral"


# =========================
# Sequential Labels
# =========================
def get_all_labels(text):
    l1 = get_label(prompt_1(text))
    time.sleep(0.2)
    l2 = get_label(prompt_2(text))
    time.sleep(0.2)
    l3 = get_label(prompt_3(text))
    return l1, l2, l3


# =========================
# Resume Support
# =========================
if os.path.exists(OUTPUT_FILE):
    df_done = pd.read_csv(OUTPUT_FILE)
    start_idx = len(df_done)
    print(f"⏩ Resuming from row {start_idx + 1}...")
else:
    start_idx = 0
    print("🆕 Starting fresh...")


# =========================
# Run Labeling
# =========================
for idx, row in enumerate(df.itertuples(), start=1):
    if idx <= start_idx:
        continue

    raw_text = str(row.Review)
    text = truncate(raw_text)

    print(f"Processing {idx}/{TOTAL}: '{raw_text[:50]}...'")

    l1, l2, l3 = get_all_labels(text)
    time.sleep(0.1)

    print(f"  → P1: {l1} | P2: {l2} | P3: {l3}")

    # احفظ الصف فوراً
    row_df = df.iloc[[idx - 1]].copy()
    row_df["label_1"] = l1
    row_df["label_2"] = l2
    row_df["label_3"] = l3

    write_header = not os.path.exists(OUTPUT_FILE)
    row_df.to_csv(OUTPUT_FILE, mode='a', header=write_header, index=False)

print(f"\nDONE ✅ Saved to {OUTPUT_FILE} ({TOTAL} samples)")