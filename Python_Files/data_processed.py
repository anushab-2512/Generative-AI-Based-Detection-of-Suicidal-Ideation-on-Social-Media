import pandas as pd
import re
import emoji
import spacy
import nltk
from nltk.corpus import stopwords

# =============================
# DOWNLOAD & LOAD RESOURCES
# =============================
nltk.download("stopwords")
nlp = spacy.load("en_core_web_sm")

# Preserve negation words (VERY IMPORTANT)
important_words = {"not", "no", "never"}
stop_words = set(stopwords.words("english")) - important_words


# =============================
# SUICIDE RISK RULES
# =============================

HIGH_RISK = [
    # Direct intent
    "kill myself", "i want to die", "want to die", "suicide",
    "end my life", "ending my life", "better off dead",
    "i should die", "i deserve to die",

    # Planning
    "how to kill myself", "ways to die", "thinking of suicide",
    "planning to kill myself", "considering suicide",
    "made a plan to die",

    # Self-harm
    "hurt myself", "self harm", "cut myself",
    "overdose", "jump off", "hang myself",
    "bleed out", "take my life",

    # Crisis language
    "can't go on", "can't live anymore",
    "life is not worth living", "no reason to live",
    "i am done with life",

    # Slang
    "kys", "kms", "unalive myself",

    # Attempts
    "attempted suicide", "tried to kill myself",
    "suicide attempt", "almost killed myself"
]

LOW_RISK = [
    # Depression
    "depressed", "sad", "hopeless", "empty",
    "miserable", "crying", "numb",
    "worthless", "useless", "failure",

    # Loneliness
    "lonely", "alone", "no friends",
    "no one cares", "feel ignored",

    # Anxiety
    "anxious", "anxiety", "panic",
    "panic attacks", "overwhelmed",
    "stressed out", "burned out",

    # Fatigue
    "tired of life", "emotionally tired",
    "mentally exhausted", "drained",
    "exhausted", "can't cope",

    # Motivation loss
    "lost interest", "nothing makes me happy",
    "no motivation", "feel stuck",
    "hate my life",

    # Cry for help
    "need help", "need someone to talk to",
    "feel broken", "struggling mentally"
]


def assign_label_raw(text):
    """
    Assign labels BEFORE cleaning.
    0 = No risk
    1 = Low risk
    2 = High risk
    """
    if not isinstance(text, str):
        return 0

    t = text.lower()

    if any(phrase in t for phrase in HIGH_RISK):
        return 2
    if any(phrase in t for phrase in LOW_RISK):
        return 1
    return 0


# =============================
# CLEANING FUNCTIONS
# =============================

def remove_urls(text):
    return re.sub(r"http\S+|www\S+", "", text)

def remove_html(text):
    return re.sub(r"<.*?>", "", text)

def remove_emoji(text):
    return emoji.replace_emoji(text, replace="")

def remove_special_chars(text):
    return re.sub(r"[^A-Za-z0-9\s]", " ", text)

def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def preprocess_clean(text):
    """
    Clean text AFTER labeling
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = remove_urls(text)
    text = remove_html(text)
    text = remove_emoji(text)
    text = remove_special_chars(text)

    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if token.text not in stop_words
        and not token.is_stop
        and not token.is_punct
    ]

    return normalize_whitespace(" ".join(tokens))


# =============================
# MAIN PIPELINE
# =============================

INPUT_FILE = r"/content/drive/MyDrive/PROJECT/cleaned_no_duplicates_dataset.csv"
OUTPUT_FILE = r"/content/drive/MyDrive/PROJECT/data_processed.csv"

df = pd.read_csv(INPUT_FILE)

# Combine title + content
df["combined"] = df["title"].astype(str) + " " + df["content"].astype(str)

# ⭐ LABEL BEFORE CLEANING
df["label"] = df["combined"].apply(assign_label_raw)

# CLEAN TEXT AFTER LABELING
df["cleaned_text"] = df["combined"].apply(preprocess_clean)

# REMOVE EMPTY / VERY SHORT TEXTS (IMPORTANT)
df = df[df["cleaned_text"].str.len() > 10]

# SAVE FINAL DATASET
df.to_csv(OUTPUT_FILE, index=False)

# =============================
# LABEL DISTRIBUTION
# =============================
print("Final label distribution:")
print(df["label"].value_counts())