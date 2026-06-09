import pandas as pd
import torch
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# 1. PATHS (UPDATED AS REQUESTED)
# ============================================================

SCRAPED_INPUT = "/content/drive/MyDrive/PROJECT/mental_health_augmented_dataset.csv"
OUTPUT_PATH  = "/content/drive/MyDrive/PROJECT/live_scraped_predictions.csv"
MODEL_PATH   = "/content/drive/MyDrive/PROJECT/trained_mentalbert"

LABEL_MAP = {
    0: "No Risk",
    1: "Low Risk",
    2: "High Risk"
}

# ============================================================
# 2. CLEANING FUNCTION (SAME AS TRAINING)
# ============================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ============================================================
# 3. LOAD SCRAPED / AUGMENTED DATA
# ============================================================

df = pd.read_csv(SCRAPED_INPUT)

# Ensure required columns exist
assert "title" in df.columns and "content" in df.columns, \
    "Dataset must contain 'title' and 'content' columns"

# Combine title + content
df["raw_text"] = df["title"].astype(str) + " " + df["content"].astype(str)

df = df.dropna(subset=["raw_text"])

# Apply SAME preprocessing as training
df["text"] = df["raw_text"].apply(clean_text)

texts = df["text"].tolist()

print("Loaded posts for live inference:", len(texts))

# ============================================================
# 4. LOAD TRAINED MODEL & TOKENIZER
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

# ============================================================
# 5. BATCH PREDICTION FUNCTION
# ============================================================

def predict_in_batches(texts, tokenizer, model, device, batch_size=8):
    all_preds = []
    all_confs = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]

        encodings = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=256,   # SAME AS TRAINING
            return_tensors="pt"
        )

        encodings = {k: v.to(device) for k, v in encodings.items()}

        with torch.no_grad():
            outputs = model(**encodings)
            probs = torch.softmax(outputs.logits, dim=1)

            preds = torch.argmax(probs, dim=1)
            confs = torch.max(probs, dim=1).values

        all_preds.extend(preds.cpu().numpy())
        all_confs.extend(confs.cpu().numpy())

    return all_preds, all_confs

# ============================================================
# 6. RUN LIVE INFERENCE
# ============================================================

preds, confs = predict_in_batches(
    texts, tokenizer, model, device, batch_size=8
)

# ============================================================
# 7. SAVE RESULTS
# ============================================================

df["predicted_label"] = preds
df["risk_level"] = df["predicted_label"].map(LABEL_MAP)
df["confidence"] = confs

df.to_csv(OUTPUT_PATH, index=False)

print("\n✅ Live inference completed successfully")
print(df[["title", "risk_level", "confidence"]].head())
print("\n📁 Results saved to:", OUTPUT_PATH)
