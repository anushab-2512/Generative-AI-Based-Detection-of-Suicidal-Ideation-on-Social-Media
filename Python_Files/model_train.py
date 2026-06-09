# ============================================================
# FINAL BERT / MentalBERT TRAINING (VERSION-SAFE, EPOCHS = 7)
# ============================================================

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# ------------------------------------------------------------
# 1. DEVICE SETUP
# ------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ------------------------------------------------------------
# 2. LOAD PRE-SPLIT DATA
# ------------------------------------------------------------
train_df = pd.read_csv("/content/drive/MyDrive/PROJECT/train.csv")
val_df   = pd.read_csv("/content/drive/MyDrive/PROJECT/val.csv")

train_df = train_df.dropna(subset=["cleaned_text", "label"])
val_df   = val_df.dropna(subset=["cleaned_text", "label"])

train_df["label"] = train_df["label"].astype(int)
val_df["label"]   = val_df["label"].astype(int)

train_texts  = train_df["cleaned_text"].tolist()
train_labels = train_df["label"].tolist()

val_texts  = val_df["cleaned_text"].tolist()
val_labels = val_df["label"].tolist()

print("Train samples:", len(train_texts))
print("Validation samples:", len(val_texts))

# ------------------------------------------------------------
# 3. LOAD MODEL
# ------------------------------------------------------------
MODEL_NAME = "bert-base-uncased"  # replace with MentalBERT if available

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)
model.to(device)

# ------------------------------------------------------------
# 4. TOKENIZATION
# ------------------------------------------------------------
def tokenize(texts):
    return tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=256
    )

train_encodings = tokenize(train_texts)
val_encodings   = tokenize(val_texts)

# ------------------------------------------------------------
# 5. DATASET CLASS
# ------------------------------------------------------------
class MentalHealthDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = MentalHealthDataset(train_encodings, train_labels)
val_dataset   = MentalHealthDataset(val_encodings, val_labels)

# ------------------------------------------------------------
# 6. CLASS WEIGHTS (TRAIN ONLY)
# ------------------------------------------------------------
labels_np = np.array(train_labels)
classes = np.unique(labels_np)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=labels_np
)

class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
print("Class weights:", class_weights)

# ------------------------------------------------------------
# 7. CUSTOM TRAINER (VERSION SAFE)
# ------------------------------------------------------------
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        loss = loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss

# ------------------------------------------------------------
# 8. METRICS
# ------------------------------------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted")
    }

# ------------------------------------------------------------
# 9. TRAINING ARGUMENTS (EPOCHS = 7)
# ------------------------------------------------------------
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=7,              # ✅ CHANGED from 10 → 7
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_dir="./logs",
    report_to="none",
    fp16=torch.cuda.is_available()
)

# ------------------------------------------------------------
# 10. TRAINER
# ------------------------------------------------------------
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# ------------------------------------------------------------
# 11. TRAIN MODEL
# ------------------------------------------------------------
trainer.train()

# ------------------------------------------------------------
# 12. SAVE MODEL
# ------------------------------------------------------------
MODEL_SAVE_PATH = "/content/drive/MyDrive/PROJECT/trained_mentalbert"

model.save_pretrained(MODEL_SAVE_PATH)
tokenizer.save_pretrained(MODEL_SAVE_PATH)

print("✅ Model saved to:", MODEL_SAVE_PATH)
