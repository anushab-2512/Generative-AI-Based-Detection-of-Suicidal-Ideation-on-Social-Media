import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import os

# ------------------------------------------------------------
# 1. DEVICE SETUP
# ------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ------------------------------------------------------------
# 2. PATHS
# ------------------------------------------------------------
TEST_DATA_PATH = "/content/drive/MyDrive/PROJECT/test.csv"
MODEL_PATH = "/content/drive/MyDrive/PROJECT/trained_mentalbert"
REPORT_DIR = "/content/drive/MyDrive/PROJECT/"

# ------------------------------------------------------------
# 3. LOAD TEST DATA (CONSISTENT WITH TRAINING)
# ------------------------------------------------------------
df_test = pd.read_csv(TEST_DATA_PATH)

df_test = df_test.dropna(subset=["cleaned_text", "label"])
df_test["label"] = df_test["label"].astype(int)

test_texts = df_test["cleaned_text"].tolist()
test_labels = df_test["label"].tolist()

print("Test samples:", len(test_texts))

# ------------------------------------------------------------
# 4. LOAD TRAINED MODEL & TOKENIZER
# ------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

# ------------------------------------------------------------
# 5. TOKENIZATION (SAME AS TRAINING)
# ------------------------------------------------------------
def tokenize(texts):
    return tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=256
    )

test_encodings = tokenize(test_texts)

# ------------------------------------------------------------
# 6. DATASET CLASS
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

test_dataset = MentalHealthDataset(test_encodings, test_labels)

# ------------------------------------------------------------
# 7. METRICS FUNCTION
# ------------------------------------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted")
    }

# ------------------------------------------------------------
# 8. EVALUATION SETUP
# ------------------------------------------------------------
eval_args = TrainingArguments(
    output_dir="./eval_results",
    per_device_eval_batch_size=8,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=eval_args,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

print("\n🔍 Evaluating model on test dataset...")
metrics = trainer.evaluate()

print("\n✅ Evaluation completed!")
print(metrics)

# ------------------------------------------------------------
# 9. SAVE REPORT FILES
# ------------------------------------------------------------
metrics_df = pd.DataFrame([metrics])
csv_path = os.path.join(REPORT_DIR, "evaluation_metrics.csv")
metrics_df.to_csv(csv_path, index=False)

txt_path = os.path.join(REPORT_DIR, "evaluation_report.txt")
with open(txt_path, "w") as f:
    f.write("MODEL EVALUATION REPORT\n")
    f.write("========================\n\n")
    f.write(f"Total Test Samples : {len(test_texts)}\n")
    f.write(f"Accuracy           : {metrics['eval_accuracy']:.4f}\n")
    f.write(f"F1 Score (Weighted): {metrics['eval_f1']:.4f}\n")

print("\n📁 Reports saved successfully!")
print("CSV →", csv_path)
print("TXT →", txt_path)
