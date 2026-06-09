import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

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

os.makedirs(REPORT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 3. LOAD TEST DATA
# ------------------------------------------------------------
df_test = pd.read_csv(TEST_DATA_PATH)

TEXT_COL = "cleaned_text" if "cleaned_text" in df_test.columns else "text"

df_test = df_test.dropna(subset=[TEXT_COL, "label"])
df_test["label"] = df_test["label"].astype(int)

test_texts = df_test[TEXT_COL].tolist()
test_labels = df_test["label"].tolist()

print("Test samples:", len(test_texts))

# ------------------------------------------------------------
# 4. LOAD TRAINED MODEL & TOKENIZER
# ------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)

# ------------------------------------------------------------
# 5. TOKENIZATION (MATCH TRAINING)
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
        "f1_score": f1_score(labels, preds, average="weighted")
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
# 9. PREDICTIONS FOR DETAILED ANALYSIS
# ------------------------------------------------------------
predictions = trainer.predict(test_dataset)
y_true = predictions.label_ids
y_pred = np.argmax(predictions.predictions, axis=1)

# ------------------------------------------------------------
# 10. CLASS-WISE F1 & REPORT
# ------------------------------------------------------------
class_report = classification_report(
    y_true,
    y_pred,
    target_names=["No Risk", "Low Risk", "High Risk"],
    output_dict=True
)

class_report_df = pd.DataFrame(class_report).transpose()
class_report_path = os.path.join(REPORT_DIR, "classification_report.csv")
class_report_df.to_csv(class_report_path)

print("\n📊 Class-wise Performance:")
print(class_report_df[["precision", "recall", "f1-score"]])

# ------------------------------------------------------------
# 11. CONFUSION MATRIX
# ------------------------------------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Risk", "Low Risk", "High Risk"],
    yticklabels=["No Risk", "Low Risk", "High Risk"]
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix – Suicide Risk Classification")

cm_path = os.path.join(REPORT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# 12. SAVE SUMMARY METRICS
# ------------------------------------------------------------
metrics_df = pd.DataFrame([metrics])
metrics_df.to_csv(os.path.join(REPORT_DIR, "evaluation_metrics.csv"), index=False)

with open(os.path.join(REPORT_DIR, "evaluation_report.txt"), "w") as f:
    f.write("MODEL EVALUATION REPORT\n")
    f.write("========================\n\n")
    f.write(f"Total Test Samples : {len(test_texts)}\n")
    f.write(f"Accuracy           : {metrics['eval_accuracy']:.4f}\n")
    f.write(f"Weighted F1 Score  : {metrics['eval_f1_score']:.4f}\n\n")
    f.write("Class-wise F1 Scores:\n")
    f.write(class_report_df["f1-score"].to_string())

print("\n📁 All evaluation reports saved successfully!")
print("• evaluation_metrics.csv")
print("• classification_report.csv")
print("• confusion_matrix.png")
print("• evaluation_report.txt")
