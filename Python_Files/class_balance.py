import pandas as pd
import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight

# ============================
# 1. LOAD TRAIN DATA
# ============================
input_train_file = "/content/drive/MyDrive/PROJECT/train.csv"
train_df = pd.read_csv(input_train_file)

# Use correct column names
train_df = train_df.dropna(subset=["cleaned_text", "label"])
train_df["label"] = train_df["label"].astype(int)

print("Before balancing (label distribution):")
print(train_df["label"].value_counts())

# ============================
# 2. COMPUTE CLASS WEIGHTS
# ============================
labels = train_df["label"].values
classes = np.unique(labels)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=labels
)

# Convert to PyTorch tensor
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)

print("\nComputed Class Weights:")
for cls, w in zip(classes, class_weights_tensor):
    print(f"Class {cls} weight = {w:.4f}")

# ============================
# 3. SAVE CLASS WEIGHTS
# ============================
weights_path = "/content/drive/MyDrive/PROJECT/class_weights.pt"
torch.save(class_weights_tensor, weights_path)

print(f"\n✅ Class weights saved to: {weights_path}")
print("Use these weights in your loss function during training.")
