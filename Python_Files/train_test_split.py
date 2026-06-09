import pandas as pd
from sklearn.model_selection import train_test_split

# Load preprocessed dataset
df = pd.read_csv("/content/drive/MyDrive/PROJECT/data_processed.csv")

# Use CLEANED TEXT (VERY IMPORTANT)
df = df.dropna(subset=["cleaned_text", "label"])
df["label"] = df["label"].astype(int)

# --------------------------
# TRAIN / VAL / TEST SPLIT
# --------------------------

# 70% train, 15% val, 15% test
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

# Keep only required columns
train_df = train_df[["cleaned_text", "label"]]
val_df   = val_df[["cleaned_text", "label"]]
test_df  = test_df[["cleaned_text", "label"]]

print("Train size:", train_df.shape)
print("Validation size:", val_df.shape)
print("Test size:", test_df.shape)

# Save splits
train_df.to_csv("/content/drive/MyDrive/PROJECT/train.csv", index=False)
val_df.to_csv("/content/drive/MyDrive/PROJECT/val.csv", index=False)
test_df.to_csv("/content/drive/MyDrive/PROJECT/test.csv", index=False)

# Check label distribution
print("\nTrain label distribution:")
print(train_df["label"].value_counts())

print("\nValidation label distribution:")
print(val_df["label"].value_counts())

print("\nTest label distribution:")
print(test_df["label"].value_counts())
