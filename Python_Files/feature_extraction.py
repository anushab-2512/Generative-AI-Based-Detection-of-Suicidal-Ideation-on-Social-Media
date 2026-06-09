import pandas as pd

# --------------------------
# DATA PREPARATION FOR MentalBERT
# --------------------------
def prepare_mentalbert_data(input_csv, output_csv):
    df = pd.read_csv(input_csv)

    # Use PREPROCESSED cleaned_text directly
    df = df.dropna(subset=["cleaned_text", "label"])
    df["label"] = df["label"].astype(int)

    # Rename column to 'text' (expected by trainers)
    final_df = df[["cleaned_text", "label"]].rename(
        columns={"cleaned_text": "text"}
    )

    final_df.to_csv(output_csv, index=False)

    print("✅ MentalBERT dataset prepared correctly")
    print("Final shape:", final_df.shape)
    print("\nLabel distribution:")
    print(final_df["label"].value_counts())


# --------------------------
# RUN
# --------------------------
prepare_mentalbert_data(
    input_csv="/content/drive/MyDrive/PROJECT/train.csv",
    output_csv="/content/drive/MyDrive/PROJECT/train_mentalbert.csv"
)
