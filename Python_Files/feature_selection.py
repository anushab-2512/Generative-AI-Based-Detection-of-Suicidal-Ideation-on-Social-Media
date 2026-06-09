import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# --------------------------
# PATHS
# --------------------------
INPUT_PATH  = r"/content/drive/MyDrive/PROJECT/train_features.csv"          # input feature file
OUTPUT_PATH = r"/content/drive/MyDrive/PROJECT/train_features_selected.csv" # output after selection

# --------------------------
# LOAD DATA
# --------------------------
df = pd.read_csv(INPUT_PATH)

print("Original Shape:", df.shape)

# --------------------------
# SEPARATE LABEL (IF EXISTS)
# --------------------------
if "label" in df.columns:
    y = df["label"].values
    X = df.drop(columns=["label"])
else:
    y = None
    X = df.copy()

# Keep only numeric features
X = X.select_dtypes(include=[np.number])

# --------------------------
# IDENTIFY FEATURE GROUPS
# --------------------------
sbert_cols = [c for c in X.columns if c.startswith("embed_")]
other_cols = [c for c in X.columns if c not in sbert_cols]

print("SBERT features:", len(sbert_cols))
print("Other features:", len(other_cols))

# --------------------------
# VARIANCE THRESHOLD (SBERT)
# --------------------------
vt = VarianceThreshold(threshold=1e-5)
X_sbert_vt = vt.fit_transform(X[sbert_cols])

print("After VarianceThreshold:", X_sbert_vt.shape)

# --------------------------
# STANDARDIZE (FOR PCA)
# --------------------------
scaler = StandardScaler()
X_sbert_scaled = scaler.fit_transform(X_sbert_vt)

# --------------------------
# PCA (SBERT)
# --------------------------
pca = PCA(n_components=100, random_state=42)
X_sbert_pca = pca.fit_transform(X_sbert_scaled)

print("After PCA:", X_sbert_pca.shape)

# --------------------------
# REBUILD DATAFRAME
# --------------------------
sbert_pca_cols = [f"sbert_pca_{i}" for i in range(X_sbert_pca.shape[1])]

df_sbert = pd.DataFrame(X_sbert_pca, columns=sbert_pca_cols)
df_other = X[other_cols].reset_index(drop=True)

final_df = pd.concat([df_other, df_sbert], axis=1)

# Add label back if present
if y is not None:
    final_df["label"] = y

# --------------------------
# SAVE
# --------------------------
final_df.to_csv(OUTPUT_PATH, index=False)

print("✅ Feature selection completed")
print("Final Shape:", final_df.shape)