# ============================================================
# SHAP EXPLAINABILITY IMAGE EXPORT (FIXED VERSION)
# ============================================================

import os
import torch
import shap
import matplotlib.pyplot as plt
from transformers import pipeline
import numpy as np # Import numpy for array handling

# ==========================
# CONFIG
# ==========================
MODEL_PATH = r"/content/drive/MyDrive/PROJECT/trained_mentalbert"   # <-- CHANGE THIS
OUTPUT_DIR = "shap_outputs"
DEVICE = 0 if torch.cuda.is_available() else -1

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================
# LOAD MODEL
# ==========================
print("Loading model...")

classifier = pipeline(
    "text-classification",
    model=MODEL_PATH,
    tokenizer=MODEL_PATH,
    top_k=None,
    device=DEVICE
)

# ==========================
# WRAPPER
# ==========================
def predict(texts):
    # SHAP explainer can pass input as a single string, a list of strings, or a numpy array of strings.
    # The pipeline expects a list of strings for batch processing.
    if isinstance(texts, np.ndarray):
        texts_to_process = texts.tolist()
    elif isinstance(texts, str):
        texts_to_process = [texts]
    else:
        texts_to_process = texts # Assume it's already a list of strings or similar

    outputs = classifier(texts_to_process)
    probs = []
    for out in outputs:
        # Assuming output labels are 'LABEL_0', 'LABEL_1', 'LABEL_2'
        # Sort to ensure consistent order of scores for SHAP
        sorted_output = sorted(out, key=lambda x: int(x['label'].split('_')[-1]))
        probs.append([x["score"] for x in sorted_output])
    return probs

# ==========================
# SHAP EXPLAINER
# ==========================
print("Initializing SHAP...")

explainer = shap.Explainer(
    predict,
    shap.maskers.Text(tokenizer=classifier.tokenizer),
    output_names=["No Risk", "Low Risk", "High Risk"] # Updated to match project labels
)

# ==========================
# SAVE IMAGE (FIXED)
# ==========================
def save_shap_image(text, filename):
    shap_values = explainer([text])

    plt.figure(figsize=(14, 4))
    # Use shap.plots.waterfall for a savable Matplotlib plot of feature contributions
    # Select the explanation for a specific output (e.g., High Risk, which is index 2)
    # Create a new Explanation object for the specific output to ensure scalar base_values
    output_index = 2 # Index for 'High Risk'
    single_output_explanation = shap.Explanation(
        values=shap_values[0].values[:, output_index],
        base_values=shap_values[0].base_values[output_index],
        data=shap_values[0].data,
        feature_names=shap_values[0].feature_names
    )
    shap.plots.waterfall(single_output_explanation, show=False)
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved SHAP image → {filename}")

# ==========================
# MAIN
# ==========================
if __name__ == "__main__":

    sample_text = "I recently lost my dad and I attempted suicide. I'm struggling a lot."

    output_path = os.path.join(OUTPUT_DIR, "shap_explanation.png")

    save_shap_image(sample_text, output_path)

    print("\nSHAP explanation generated successfully!")