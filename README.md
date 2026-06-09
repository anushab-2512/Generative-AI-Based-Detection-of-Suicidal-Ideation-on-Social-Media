# Generative AI Based Detection of Suicidal Ideation on Social Media
Generative AI-Based Detection of Suicidal Ideation on Social Media using SBERT, MentalBERT, and Explainable AI for early risk assessment and transparent prediction.

## 📌 Overview
This project leverages Generative AI and Natural Language Processing (NLP) to identify suicidal ideation from social media posts. A fine-tuned MentalBERT model is used to classify textual content into different risk categories, enabling early detection and intervention.

## ✨ Features

- Detection of suicidal ideation from text data.
- Fine-tuned MentalBERT model for classification.
- Explainable AI (XAI) analysis for model interpretability.
- Performance evaluation using confusion matrix and metrics.
- Visualization of model predictions and explanations.
- Risk categorization based on textual context.

## 🛠 Technologies Used

- Python
- PyTorch
- Transformers (Hugging Face)
- MentalBERT
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Explainable AI (XAI)

## 📂 Project Structure

```text
Generative-AI-Based-Detection-of-Suicidal-Ideation-on-Social-Media/
│
├── Dataset/                  # Training and testing datasets
├── evaluation_plots/         # Performance graphs and plots
├── Python_Files/             # Source code files
├── trained_mentalbert/       # Fine-tuned MentalBERT model
├── xai/                      # Explainable AI files
├── xai_clean/                # Processed XAI outputs
├── xai_outputs/              # Generated explanations
├── class_weights.pt          # Class weights used during training
├── confusion_matrix.png      # Confusion matrix visualization
├── evaluation_report.txt     # Model evaluation metrics
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Generative-AI-Based-Detection-of-Suicidal-Ideation-on-Social-Media.git
```

Move to the project directory:

```bash
cd Generative-AI-Based-Detection-of-Suicidal-Ideation-on-Social-Media
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🧠 Methodology

1. Collect social media posts dataset.
2. Preprocess and clean text data.
3. Fine-tune the MentalBERT model.
4. Train using weighted loss to handle class imbalance.
5. Evaluate the model using various performance metrics.
6. Generate Explainable AI (XAI) interpretations.
7. Classify posts based on suicide risk.

## 📊 Risk Categories

- 🔴 High Risk
- 🟠 Moderate Risk
- 🟢 Low Risk

## 📈 Evaluation

The model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Explainable AI Visualizations

## 🔍 Explainable AI (XAI)

The project incorporates Explainable AI techniques to provide transparency and interpretability of predictions. Generated explanations are stored in:

- `xai/`
- `xai_clean/`
- `xai_outputs/`

## 🚀 Future Improvements

- Real-time social media monitoring.
- Multilingual suicidal ideation detection.
- Integration with Large Language Models (LLMs).
- Deployment as a web application.
- Alert and intervention support systems.

## 👨‍💻 Authors

- **Anusha B**

## 📜 License

This project is intended for educational and research purposes only.
