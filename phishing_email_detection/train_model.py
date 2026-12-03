from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

from email_features import build_model_text

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "emails.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    data = pd.read_csv(DATA_PATH)
    required = {"email_text", "label"}
    if not required.issubset(data.columns):
        raise ValueError("CSV must contain email_text and label columns.")

    data = data.dropna(subset=["email_text", "label"]).copy()
    data["label"] = data["label"].str.lower().str.strip()
    data = data[data["label"].isin(["phishing", "safe"])]

    if data["label"].nunique() != 2 or data["label"].value_counts().min() < 2:
        raise ValueError("Dataset needs at least two examples for each label.")

    X = data["email_text"].astype(str).apply(build_model_text)
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("classifier", MultinomialNB())
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, labels=["phishing", "safe"], output_dict=True,
        zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=["phishing", "safe"])

    joblib.dump(model, MODEL_DIR / "phishing_model.joblib")
    metrics = {
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "labels": ["phishing", "safe"],
        "test_size": int(len(y_test)),
        "dataset_size": int(len(data)),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=["Phishing", "Safe"]
    )
    display.plot(values_format="d")
    plt.title("Phishing Email Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print(f"Dataset size: {len(data)}")
    print(f"Test accuracy: {accuracy:.2%}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(matrix)
    print("\nSaved model to model/phishing_model.joblib")

if __name__ == "__main__":
    main()
