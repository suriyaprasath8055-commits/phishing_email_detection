# Phishing Email Detection Model

A beginner-friendly Python + Scikit-learn project that classifies email text as `phishing` or `safe`, extracts simple URL/keyword indicators, and provides a Streamlit web interface.

## Project structure

```text
phishing_email_detection/
├── dataset/
│   └── emails.csv
├── model/
├── app.py
├── email_features.py
├── train_model.py
├── requirements.txt
└── README.md
```

## 1. Requirements

- Python 3.10 or newer
- Internet connection for installing Python packages

## 2. Create and activate a virtual environment (recommended)

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## 3. Install packages

```bash
pip install -r requirements.txt
```

## 4. Train the machine-learning model

```bash
python train_model.py
```

This creates:
- `model/phishing_model.joblib`
- `model/metrics.json`
- `model/confusion_matrix.png`

## 5. Start the web application

```bash
streamlit run app.py
```

Streamlit will show a local URL, usually `http://localhost:8501`. Open it in your browser.

## How the model works

1. The CSV contains email text and labels (`phishing` or `safe`).
2. `email_features.py` finds URLs and selected suspicious phrases.
3. Feature indicators are appended as tokens to the email text.
4. TF-IDF converts the text into numerical features.
5. Multinomial Naive Bayes learns from the training examples.
6. The test split is used to calculate accuracy, precision, recall, F1-score and a confusion matrix.
7. Streamlit loads the saved model and classifies entered email text.

## Dataset format

The CSV must contain these columns:

| email_text | label |
|---|---|
| Example email content | phishing |
| Example legitimate email | safe |

Use only data you are permitted to use. Remove personal information before training.

## Important limitations

The included CSV is a small synthetic demonstration dataset so the project can run immediately. Its accuracy is not representative of real-world phishing detection. For a meaningful model, use a much larger, diverse, correctly labeled dataset, remove duplicates, keep train/test data separate, and evaluate false positives and false negatives. The URL checks are simple indicators; they do not visit links or establish whether a website is malicious. A `safe` prediction does not guarantee that an email is safe.
