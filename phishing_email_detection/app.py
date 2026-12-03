from pathlib import Path
import json
import joblib
import streamlit as st

from email_features import analyze_email, build_model_text

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "phishing_model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"

st.set_page_config(page_title="Phishing Email Detector", page_icon="🛡️", layout="centered")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

st.title("🛡️ Phishing Email Detection")
st.write("Paste an email message below to analyze its text and URL indicators.")

model = load_model()
if model is None:
    st.error("The trained model was not found. First run: python train_model.py")
    st.stop()

email_text = st.text_area(
    "Email content",
    height=220,
    placeholder="Paste the email subject and message here..."
)

if st.button("Analyze Email", type="primary", use_container_width=True):
    if not email_text.strip():
        st.warning("Please enter an email before analyzing.")
    else:
        features = analyze_email(email_text)
        prediction = model.predict([build_model_text(email_text)])[0]

        st.subheader("Prediction")
        if prediction == "phishing":
            st.error("⚠️ PHISHING — this message has characteristics associated with phishing.")
        else:
            st.success("✅ SAFE — the model classified this message as likely legitimate.")

        st.caption("This is a machine-learning prediction, not a guarantee. Verify unexpected requests through an official channel.")

        st.subheader("Email feature analysis")
        c1, c2, c3 = st.columns(3)
        c1.metric("URLs found", features["url_count"])
        c2.metric("Keyword matches", features["keyword_count"])
        c3.metric("Suspicious URL indicators", features["suspicious_url_count"])

        st.write("**Matched keywords:**")
        st.write(", ".join(features["matched_keywords"]) if features["matched_keywords"] else "No listed keywords found.")

        st.write("**URLs detected:**")
        if features["urls"]:
            for url in features["urls"]:
                st.code(url)
        else:
            st.write("No URLs detected.")

        with st.expander("More URL indicators"):
            st.write(f"HTTP URLs: {features['http_url_count']}")
            st.write(f"Shortened URLs: {features['shortened_url_count']}")
            st.write(f"URLs using an IP address: {features['ip_url_count']}")

st.divider()
st.subheader("Model evaluation")
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text())
    st.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
    st.caption(f"Evaluation used {metrics['test_size']} held-out emails from a dataset of {metrics['dataset_size']}.")
    image_path = ROOT / "model" / "confusion_matrix.png"
    if image_path.exists():
        st.image(str(image_path), caption="Confusion matrix from the held-out test set")
    with st.expander("Precision, recall and F1-score"):
        st.json(metrics["classification_report"])
else:
    st.info("Run train_model.py to generate evaluation metrics.")

st.caption("Educational prototype. Do not rely on this tool alone to decide whether an email is safe.")
