import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ✅ Fix for missing tokenizer resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# Load model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# Preprocess function (same as used during training)
def clean_text(text):
    lemmatizer = WordNetLemmatizer()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r"<.*?>", '', text)
    text = re.sub(r"[^a-zA-Z\s]", '', text)
    text = text.lower().strip()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    lemmatized = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(lemmatized)

# Streamlit UI
st.set_page_config(page_title="Toxic Comment Predictor", page_icon="💬", layout="centered")

st.title("💬 Toxic Comment Prediction")
st.write("Enter a comment below to check if it's toxic or not.")

user_input = st.text_area("Type your comment here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a comment before predicting.")
    else:
        cleaned = clean_text(user_input)
        X_vec = vectorizer.transform([cleaned])
        prediction = model.predict(X_vec)[0]
        prob = model.predict_proba(X_vec)[0][1] if hasattr(model, "predict_proba") else None

        if prediction == 1:
            st.error(f"⚠️ Toxic Comment Detected!")
        else:
            st.success("✅ Non-Toxic Comment")

        if prob is not None:
            st.caption(f"Prediction Confidence (Toxic): {prob*100:.2f}%")

st.markdown("---")
st.caption("Model: XGBoost + TF-IDF | Built for comment toxicity detection.")
   