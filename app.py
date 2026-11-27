

import streamlit as st
import joblib
import re
import string
import nltk
import os

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Page configuration
st.set_page_config(
    page_title="BBC News Classifier",
    page_icon="📰",
    layout="centered"
)

# Download NLTK resources
nltk_data_dir = os.path.join(os.path.expanduser("~"), "nltk_data")
os.makedirs(nltk_data_dir, exist_ok=True)
nltk.data.path.append(nltk_data_dir)

for resource in ["punkt_tab", "stopwords", "wordnet"]:
    nltk.download(
        resource,
        download_dir=nltk_data_dir,
        quiet=True
    )

# Initialize NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Load trained model
model = joblib.load("bbc_news_model.pkl")

# Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return ' '.join(tokens)


# Application interface
st.title("📰 BBC News Classification")
st.write("Enter a news article to predict its category.")

article = st.text_area(
    "Paste your news article here:",
    height=250,
    placeholder="Enter news article text..."
)

if st.button("🔍 Predict News Category", type="primary"):

    if not article.strip():
        st.warning("Please enter a news article.")

    else:
        cleaned_text = preprocess_text(article)

        if not cleaned_text:
            st.warning("Please enter meaningful article text.")

        else:
            prediction = model.predict([cleaned_text])[0]

            st.success(f"Predicted Category: {prediction.upper()}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([cleaned_text])[0]
                confidence = max(probabilities) * 100

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

