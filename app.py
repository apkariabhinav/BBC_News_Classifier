
import streamlit as st
import joblib
import re
import string
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources

# Load trained model
model = joblib.load('bbc_news_model.pkl')

# Initialize NLP tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Text preprocessing function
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


# Streamlit page
st.set_page_config(
    page_title="BBC News Classifier",
    page_icon="📰"
)

st.title("📰 BBC News Classification")
st.write("Enter a news article to predict its category.")

# User input
article = st.text_area(
    "Paste your news article here:",
    height=250,
    placeholder="Enter news article text..."
)

# Prediction button
if st.button("Predict News Category"):

    if article.strip() == "":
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

                st.write(f"Prediction confidence: {confidence:.2f}%")
