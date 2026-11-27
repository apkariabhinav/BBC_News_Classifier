
import streamlit as st
import joblib
import re
import string
import nltk
import os
import pandas as pd

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="BBC News AI Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

[data-testid="stSidebar"] {
    background-color: #14213d;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #14213d;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.result-card {
    background-color: white;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}

div.stButton > button {
    border-radius: 9px;
    height: 45px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# NLTK RESOURCE SETUP
# =====================================

@st.cache_resource
def setup_nltk():

    nltk_data_dir = os.path.join(
        os.path.expanduser("~"),
        "nltk_data"
    )

    os.makedirs(nltk_data_dir, exist_ok=True)

    nltk.data.path.append(nltk_data_dir)

    resources = ["punkt_tab", "stopwords", "wordnet"]

    for resource in resources:
        nltk.download(
            resource,
            download_dir=nltk_data_dir,
            quiet=True
        )

    return (
        set(stopwords.words("english")),
        WordNetLemmatizer()
    )

stop_words, lemmatizer = setup_nltk()

# =====================================
# LOAD TRAINED MODEL
# =====================================

@st.cache_resource
def load_model():
    return joblib.load("bbc_news_model.pkl")

model = load_model()

# =====================================
# TEXT PREPROCESSING
# =====================================

def preprocess_text(text):

    text = text.lower()

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(
        r'https?://\S+|www\.\S+',
        '',
        text
    )

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    text = re.sub(r'\d+', '', text)

    text = re.sub(
        r'[^a-zA-Z\s]',
        '',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return ' '.join(tokens)

# =====================================
# SAMPLE ARTICLES
# =====================================

samples = {

    "Business": """
    The government announced new economic reforms
    to support businesses and increase investment.
    The central bank expects economic growth in the
    coming financial year.
    """,

    "Entertainment": """
    The popular actor announced a new movie.
    The film industry expects the movie to attract
    millions of viewers across the world.
    """,

    "Politics": """
    The government announced new policies.
    Parliament discussed the election campaign
    and the future of public administration.
    """,

    "Sport": """
    The national cricket team won the international
    match after an excellent batting performance.
    The players celebrated their victory.
    """,

    "Tech": """
    Technology companies are developing artificial
    intelligence software and new computer systems.
    The latest smartphone includes advanced features.
    """
}

# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.markdown("# 📰 BBC News AI")

    st.caption("Intelligent News Classification")

    st.divider()

    st.markdown("### 📌 Navigation")

    page = st.radio(
        "Select Page",
        ["🏠 Home", "ℹ️ About Project"]
    )

    st.divider()

    st.markdown("### 🤖 Model Information")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Vectorization:** TF-IDF")
    st.write("**Categories:** 5")
    st.write("**Dataset:** BBC News")

    st.divider()

    st.markdown("### 🗂️ News Categories")

    st.write("💼 Business")
    st.write("🎬 Entertainment")
    st.write("🏛️ Politics")
    st.write("⚽ Sport")
    st.write("💻 Tech")

    st.divider()

    st.caption("Developed as an NLP Machine Learning Project")

# =====================================
# HOME PAGE
# =====================================

if page == "🏠 Home":

    st.markdown(
        '<div class="main-title">BBC News Classification</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered news article classification using Natural Language Processing.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # KPI CARDS

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("News Categories", "05")

    with col2:
        st.metric("ML Algorithm", "Logistic Regression")

    with col3:
        st.metric("Text Vectorizer", "TF-IDF")

    st.divider()

    st.markdown("### ✍️ Enter Your News Article")

    st.write(
        "Paste a news article below or select a sample article to test the model."
    )

    # Sample selection

    sample_choice = st.selectbox(
        "Choose a sample article",
        ["Custom Article"] + list(samples.keys())
    )

    if "article" not in st.session_state:
        st.session_state.article = ""

    if sample_choice != "Custom Article":
        st.session_state.article = samples[sample_choice]

    article = st.text_area(
        "News Article",
        key="article",
        height=230,
        placeholder="Paste your complete news article here..."
    )

    # Buttons

    col1, col2 = st.columns([2, 1])

    with col1:
        predict_button = st.button(
            "🔍 Predict News Category",
            type="primary",
            use_container_width=True
        )

    with col2:
        clear_button = st.button(
            "🗑️ Clear Article",
            use_container_width=True
        )

    if clear_button:
        st.session_state.article = ""
        st.rerun()

    # =================================
    # PREDICTION
    # =================================

    if predict_button:

        if not article.strip():

            st.warning("Please enter a news article.")

        else:

            cleaned_text = preprocess_text(article)

            if not cleaned_text:

                st.warning("Please enter meaningful text.")

            else:

                prediction = model.predict(
                    [cleaned_text]
                )[0]

                probabilities = model.predict_proba(
                    [cleaned_text]
                )[0]

                confidence = max(probabilities) * 100

                categories = model.classes_

                result_emojis = {
                    "business": "💼",
                    "entertainment": "🎬",
                    "politics": "🏛️",
                    "sport": "⚽",
                    "tech": "💻"
                }

                emoji = result_emojis.get(
                    prediction.lower(),
                    "📰"
                )

                st.divider()

                st.markdown("### 🎯 Prediction Result")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.success(
                        f"{emoji} Predicted Category: {prediction.upper()}"
                    )

                with result_col2:

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

                st.progress(
                    float(confidence / 100)
                )

                # Probability chart

                st.markdown("### 📊 Category Probability")

                chart_data = pd.DataFrame({
                    "Category": categories,
                    "Probability": probabilities * 100
                })

                chart_data = chart_data.sort_values(
                    "Probability",
                    ascending=False
                )

                st.bar_chart(
                    chart_data.set_index("Category"),
                    y="Probability"
                )

                st.caption(
                    "Confidence is the model's estimated probability, "
                    "not a guarantee of prediction correctness."
                )

# =====================================
# ABOUT PAGE
# =====================================

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="main-title">About This Project</div>',
        unsafe_allow_html=True
    )

    st.write(
        "BBC News Classification is a Natural Language Processing "
        "application that automatically identifies the category "
        "of a news article."
    )

    st.markdown("### ⚙️ Project Workflow")

    st.markdown("""
    1. BBC News Dataset Collection
    2. Exploratory Data Analysis
    3. Text Cleaning and Preprocessing
    4. Tokenization and Lemmatization
    5. TF-IDF Feature Extraction
    6. Logistic Regression Model Training
    7. Model Evaluation
    8. Streamlit Application Deployment
    """)

    st.markdown("### 🗂️ Supported Categories")

    st.write("""
    - Business
    - Entertainment
    - Politics
    - Sport
    - Tech
    """)

    st.markdown("### 🧰 Technologies Used")

    st.write("""
    Python | Pandas | NLTK | Scikit-learn |
    TF-IDF | Logistic Regression | Streamlit
    """)

    st.info(
        "This application demonstrates how machine learning "
        "can automatically classify news articles."
    )

# =====================================
# FOOTER
# =====================================

st.divider()

st.markdown(
    "<center>📰 BBC News AI Classifier | Built with Python & Streamlit</center>",
    unsafe_allow_html=True
)
