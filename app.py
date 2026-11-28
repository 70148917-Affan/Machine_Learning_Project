
import streamlit as st
import joblib
import pandas as pd
import re
from scipy.sparse import hstack, csr_matrix

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="centered"
)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache(allow_output_mutation=True)
def load_model():
    model_path = "fake_news_detection_model.pkl"
    return joblib.load(model_path)

try:
    project_model = load_model()

    model = project_model["model"]
    tfidf = project_model["tfidf"]
    scaler = project_model["scaler"]
    feature_names = project_model["feature_names"]

except Exception as e:
    st.error("Model could not be loaded.")
    st.error(str(e))
    st.stop()


# --------------------------------------------------
# FEATURE EXTRACTION
# Same features as your ML notebook
# --------------------------------------------------

def extract_features(title, article):

    title_words = str(title).split()
    article_words = str(article).split()
    all_words = str(article).split()

    title_word_count = len(title_words)
    article_word_count = len(article_words)

    title_char_count = len(str(title))
    article_char_count = len(str(article))

    title_exclamation_count = str(title).count("!")
    article_exclamation_count = str(article).count("!")

    title_question_count = str(title).count("?")
    article_question_count = str(article).count("?")

    uppercase_words = sum(
        1 for word in all_words
        if word.isupper() and len(word) > 1
    )

    uppercase_word_ratio = (
        uppercase_words / max(len(all_words), 1)
    )

    digit_count = sum(
        character.isdigit()
        for character in str(article)
    )

    url_count = len(
        re.findall(r"https?://|www\.", str(article))
    )

    unique_word_ratio = (
        len(set(word.lower() for word in all_words))
        / max(len(all_words), 1)
    )

    return [
        title_word_count,
        article_word_count,
        title_char_count,
        article_char_count,
        title_exclamation_count,
        article_exclamation_count,
        title_question_count,
        article_question_count,
        uppercase_word_ratio,
        digit_count,
        url_count,
        unique_word_ratio
    ]


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_news(title, article):

    content = str(title) + " " + str(article)

    # TF-IDF features
    text_features = tfidf.transform([content])

    # Numerical features
    numeric_features = extract_features(
        title,
        article
    )

    numeric_df = pd.DataFrame(
        [numeric_features],
        columns=feature_names
    )

    # Scale numerical features
    scaled_features = scaler.transform(numeric_df)

    # Combine text and numeric features
    final_features = hstack([
        text_features,
        csr_matrix(scaled_features)
    ]).tocsr()

    # Predict label
    prediction = model.predict(final_features)[0]

    # Probability score if supported by model
    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(final_features)[0]

        # Identify predicted class probability
        class_list = list(model.classes_)
        predicted_index = class_list.index(prediction)

        probability = probabilities[predicted_index] * 100

    if prediction == 1:
        result = "REAL NEWS"
    else:
        result = "FAKE NEWS"

    return result, probability


# --------------------------------------------------
# WEBSITE UI
# --------------------------------------------------

st.title("📰 Fake News Detection System")

st.write(
    "This application uses Machine Learning to analyze "
    "news text and predict whether it is Fake News or Real News."
)

st.markdown("---")

st.subheader("Enter News Information")

news_title = st.text_input(
    "News Title",
    placeholder="Enter the headline of the news..."
)

news_article = st.text_area(
    "News Article",
    placeholder="Paste the complete news article here...",
    height=250
)

# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

if st.button("🔍 Predict News"):

    if news_title.strip() == "" or news_article.strip() == "":
        st.warning("Please enter both the title and article.")

    else:

        with st.spinner("Analyzing news with Machine Learning..."):

            try:

                result, probability = predict_news(
                    news_title,
                    news_article
                )

                st.markdown("---")
                st.subheader("Prediction Result")

                if result == "REAL NEWS":

                    st.success("✅ Prediction: REAL NEWS")

                else:

                    st.error("⚠️ Prediction: FAKE NEWS")

                if probability is not None:

                    st.metric(
                        "Model Score for Predicted Class",
                        "{:.2f}%".format(probability)
                    )

                    st.progress(
                        int(max(0, min(100, probability)))
                    )

                st.info(
                    "This prediction is based on patterns learned "
                    "from the training dataset. It is not a guarantee "
                    "of factual accuracy. Please verify news through "
                    "trusted sources."
                )

            except Exception as e:

                st.error("Prediction failed.")
                st.exception(e)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("About the Project")

st.sidebar.write(
    "Fake News Detection is an Introduction to Machine "
    "Learning project that uses text processing and "
    "classification algorithms."
)

st.sidebar.markdown("### Algorithms Used")

st.sidebar.write(
    "- Logistic Regression\n"
    "- Naive Bayes\n"
    "- Decision Tree\n"
    "- Random Forest\n"
    "- Linear SVC"
)

st.sidebar.markdown("### Features")

st.sidebar.write(
    "- TF-IDF text features\n"
    "- Numerical text features\n"
    "- Machine Learning prediction\n"
    "- Interactive web interface"
)

st.sidebar.caption(
    "Academic project | Introduction to Machine Learning"
)
