
import streamlit as st
import pandas as pd
import nltk
import re
import matplotlib.pyplot as plt

from nltk.sentiment import SentimentIntensityAnalyzer


st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="💬",
    layout="wide"
)

@st.cache_resource
def load_analyzer():

    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

    return SentimentIntensityAnalyzer()


sia = load_analyzer()


def clean_tweet(tweet):

    tweet = str(tweet)

    # Remove URLs
    tweet = re.sub(r"http\S+|www\S+", "", tweet)

    # Remove mentions
    tweet = re.sub(r"@\w+", "", tweet)

    # Remove hashtag symbol
    tweet = re.sub(r"#", "", tweet)

    # Remove extra spaces
    tweet = re.sub(r"\s+", " ", tweet)

    return tweet.strip()


def predict_sentiment(tweet):

    cleaned_tweet = clean_tweet(tweet)

    scores = sia.polarity_scores(cleaned_tweet)

    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"

    elif compound <= -0.05:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return sentiment, scores



st.title("💬 Twitter Sentiment Analysis")

st.write(
    "Analyze tweets using Natural Language Processing "
    "and classify them into Positive, Negative, or Neutral sentiments."
)

st.divider()




st.sidebar.title("About Project")

st.sidebar.info(
    """
    Twitter Sentiment Analysis

    Technologies:
    - Python
    - NLTK
    - NLP
    - Pandas
    - Streamlit

    Algorithm:
    VADER Sentiment Analysis
    """
)




st.header("📝 Analyze a Single Tweet")

tweet = st.text_area(
    "Enter your tweet:",
    placeholder="Example: I love this product! It is amazing."
)

if st.button("Analyze Sentiment", type="primary"):

    if tweet.strip() == "":
        st.warning("Please enter a tweet.")

    else:

        sentiment, scores = predict_sentiment(tweet)

        st.subheader("Prediction Result")

        if sentiment == "Positive":

            st.success("😊 Positive Sentiment")

        elif sentiment == "Negative":

            st.error("😞 Negative Sentiment")

        else:

            st.info("😐 Neutral Sentiment")

        # Display sentiment scores

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Positive Score",
            round(scores["pos"] * 100, 2)
        )

        col2.metric(
            "Negative Score",
            round(scores["neg"] * 100, 2)
        )

        col3.metric(
            "Neutral Score",
            round(scores["neu"] * 100, 2)
        )

        st.write("Compound Score:", scores["compound"])


st.divider()




st.header("📂 Analyze Multiple Tweets")

st.write("Upload a CSV file containing a column named 'tweet' or 'text'.")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    tweet_columns = [
        col for col in df.columns
        if col.lower() in ["tweet", "text"]
    ]

    if not tweet_columns:

        st.error(
            "CSV must contain a column named 'tweet' or 'text'."
        )

    else:

        column = tweet_columns[0]

        df["Sentiment"] = df[column].fillna("").apply(
            lambda x: predict_sentiment(x)[0]
        )

        st.success("Sentiment Analysis Completed!")

        st.subheader("Analysis Results")

        st.dataframe(df, use_container_width=True)

        # Sentiment distribution

        sentiment_counts = df["Sentiment"].value_counts()

        st.subheader("📊 Sentiment Distribution")

        fig, ax = plt.subplots()

        sentiment_counts.reindex(
            ["Positive", "Negative", "Neutral"],
            fill_value=0
        ).plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Number of Tweets")
        ax.set_title("Twitter Sentiment Distribution")

        st.pyplot(fig)

        # Download results

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Results",
            data=csv_data,
            file_name="sentiment_results.csv",
            mime="text/csv"
        )


st.divider()



# FOOTER


st.markdown(
    """
    <div style="text-align:center">
        <p>Twitter Sentiment Analysis Project</p>
        <p>Built using Python, NLP, NLTK and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
