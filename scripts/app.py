import re
import pickle
import pandas as pd
import streamlit as st
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity


nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")


st.set_page_config(
    page_title="IMDB Movie Recommendation System",
    layout="wide"
)


@st.cache_data
def load_data():
    return pd.read_csv("cleaned_data/imdb_movies_cleaned_data.csv")


@st.cache_resource
def load_models():
    with open("models/tfidf_vectorizer.pkl", "rb") as file:
        tfidf_model = pickle.load(file)

    with open("models/cosine_similarity.pkl", "rb") as file:
        cosine_model = pickle.load(file)

    return tfidf_model, cosine_model


df = load_data()
tfidf, cosine_sim = load_models()

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = text.replace("-", "")
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


def recommend_by_movie(movie_name, top_n):
    matches = df[df["Movie Name"].str.lower() == movie_name.lower()]

    if matches.empty:
        return pd.DataFrame()

    movie_index = matches.index[0]

    scores = list(enumerate(cosine_sim[movie_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    top_movies = scores[1:top_n + 1]

    recommendations = []

    for index, score in top_movies:
        recommendations.append({
            "Movie Name": df.iloc[index]["Movie Name"],
            "Storyline": df.iloc[index]["Storyline"],
            "Similarity Score": round(score, 3)
        })

    return pd.DataFrame(recommendations)


def recommend_by_storyline(user_storyline, top_n):
    cleaned_input = clean_text(user_storyline)

    input_vector = tfidf.transform([cleaned_input])
    tfidf_matrix = tfidf.transform(df["processed_storyline"])

    similarity_scores = cosine_similarity(
        input_vector,
        tfidf_matrix
    ).flatten()

    top_indices = similarity_scores.argsort()[::-1][:top_n]

    recommendations = []

    for index in top_indices:
        recommendations.append({
            "Movie Name": df.iloc[index]["Movie Name"],
            "Storyline": df.iloc[index]["Storyline"],
            "Similarity Score": round(similarity_scores[index], 3)
        })

    return pd.DataFrame(recommendations)


st.title("IMDB Movie Recommendation System Using Storylines")

st.write(
    "This application recommends similar movies based on storyline similarity "
    "using Natural Language Processing, TF-IDF Vectorization, and Cosine Similarity."
)

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Movies", len(df))

with col2:
    st.metric("TF-IDF Features", 5000)


recommendation_type = st.radio(
    "Choose Recommendation Type",
    ["Recommend by Movie Name", "Recommend by Custom Storyline"]
)

top_n = st.selectbox(
    "Select Number of Recommendations",
    [5, 6, 7, 8, 9, 10],
    index=0
)


if recommendation_type == "Recommend by Movie Name":
    movie_list = sorted(df["Movie Name"].unique())

    selected_movie = st.selectbox(
        "Select a Movie",
        movie_list
    )

    if st.button("Recommend Movies"):
        result = recommend_by_movie(selected_movie, top_n)

        if result.empty:
            st.error("Movie not found.")
        else:
            st.subheader(f"Top {top_n} Recommendations for {selected_movie}")

            for _, row in result.iterrows():
                st.markdown(f"### {row['Movie Name']}")
                st.write(row["Storyline"])
                st.write(f"Similarity Score: {row['Similarity Score']}")
                st.divider()


else:
    user_storyline = st.text_area(
        "Enter a Movie Storyline",
        height=150,
        placeholder="Enter a short movie plot or storyline here..."
    )

    if st.button("Recommend Movies"):
        if user_storyline.strip() == "":
            st.warning("Please enter a storyline.")
        else:
            result = recommend_by_storyline(user_storyline, top_n)

            st.subheader(f"Top {top_n} Recommendations Based on Your Storyline")

            for _, row in result.iterrows():
                st.markdown(f"### {row['Movie Name']}")
                st.write(row["Storyline"])
                st.write(f"Similarity Score: {row['Similarity Score']}")
                st.divider()