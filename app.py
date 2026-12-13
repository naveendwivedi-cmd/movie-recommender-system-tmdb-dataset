import pickle

import streamlit as st
import requests

from huggingface_hub import hf_hub_download


# Page configuration
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide"
)


# Load model files from Hugging Face
@st.cache_resource
def load_model():

    movie_path = hf_hub_download(
        repo_id="naveendwivedijajlksl/movie-recommendation-model",
        filename="movie_list.pkl"
    )

    similarity_path = hf_hub_download(
        repo_id="naveendwivedijajlksl/movie-recommendation-model",
        filename="similarity.pkl"
    )

    with open(movie_path, "rb") as file:
        movies = pickle.load(file)

    with open(similarity_path, "rb") as file:
        similarity = pickle.load(file)

    return movies, similarity


movies, similarity = load_model()


# Fetch movie poster from TMDB
def fetch_poster(movie_id):

    api_key = st.secrets["TMDB_API_KEY"]

    url = f"https://api.themoviedb.org/3/movie/{movie_id}"

    try:
        response = requests.get(
            url,
            params={
                "api_key": api_key,
                "language": "en-US"
            },
            timeout=10
        )

        response.raise_for_status()
        data = response.json()

        poster_path = data.get("poster_path")

        if poster_path:
            return (
                "https://image.tmdb.org/t/p/w500/"
                + poster_path
            )

    except requests.RequestException:
        pass

    return None


# Recommendation function
def recommend(movie):

    index = movies[movies["title"] == movie].index[0]

    distances = sorted(
        list(enumerate(similarity[index])),
        reverse=True,
        key=lambda x: x[1]
    )

    recommended_movie_names = []
    recommended_movie_posters = []

    for i in distances[1:6]:

        movie_id = movies.iloc[i[0]].movie_id

        recommended_movie_names.append(
            movies.iloc[i[0]].title
        )

        recommended_movie_posters.append(
            fetch_poster(movie_id)
        )

    return recommended_movie_names, recommended_movie_posters


# Streamlit frontend
st.title("🎬 Movie Recommender System")

st.write(
    "Discover movies similar to your favourite movie!"
)

movie_list = movies["title"].values

selected_movie = st.selectbox(
    "Type or select a movie from the dropdown",
    movie_list
)


if st.button("Show Recommendation", type="primary"):

    recommended_names, recommended_posters = recommend(
        selected_movie
    )

    cols = st.columns(5)

    for col, name, poster in zip(
        cols,
        recommended_names,
        recommended_posters
    ):

        with col:

            st.subheader(name)

            if poster:
                st.image(
                    poster,
                    use_container_width=True
                )
            else:
                st.info("Poster unavailable")
