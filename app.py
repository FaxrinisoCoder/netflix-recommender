import os
import requests
import pandas as pd
from flask import Flask, render_template, request
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
from dotenv import load_dotenv

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")

app = Flask(__name__)

# CSV yuklash
movies = pd.read_csv("movies.csv").head(2000).copy()

# Tozalash
movies["title"] = movies["title"].fillna("")
movies["genres"] = movies["genres"].fillna("")
movies["year"] = movies["title"].str.extract(r"\((\d{4})\)")
movies["clean_title"] = movies["title"].str.replace(r"\s*\(\d{4}\)", "", regex=True).str.strip()
movies["genres"] = movies["genres"].str.replace("|", " ", regex=False)

# Similarity
cv = CountVectorizer(stop_words="english")
count_matrix = cv.fit_transform(movies["genres"])
similarity = cosine_similarity(count_matrix)


def get_poster_and_overview(title):
    if not TMDB_API_KEY:
        return {
            "poster": "https://via.placeholder.com/500x750?text=No+API+Key",
            "overview": "TMDB API key topilmadi."
        }

    clean_title = title.split("(")[0].strip()

    url = "https://api.themoviedb.org/3/search/movie"
    params = {
        "api_key": TMDB_API_KEY,
        "query": clean_title
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if data.get("results") and len(data["results"]) > 0:
            movie_data = data["results"][0]
            poster_path = movie_data.get("poster_path")
            overview = movie_data.get("overview") or "Description mavjud emas."

            poster_url = (
                f"https://image.tmdb.org/t/p/w500{poster_path}"
                if poster_path
                else "https://via.placeholder.com/500x750?text=No+Image"
            )

            return {
                "poster": poster_url,
                "overview": overview
            }

        return {
            "poster": "https://via.placeholder.com/500x750?text=No+Image",
            "overview": "TMDB dan ma'lumot topilmadi."
        }

    except Exception:
        return {
            "poster": "https://via.placeholder.com/500x750?text=Error",
            "overview": "Rasm yoki ma'lumotni yuklashda xatolik yuz berdi."
        }


def recommend(movie_name):
    try:
        movie_index = movies[movies["title"] == movie_name].index[0]
        similar_movies = list(enumerate(similarity[movie_index]))
        sorted_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)[1:9]

        result = []
        for item in sorted_movies:
            idx = item[0]
            title = movies.iloc[idx]["title"]
            year = movies.iloc[idx]["year"]
            extra = get_poster_and_overview(title)

            result.append({
                "title": title,
                "year": year if pd.notna(year) else "Noma'lum",
                "poster": extra["poster"],
                "overview": extra["overview"]
            })

        return result
    except Exception:
        return []


@app.route("/", methods=["GET", "POST"])
def index():
    recs = []
    selected_movie = None

    if request.method == "POST":
        selected_movie = request.form.get("movie")
        if selected_movie:
            recs = recommend(selected_movie)

    movie_titles = movies["title"].tolist()

    return render_template(
        "index.html",
        movies=movie_titles,
        recs=recs,
        selected_movie=selected_movie
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)