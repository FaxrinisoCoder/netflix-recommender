import requests
from flask import Flask, render_template, request
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
from dotenv import load_dotenv
import os

load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

app = Flask(__name__)

movies = pd.read_csv("movies.csv")
movies = movies.head(2000)

# yilni ajratamiz
movies['year'] = movies['title'].str.extract(r'\((\d{4})\)')
movies['genres'] = movies['genres'].str.replace('|', ' ')

# FAKE poster (rasm)
movies['poster'] = "https://via.placeholder.com/300x450?text=Movie"

cv = CountVectorizer()
count_matrix = cv.fit_transform(movies['genres'])
similarity = cosine_similarity(count_matrix)
def get_poster(title):
    api_key = TMDB_API_KEY
    url = f"https://api.themoviedb.org/3/search/movie?api_key={api_key}&query={title}"

    try:
        data = requests.get(url).json()
        poster_path = data['results'][0]['poster_path']
        return "https://image.tmdb.org/t/p/w500" + poster_path
    except:
        return "https://via.placeholder.com/300x450?text=No+Image"

def recommend(movie_name):
    try:
        movie_index = movies[movies['title'] == movie_name].index[0]
        similar_movies = list(enumerate(similarity[movie_index]))
        sorted_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)[1:7]

        result = []
        for i in sorted_movies:
            title = movies.iloc[i[0]].title
            result.append({
                "title": title,
                "year": movies.iloc[i[0]].year,
                "poster": get_poster(title)
            })

        return result
    except:
        return []
@app.route('/', methods=['GET', 'POST'])
def index():
    recs = []
    if request.method == 'POST':
        movie = request.form['movie']
        recs = recommend(movie)

    return render_template(
        'index.html',
        movies=movies,
        recs=recs
    )

if __name__ == '__main__':
    app.run(debug=True)