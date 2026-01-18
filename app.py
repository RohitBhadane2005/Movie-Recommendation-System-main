import streamlit as st
import pandas as pd
import requests
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# ✅ File path
pickle_file = 'movie_data.pkl'

# ✅ If pickle doesn't exist, create it
if not os.path.exists(pickle_file):
    st.info("Creating movie_data.pkl...")
    # Example movie data
    movies = pd.DataFrame({
        'title': ['Inception', 'Interstellar', 'The Dark Knight', 'Tenet', 'Dunkirk', 
                  'Memento', 'Prestige', 'Avatar', 'Titanic', 'The Matrix'],
        'movie_id': [1,2,3,4,5,6,7,8,9,10],
        'features': ['sci-fi action', 'sci-fi drama', 'action drama', 'sci-fi thriller', 'war thriller',
                     'thriller mystery', 'mystery drama', 'sci-fi adventure', 'romance drama', 'sci-fi action']
    })
    # Cosine similarity based on features
    cv = CountVectorizer()
    count_matrix = cv.fit_transform(movies['features'])
    cosine_sim = cosine_similarity(count_matrix)
    # Save pickle
    with open(pickle_file, 'wb') as f:
        pickle.dump((movies, cosine_sim), f)
    st.success("movie_data.pkl created successfully!")

# ✅ Load pickle
with open(pickle_file, 'rb') as f:
    movies, cosine_sim = pickle.load(f)

# Function to get recommendations
def get_recommendations(title, cosine_sim=cosine_sim):
    idx = movies[movies['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return movies[['title', 'movie_id']].iloc[movie_indices]

# Fetch movie poster (TMDB API)
def fetch_poster(movie_id):
    api_key = '92a2a317dfc76d8551965691787f0d27'  # Replace with your API key
    url = f'https://api.themoviedb.org/3/movie/11{movie_id}?api_key={api_key}'
    response = requests.get(url)
    data = response.json()
    poster_path = data.get('poster_path')
    if poster_path:
        return f"https://image.tmdb.org/t/p/w500{poster_path}"
    else:
        return "https://via.placeholder.com/150"

# Streamlit UI
st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox("Select a movie:", movies['title'].values)

if st.button('Recommend'):
    recommendations = get_recommendations(selected_movie)
    st.write("Top 10 recommended movies:")

    for i in range(0, 10, 5):  # 2 rows
        cols = st.columns(5)
        for col, j in zip(cols, range(i, i+5)):
            if j < len(recommendations):
                movie_title = recommendations.iloc[j]['title']
                movie_id = recommendations.iloc[j]['movie_id']
                poster_url = fetch_poster(movie_id)
                with col:
                    st.image(poster_url, width=130)
                    st.write(movie_title)


# python -m streamlit run "C:\ROHIT CODE\Movie-Recommendation-System-main\app.py"
