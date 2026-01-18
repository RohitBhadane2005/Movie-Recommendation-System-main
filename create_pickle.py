import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ✅ Example movie data
movies = pd.DataFrame({
    'title': ['Inception', 'Interstellar', 'The Dark Knight', 'Tenet', 'Dunkirk', 
              'Memento', 'Prestige', 'Avatar', 'Titanic', 'The Matrix'],
    'movie_id': [1,2,3,4,5,6,7,8,9,10],
    'features': ['sci-fi action', 'sci-fi drama', 'action drama', 'sci-fi thriller', 'war thriller',
                 'thriller mystery', 'mystery drama', 'sci-fi adventure', 'romance drama', 'sci-fi action']
})

# ✅ Create a simple cosine similarity matrix based on dummy features
# (In real projects, you would use proper feature vectors)
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer()
count_matrix = cv.fit_transform(movies['features'])
cosine_sim = cosine_similarity(count_matrix)

# ✅ Save movies and cosine_sim together
with open('movie_data.pkl', 'wb') as file:
    pickle.dump((movies, cosine_sim), file)

print("✅ movie_data.pkl created successfully in the same folder as app.py!")
