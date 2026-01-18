with open('movie_data.pkl', 'rb') as file:
     movies, cosine_sim = pickle.load(file)