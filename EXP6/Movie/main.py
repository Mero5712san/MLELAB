import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity

movies = pd.read_csv("movies.csv") 
ratings = pd.read_csv("ratings.csv") 

def content_rec(movie_title, n=3):
    vec = TfidfVectorizer(stop_words='english')
    tfidf = vec.fit_transform(movies['genres'])

    sim = linear_kernel(tfidf, tfidf)

    idx_map = pd.Series(movies.index, index=movies['title']).drop_duplicates()
    idx = idx_map[movie_title]

    scores = list(enumerate(sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    scores = scores[1:n+1]
    movie_idx = [i[0] for i in scores]

    return movies['title'].iloc[movie_idx].tolist()

def collab_rec(user, n=3):
    mat = ratings.pivot_table(index='userId', columns='movieId', values='rating')
    sim = cosine_similarity(mat.fillna(0))

    sim_df = pd.DataFrame(sim, index=mat.index, columns=mat.index)
    sim_users = sim_df[user].sort_values(ascending=False)[1:3].index

    sim_ratings = ratings[ratings['userId'].isin(sim_users)]
    seen = ratings[ratings['userId'] == user]['movieId'].tolist()
    cand = sim_ratings[~sim_ratings['movieId'].isin(seen)]

    recs = cand.groupby('movieId')['rating'].mean().sort_values(ascending=False).head(n)
    return movies[movies['movieId'].isin(recs.index)]['title'].tolist()

if __name__ == "__main__":
    print("=== Content-Based Example ===")
    movie = "It Comes at Night (2017)" # guys change the movie name as per your wish
    print(f"Because you liked '{movie}', try:")
    print(content_rec(movie))

    print("\n=== Collaborative Example ===")
    user = 1
    print(f"Recommendations for User {user}:")
    print(collab_rec(user))
