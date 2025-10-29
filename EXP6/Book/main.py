import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity

books = pd.read_csv("books.csv")
ratings = pd.read_csv("ratings.csv")
ratings = ratings.rename(columns={"user_id": "userId", "book_id": "bookId"})

def content_rec(book_title, n=3):
    vec = TfidfVectorizer(stop_words="english")
    tfidf = vec.fit_transform(books["authors"].fillna(""))

    sim = linear_kernel(tfidf, tfidf)

    idx_map = pd.Series(books.index, index=books["title"]).drop_duplicates()
    idx = idx_map[book_title]

    scores = list(enumerate(sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    scores = scores[1 : n + 1]
    book_idx = [i[0] for i in scores]

    return books["title"].iloc[book_idx].tolist()

def collab_rec(user, n=3):
    mat = ratings.pivot_table(index="userId", columns="bookId", values="rating")
    sim = cosine_similarity(mat.fillna(0))

    sim_df = pd.DataFrame(sim, index=mat.index, columns=mat.index)
    sim_users = sim_df[user].sort_values(ascending=False)[1:3].index

    sim_ratings = ratings[ratings["userId"].isin(sim_users)]
    seen = ratings[ratings["userId"] == user]["bookId"].tolist()
    cand = sim_ratings[~sim_ratings["bookId"].isin(seen)]

    recs = cand.groupby("bookId")["rating"].mean().sort_values(ascending=False).head(n)
    return books[books["book_id"].isin(recs.index)]["title"].tolist()

if __name__ == "__main__":
    print("=== Content-Based Example ===")
    book = "Harry Potter and the Sorcerer's Stone (Harry Potter, #1)"  # guys change the book name as per your wish
    print(f"Because you liked '{book}', try:")
    print(content_rec(book))

    print("\n=== Collaborative Example ===")
    user = 314
    print(f"Recommendations for User {user}:")
    print(collab_rec(user))
