import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_data():
    return pd.read_csv("dataset.csv")

def create_similarity_matrix(df):
    vectorizer = CountVectorizer()
    count_matrix = vectorizer.fit_transform(df["genres"])
    similarity = cosine_similarity(count_matrix)
    return similarity

def recommend(movie_name, df, similarity):
    if movie_name not in df["title"].values:
        print("Movie not found.")
        return

    index = df[df["title"] == movie_name].index[0]
    scores = list(enumerate(similarity[index]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:6]

    print("\nRecommended Movies:")
    for i in sorted_scores:
        print(df.iloc[i[0]]["title"])

if __name__ == "__main__":
    df = load_data()
    similarity = create_similarity_matrix(df)
    movie = input("Enter movie name: ")
    recommend(movie, df, similarity)