import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


def vetorizar_tfidf(
    textos: list[str] | pd.Series, 
    max_features: int = 100,
    max_df: int | float = 0.8,
    min_df: int | float = 2,
    ngram_range: tuple[int, int] = (1, 2)
) -> tuple[csr_matrix, TfidfVectorizer]:
    vectorizer = TfidfVectorizer(
        lowercase = False,
        max_df = max_df,
        min_df = min_df,
        max_features = max_features, 
        ngram_range = ngram_range
    )
    bag_of_words = vectorizer.fit_transform(textos)
    return bag_of_words, vectorizer
