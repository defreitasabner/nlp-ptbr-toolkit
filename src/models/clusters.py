import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


def gerar_clusters(X: csr_matrix, n_clusters: int) -> KMeans:
    kmeans = KMeans(n_clusters = n_clusters, random_state = 42)
    kmeans.fit(X)
    return kmeans
