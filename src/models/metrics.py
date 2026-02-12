import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def relatorio_metricas_cluster(model: KMeans, X: csr_matrix) -> dict:
    '''Retorna um dicionário com as principais métricas de avaliação de cluster (Silhouette, Davies-Bouldin e Calinski-Harabasz).'''
    return {
        'silhouette_score': silhouette_score(X, model.labels_),
        'davies_bouldin_score': davies_bouldin_score(X.toarray(), model.labels_),
        'calinski_harabasz_score': calinski_harabasz_score(X.toarray(), model.labels_)
    }


def palavras_mais_relevantes_por_cluster(
    X: csr_matrix,
    model: KMeans,
    vectorizer: TfidfVectorizer,
    n = 5
) -> dict:
    '''Retorna um dicionário com as palavras mais relevantes para cada cluster.'''
    df = pd.DataFrame.sparse.from_spmatrix(X, columns = vectorizer.get_feature_names_out())
    df['cluster'] = model.labels_
    centroids = df.groupby('cluster').mean()
    palavras_relevantes_por_cluster = {}
    for cluster in centroids.index:
        top = centroids.loc[cluster].nlargest(n).index
        palavras_relevantes_por_cluster[cluster] = top.tolist()
    return palavras_relevantes_por_cluster
