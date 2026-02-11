from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def avaliar_cluster(model: KMeans, X: csr_matrix) -> dict:
    '''Calcula as métricas de avaliação do cluster e retorna um dicionário com os resultados.'''
    return {
        'silhouette_score': silhouette_score(X, model.labels_),
        'davies_bouldin_score': davies_bouldin_score(X.toarray(), model.labels_),
        'calinski_harabasz_score': calinski_harabasz_score(X.toarray(), model.labels_)
    }
