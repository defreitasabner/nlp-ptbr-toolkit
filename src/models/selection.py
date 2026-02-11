import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from multiprocessing import Pool, cpu_count

from src.features.transform import vetorizar_tfidf


def buscar_melhores_parametros(
    textos: list[str] | pd.Series,
    max_features_range: range = range(10, 31, 10),
    n_gram_range: tuple[int, int] = (1, 1),
    max_df: int | float = 0.8,
    min_df: int | float = 2,
    n_clusters_range: range = range(2, 11)
) -> pd.DataFrame:
    search_result = []
    for max_features in max_features_range:
        bag_of_words, _ = vetorizar_tfidf(
            textos,
            max_features = max_features,
            max_df = max_df,
            min_df = min_df,
            ngram_range = n_gram_range
        )
        for n_clusters in n_clusters_range:
            kmeans = KMeans(n_clusters = n_clusters, random_state = 42)
            kmeans.fit(bag_of_words)
            search_result.append({
                'max_features': max_features,
                'n_clusters': n_clusters, 
                'silhouette_score': silhouette_score(bag_of_words, kmeans.labels_),
                'davies_bouldin_score': davies_bouldin_score(bag_of_words.toarray(), kmeans.labels_),
                'calinski_harabasz_score': calinski_harabasz_score(bag_of_words.toarray(), kmeans.labels_)
            })
    return pd.DataFrame(search_result)


def __avaliar_tfidf_kmeans(
    params: dict,
    textos: list[str] | pd.Series,
    max_df: int | float,
    min_df: int | float,
    n_gram_range: tuple[int, int]
) -> dict:
    max_features = params['max_features']
    n_clusters = params['n_clusters']
    
    bag_of_words, _ = vetorizar_tfidf(
        textos,
        max_features = max_features,
        max_df = max_df,
        min_df = min_df,
        ngram_range = n_gram_range
    )
    
    kmeans = KMeans(n_clusters = n_clusters, random_state = 42)
    kmeans.fit(bag_of_words)
    
    return {
        'max_features': max_features,
        'n_clusters': n_clusters,
        'silhouette_score': silhouette_score(bag_of_words, kmeans.labels_),
        'davies_bouldin_score': davies_bouldin_score(bag_of_words.toarray(), kmeans.labels_),
        'calinski_harabasz_score': calinski_harabasz_score(bag_of_words.toarray(), kmeans.labels_)
    }


def buscar_melhores_parametros_parallel(
    textos: list[str] | pd.Series,
    max_features_range: range = range(10, 31, 10),
    n_gram_range: tuple[int, int] = (1, 1),
    max_df: int | float = 0.8,
    min_df: int | float = 2,
    n_clusters_range: range = range(2, 11),
    n_jobs: int = -1
) -> pd.DataFrame:

    params_list = [
        {'max_features': mf, 'n_clusters': nc}
            for mf in max_features_range
                for nc in n_clusters_range
    ]
    
    n_workers = cpu_count() if n_jobs == -1 else n_jobs
    
    with Pool(n_workers) as pool:
        search_result = pool.starmap(
            __avaliar_tfidf_kmeans,
            [(params, textos, max_df, min_df, n_gram_range) for params in params_list]
        )
    
    return pd.DataFrame(search_result)
