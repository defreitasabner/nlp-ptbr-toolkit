import math

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from wordcloud import WordCloud


def grafico_frequencia_palavras(textos: list[str], n_palavras: int = 20):
    all_text = ' '.join(textos)
    tokenizer = nltk.tokenize.WordPunctTokenizer()
    tokens = tokenizer.tokenize(all_text)
    freq_dist = nltk.FreqDist(tokens)
    most_common = freq_dist.most_common(n_palavras)
    palavras, frequencias = zip(*most_common)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=frequencias, y=palavras, palette='viridis')
    plt.title('Frequência das Palavras Mais Comuns')
    plt.xlabel('Frequência')
    plt.ylabel('Palavra')
    plt.show()


def gerar_wordcloud(textos: list[str], title: str) -> None:
    wordcloud = WordCloud(
            width = 800, 
            height = 400, 
            background_color = 'black',
        ) \
        .generate(' '.join(textos))
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    plt.show()


def grafico_palavras_por_cluster(
    df: pd.DataFrame, 
    text_col: str, 
    cluster_col: str = 'cluster', 
    n: int = 5
) -> None:
    qtd_clusters = df[cluster_col].nunique()
    fig, axes = plt.subplots(nrows = int(math.ceil(qtd_clusters /  2)), ncols = 2, figsize = (20, 15))
    axes = axes.flatten()

    for i in range(qtd_clusters):
        query = df[cluster_col] == i
        all_text = ' '.join(df[query][text_col])
        tokenizer = nltk.tokenize.WordPunctTokenizer()
        tokens = tokenizer.tokenize(all_text)
        freq_dist = nltk.FreqDist(tokens)
        most_common = freq_dist.most_common(n)
        palavras, frequencias = zip(*most_common)
        sns.barplot(x = frequencias, hue = palavras, palette='viridis', ax = axes[i])
        axes[i].set_title(f'Cluster {i}')
    fig.tight_layout()
