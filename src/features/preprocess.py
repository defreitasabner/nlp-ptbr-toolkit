import unicodedata

import pandas as pd
import nltk
from nltk.corpus import stopwords
import spacy


NLP = spacy.load("pt_core_news_sm")


def remover_acentos(texto: str) -> str:
    '''Remove acentos dos caracteres de um texto.'''
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


def tratar_textos(
    textos: pd.Series | list[str],
    domain_stopwords: list[str] = []
) -> list[str]:
    '''Tranforma os caracteres dos textos em minúsculos, além de remover acentos, stopwords e caracteres não alfabéticos.'''
    nltk.download('stopwords', quiet = True)
    domain_stopwords = set(remover_acentos(palavra.lower()) for palavra in domain_stopwords)
    pt_stopwords = set(remover_acentos(stopword.lower()) for stopword in stopwords.words('portuguese'))
    textos_tratados = []
    for texto in textos:
        doc = NLP(texto)
        tokens_tratados = []
        for token in doc:
            if token.is_alpha and not token.is_stop:
                token_text = remover_acentos(token.lemma_.lower())
                if not token_text in pt_stopwords and not token_text in domain_stopwords:
                    tokens_tratados.append(token_text)
        textos_tratados.append(' '.join(tokens_tratados))
    return textos_tratados
