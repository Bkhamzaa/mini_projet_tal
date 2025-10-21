import spacy
from spacy.lang.fr.stop_words import STOP_WORDS

from src.preprocess import WHITELIST

nlp = spacy.load("fr_core_news_md", disable=["ner"])
stopwords = set(STOP_WORDS) - WHITELIST

def tokenize_and_lemmatize(text):
    doc = nlp(text)
    tokens = []
    for tok in doc:
        if tok.is_space or tok.is_punct:
            continue
        lemma = tok.lemma_.lower()
        if tok.text in WHITELIST:
            lemma = tok.text
        if lemma not in stopwords and (len(lemma) > 1 or lemma in WHITELIST):
            tokens.append(lemma)
    return tokens
