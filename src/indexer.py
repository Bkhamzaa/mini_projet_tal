import math
import json
from collections import Counter, defaultdict

def build_tf_df_idf(corpus_tokens):
    N = len(corpus_tokens)
    tf = {doc: Counter(tokens) for doc, tokens in corpus_tokens.items()}
    df = Counter()
    for doc, counter in tf.items():
        for term in counter:
            df[term] += 1
    idf = {t: math.log(N / df_t) for t, df_t in df.items()}
    return tf, df, idf

def build_inverted_index(corpus_tokens):
    index = defaultdict(lambda: defaultdict(list))
    for doc_id, tokens in corpus_tokens.items():
        for pos, term in enumerate(tokens):
            index[term][doc_id].append(pos)
    index = {term: dict(postings) for term, postings in index.items()}
    with open("index/index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return index
