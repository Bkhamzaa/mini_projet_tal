from collections import defaultdict
import math

def bm25_score(query_terms, index, tf, idf, doc_lengths, avgdl, k1=1.2, b=0.75):
    scores = defaultdict(float)
    for term in query_terms:
        if term not in idf:
            continue
        term_idf = idf[term]
        postings = index.get(term, {})
        for doc_id, positions in postings.items():
            f_td = tf[doc_id][term]
            denom = f_td + k1 * (1 - b + b * doc_lengths[doc_id] / avgdl)
            score = term_idf * (f_td * (k1 + 1)) / denom
            scores[doc_id] += score
    return scores
