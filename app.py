# app/app.py
import streamlit as st
import json
import os
import pandas as pd
from collections import defaultdict
from src.preprocess import normalize_text, WHITELIST
from src.tokenizer import tokenize_and_lemmatize
from src.bm25 import bm25_score

# --------- Config / paths (adjust if needed) ----------
DATA_FOLDER = "data"          # raw .txt documents
INDEX_FOLDER = "index"        # contains index.json, vocab.csv, docs.csv

INDEX_PATH = os.path.join(INDEX_FOLDER, "index.json")
VOCAB_PATH = os.path.join(INDEX_FOLDER, "vocab.csv")
DOCS_PATH  = os.path.join(INDEX_FOLDER, "docs.csv")

TOP_K = 10
SNIPPET_CHARS = 200   # characters around match to show

# --------- Helpers ----------
def load_index(index_path=INDEX_PATH):
    with open(index_path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_vocab(vocab_path=VOCAB_PATH):
    return pd.read_csv(vocab_path)

def load_docs_metadata(docs_path=DOCS_PATH):
    return pd.read_csv(docs_path)

def load_documents_text(folder=DATA_FOLDER):
    docs = {}
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith(".txt"):
            continue
        path = os.path.join(folder, fname)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        docs[fname] = text
    return docs

def build_tf_from_index(index):
    """Build tf counters from index postings (tf[doc][term] = freq)."""
    tf = defaultdict(lambda: defaultdict(int))
    for term, postings in index.items():
        for doc_id, positions in postings.items():
            tf[doc_id][term] = len(positions)
    return tf

def extract_title_from_text(text):
    """Try to get a title: first non-empty line (fallback to filename)."""
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s[:200]
    return "Untitled"

def make_snippet(original_text, normalized_query_terms):
    """
    Find first occurrence of any normalized query term in normalized doc text,
    then return a surrounding snippet from the original text for readability.
    If not found, return the first characters of the original text.
    """
    if not original_text:
        return ""
    norm_doc = normalize_text(original_text)
    # try to find first occurrence of any term
    match_pos = None
    matched_term = None
    for term in normalized_query_terms:
        # look for whole-token occurrences in normalized text
        # add spaces to avoid matching substrings
        idx = norm_doc.find(" " + term + " ")
        if idx == -1:
            # try start-of-text
            if norm_doc.startswith(term + " "):
                idx = 0
        if idx != -1 and (match_pos is None or idx < match_pos):
            match_pos = idx
            matched_term = term

    if match_pos is None:
        # fallback: return start of original text
        return original_text.strip()[:SNIPPET_CHARS] + ("..." if len(original_text) > SNIPPET_CHARS else "")

    # map normalized match_pos (chars) to approximate original char position
    # We will locate the matched term in the original text by searching for the term (case-insensitive)
    # This is heuristic but usually works for short snippets.
    import re
    pattern = re.compile(re.escape(matched_term), flags=re.IGNORECASE)
    m = pattern.search(original_text)
    if m:
        start = max(0, m.start() - SNIPPET_CHARS // 2)
        end = min(len(original_text), m.end() + SNIPPET_CHARS // 2)
        snippet = original_text[start:end].strip()
        # highlight matched terms (simple)
        for t in set(normalized_query_terms):
            snippet = re.sub(f"(?i)({re.escape(t)})", r"**\1**", snippet)
        if start > 0:
            snippet = "..." + snippet
        if end < len(original_text):
            snippet = snippet + "..."
        return snippet
    else:
        # final fallback: use normalized doc substring mapped back to original first chars
        return original_text.strip()[:SNIPPET_CHARS] + ("..." if len(original_text) > SNIPPET_CHARS else "")

# --------- Load resources ----------
st.set_page_config(page_title="Mini moteur de recherche — Réanimation", layout="centered")
st.title("🔎 Mini moteur de recherche (BM25) — Réanimation")

if not (os.path.exists(INDEX_PATH) and os.path.exists(VOCAB_PATH) and os.path.exists(DOCS_PATH)):
    st.error("Index files not found. Run your indexing pipeline (main.py) first to create index/index.json, index/vocab.csv, index/docs.csv.")
    st.stop()

index = load_index()
vocab = load_vocab()
docs_meta = load_docs_metadata()
docs_texts = load_documents_text()
tf = build_tf_from_index(index)
idf = dict(zip(vocab["term"], vocab["idf"])) if "idf" in vocab.columns else {r["term"]: r.get("idf", 0.0) for _, r in vocab.iterrows()}
doc_lengths = dict(zip(docs_meta["doc_id"], docs_meta["length"])) if "length" in docs_meta.columns else {k: len(v.split()) for k, v in docs_texts.items()}
avgdl = sum(doc_lengths.values()) / max(1, len(doc_lengths))

# --------- Query input ----------
query = st.text_input("Entrez votre requête (ex: SDRA immunodéprimé pronostic)", key="query_input")
k = st.number_input("Top K résultats", min_value=1, max_value=50, value=TOP_K, step=1)

if query:
    # Normalize + lemmatize query using same pipeline
    normalized_query = normalize_text(query)
    q_tokens = tokenize_and_lemmatize(normalized_query)
    if not q_tokens:
        st.warning("Après normalisation/lemmatisation, la requête est vide. Essayez d'autres mots-clés.")
    else:
        # BM25 scoring
        scores = bm25_score(q_tokens, index, tf, idf, doc_lengths, avgdl)
        if not scores:
            st.info("Aucun document trouvé pour cette requête (termes absents de l'index).")
        else:
            # sort and show top K
            sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
            st.write(f"Résultats (Top {len(sorted_docs)}) — requête: **{query}**")
            for rank, (doc_id, score) in enumerate(sorted_docs, start=1):
                # title: try docs_meta or extract from file content
                title = None
                if "title" in docs_meta.columns:
                    row = docs_meta[docs_meta["doc_id"] == doc_id]
                    if not row.empty:
                        title = str(row.iloc[0]["title"])
                if not title:
                    # extract from raw text
                    raw_text = docs_texts.get(doc_id, "")
                    title = extract_title_from_text(raw_text) or doc_id

                raw_text = docs_texts.get(doc_id, "")
                snippet = make_snippet(raw_text, q_tokens)

                st.markdown(f"**{rank}. {title}**  \nScore: `{score:.4f}`  \n**Fichier:** `{doc_id}`")
                st.markdown(snippet)
                st.markdown("---")
