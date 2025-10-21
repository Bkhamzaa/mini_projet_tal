import os, glob, json
from tqdm import tqdm
import pandas as pd
from src.preprocess import normalize_text
from src.tokenizer import tokenize_and_lemmatize
from src.indexer import build_tf_df_idf, build_inverted_index

def load_corpus(folder="data"):
    corpus = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            corpus[os.path.basename(path)] = f.read()
    return corpus

def main():
    corpus = load_corpus()
    print(f"Loaded {len(corpus)} documents.")

    cleaned = {doc: normalize_text(txt) for doc, txt in tqdm(corpus.items())}
    tokens = {doc: tokenize_and_lemmatize(txt) for doc, txt in tqdm(cleaned.items())}

    tf, df, idf = build_tf_df_idf(tokens)
    index = build_inverted_index(tokens)

    doc_lengths = {doc: len(tok_list) for doc, tok_list in tokens.items()}
    avgdl = sum(doc_lengths.values()) / len(doc_lengths)

    # Save vocab and doc metadata
    pd.DataFrame([{"term": t, "df": df[t], "idf": idf[t]} for t in idf]).to_csv("index/vocab.csv", index=False)
    pd.DataFrame([{"doc_id": d, "length": doc_lengths[d]} for d in doc_lengths]).to_csv("index/docs.csv", index=False)

    print("Index built and saved successfully!")

if __name__ == "__main__":
    main()
