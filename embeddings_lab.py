"""
Module 6 Week B — Lab: Embeddings Comparison

Compare three text representation methods — TF-IDF, GloVe, and
DistilBERT — on the BBC News corpus (5 categories).
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine


def build_tfidf(texts):
    """Build TF-IDF representations for a list of texts.

    Returns (tfidf_matrix, vectorizer).
    """
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    return tfidf_matrix, vectorizer
    pass


def compute_tfidf_similarity(tfidf_matrix):
    """Compute pairwise cosine similarity from a TF-IDF matrix.

    Returns a numpy array of shape (n, n).
    """
    return sklearn_cosine(tfidf_matrix)
    pass


def load_glove(filepath):
    """Load pre-trained GloVe vectors from a text file.

    Returns a dict mapping each word to a numpy array.
    """
    embeddings = {}

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            word, *values = line.split()
            embeddings[word] = np.array(values, dtype=np.float32)

    return embeddings
    pass


def text_to_glove(text, embeddings):
    """Compute the average GloVe embedding for a text.

    Skip out-of-vocabulary words. If every word is OOV, return a zero
    vector of shape (50,).
    """
    words = text.lower().split()
    
    vectors = [embeddings[w] for w in words if w in embeddings]

    if not vectors:
        return np.zeros(50)

    return np.mean(vectors, axis=0)
    pass


def extract_bert_embedding(text, tokenizer, model):
    """Extract a sentence embedding from DistilBERT.

    Returns a numpy array of shape (768,).
    """
    import torch 
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    hidden_states = outputs.last_hidden_state  # (1, tokens, 768)

    attention_mask = inputs["attention_mask"]

    # Mean pooling
    mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    masked = hidden_states * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1)

    embedding = summed / counts

    return embedding.squeeze().numpy()
    pass


def compare_similarities(texts, queries, tfidf_sim, glove_embeddings,
                         bert_model, bert_tokenizer):
    """Compare similarity rankings across TF-IDF, GloVe, and BERT.

    For each query, find the top-3 most similar texts under each method,
    excluding the query itself. Return:

        {query_text: {"tfidf": [(text, score), ...],
                      "glove": [(text, score), ...],
                      "bert":  [(text, score), ...]}}
    """
    results = {}

   
    bert_text_embs = np.array([
        extract_bert_embedding(t, bert_tokenizer, bert_model)
        for t in texts
    ])
    glove_text_embs = np.array([
        text_to_glove(t, glove_embeddings) for t in texts
    ])

    for query in queries:
        results[query] = {}

        # TF-IDF
        q_idx = texts.index(query)
        sims = tfidf_sim[q_idx]

        tfidf_pairs = [
            (texts[i], sims[i])
            for i in range(len(texts)) if i != q_idx
        ]
        tfidf_pairs.sort(key=lambda x: x[1], reverse=True)
        results[query]["tfidf"] = tfidf_pairs[:3]

        # GloVe
        q_vec = text_to_glove(query, glove_embeddings)
        glove_sims = sklearn_cosine([q_vec], glove_text_embs)[0]

        glove_pairs = [
            (texts[i], glove_sims[i])
            for i in range(len(texts)) if texts[i] != query
        ]
        glove_pairs.sort(key=lambda x: x[1], reverse=True)
        results[query]["glove"] = glove_pairs[:3]

        # BERT
        q_vec = extract_bert_embedding(query, bert_tokenizer, bert_model)
        bert_sims = sklearn_cosine([q_vec], bert_text_embs)[0]

        bert_pairs = [
            (texts[i], bert_sims[i])
            for i in range(len(texts)) if texts[i] != query
        ]
        bert_pairs.sort(key=lambda x: x[1], reverse=True)
        results[query]["bert"] = bert_pairs[:3]

    return results
    pass


if __name__ == "__main__":
    import torch
    from transformers import AutoTokenizer, AutoModel

    # Load data
    df = pd.read_csv("data/bbc_news.csv")
    texts = df["text"].tolist()
    print(f"Loaded {len(texts)} texts")

    # Task 1: TF-IDF
    result = build_tfidf(texts)
    if result:
        tfidf_matrix, vectorizer = result
        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
        tfidf_sim = compute_tfidf_similarity(tfidf_matrix)
        if tfidf_sim is not None:
            print(f"TF-IDF similarity matrix shape: {tfidf_sim.shape}")

    # Task 2: GloVe
    glove = load_glove("data/glove_50k_50d.txt")
    if glove:
        print(f"Loaded {len(glove)} GloVe vectors")
        sample_emb = text_to_glove(texts[0], glove)
        if sample_emb is not None:
            print(f"Sample GloVe text embedding shape: {sample_emb.shape}")

    # Task 3: DistilBERT
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    sample_bert = extract_bert_embedding(texts[0], tokenizer, model)
    if sample_bert is not None:
        print(f"Sample BERT embedding shape: {sample_bert.shape}")

    # Task 4: Compare — pick one query per category so the cross-method
    # ranking comparison is not degenerate (the CSV is sorted by category,
    # so texts[:5] would all be from the same one).
    if result and glove and tfidf_sim is not None:
        queries = [df[df["category"] == cat]["text"].iloc[0]
                   for cat in df["category"].unique()]
        comparison = compare_similarities(
            texts, queries, tfidf_sim, glove, model, tokenizer
        )
        if comparison:
            for q in list(comparison.keys())[:2]:
                print(f"\nQuery: {q[:80]}...")
                for method in ["tfidf", "glove", "bert"]:
                    top = comparison[q].get(method, [])
                    print(f"  {method}: {[t[:40] for t, _ in top[:3]]}")
