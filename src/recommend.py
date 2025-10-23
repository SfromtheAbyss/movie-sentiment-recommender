import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def build_document_matrix(corpus_vec):
    # corpus_vec: sparse matrix TF-IDF (n_samples, n_features)
    return corpus_vec

def recommend_by_text(query_text, vectorizer, doc_vectors, titles, top_k=5):
    qv = vectorizer.transform([query_text])
    sims = cosine_similarity(qv, doc_vectors).flatten()
    idx = np.argsort(sims)[::-1][:top_k]
    return [(titles[i], float(sims[i])) for i in idx]