# app/ingest/embedder.py
from __future__ import annotations
from typing import List
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_MAX_FEATURES = int(os.getenv("TFIDF_MAX_FEATURES", "50000"))
DEFAULT_NGRAM = (1, 2)

class Embedder:
    """
    TF-IDF based embedder (no GPU/DLL). 
    - During ingest (fit=True): fit on all chunks and persist vectorizer to PERSIST_DIR/tfidf_vectorizer.pkl
    - During query (fit=False): load persisted vectorizer and transform the query.
    """
    def __init__(self, persist_dir: str | None = None):
        self.persist_dir = persist_dir or os.getenv("PERSIST_DIR", "./rag_store")
        os.makedirs(self.persist_dir, exist_ok=True)
        self.vpath = os.path.join(self.persist_dir, "tfidf_vectorizer.pkl")
        self.vectorizer: TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), max_features=80000 )
        if os.path.exists(self.vpath):
            self.vectorizer = joblib.load(self.vpath)

    def encode(self, texts: List[str], fit: bool = False) -> List[List[float]]:
        if fit or self.vectorizer is None:
            # Fit a new vectorizer on the corpus (ingest phase)
            self.vectorizer = TfidfVectorizer(
                max_features=DEFAULT_MAX_FEATURES, ngram_range=DEFAULT_NGRAM
            )
            X = self.vectorizer.fit_transform(texts)
            joblib.dump(self.vectorizer, self.vpath)
        else:
            # Transform using persisted vectorizer (query phase)
            X = self.vectorizer.transform(texts)

        # Convert sparse rows to dense lists
        return [row.toarray().ravel().astype("float32").tolist() for row in X]

