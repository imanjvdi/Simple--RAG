# app/store/vector_db.py
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import os, json
import numpy as np
from sklearn.neighbors import NearestNeighbors

def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Row-wise L2 normalization: x / ||x||_2
    """
    if x.ndim == 1:
        norm = np.linalg.norm(x) + eps
        return x / norm
    norms = np.linalg.norm(x, axis=1, keepdims=True) + eps
    return x / norms


class VectorStore:
    """
    Lightweight vector store using scikit-learn NearestNeighbors (cosine).
    Persists embeddings + docs + metadatas to disk in `persist_dir`.
    """

    def __init__(self, persist_dir: str):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.emb_path = os.path.join(self.persist_dir, "embeddings.npy")
        self.meta_path = os.path.join(self.persist_dir, "store.jsonl")

        self._embeddings: Optional[np.ndarray] = None  # shape: (N, D)
        self._docs: List[str] = []
        self._metas: List[Dict[str, Any]] = []
        self._ids: List[str] = []
        self._nn: Optional[NearestNeighbors] = None

        self._load()

    # ---------- Persistence ----------
    def _load(self):
        if os.path.exists(self.emb_path) and os.path.exists(self.meta_path):
            embs = np.load(self.emb_path)
            # اطمینان از نرمال‌سازی
            self._embeddings = _l2_normalize(embs.astype(np.float32))

            self._docs, self._metas, self._ids = [], [], []
            with open(self.meta_path, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    self._docs.append(rec["doc"])
                    self._metas.append(rec["meta"])
                    self._ids.append(rec["id"])
            self._rebuild_index()

    def _save(self):
        if self._embeddings is None:
            return
        # ذخیره‌ی همان نسخه‌ی نرمال‌شده
        np.save(self.emb_path, self._embeddings.astype(np.float32))
        with open(self.meta_path, "w", encoding="utf-8") as f:
            for doc, meta, _id in zip(self._docs, self._metas, self._ids):
                f.write(json.dumps({"doc": doc, "meta": meta, "id": _id}, ensure_ascii=False) + "\n")

    def _rebuild_index(self):
        if self._embeddings is None or len(self._embeddings) == 0:
            self._nn = None
            return
        # cosine distance = 1 - cosine similarity  (smaller is better)
        # brute دقیق‌ترین است و با n_jobs=-1 موازی اجرا می‌شود
        self._nn = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
        self._nn.fit(self._embeddings)

    # ---------- Public API ----------
    def upsert_chunks(
        self,
        doc_id: str,
        chunks: List[Tuple[int, int, str]],
        embeddings: List[List[float]],
        metadata: Dict[str, Any],
    ):
        """
        chunks: list of (start, end, text)
        embeddings: list of vectors for each chunk (same length as chunks)
        """
        embs = np.array(embeddings, dtype=np.float32)
        embs = _l2_normalize(embs)  # نرمال‌سازی قبل از الحاق

        ids = [f"{doc_id}:{i}" for i in range(len(chunks))]
        docs = [c[2] for c in chunks]
        metas: List[Dict[str, Any]] = []
        for (start, end, _txt) in chunks:
            md = dict(metadata)
            md.update({"doc_id": doc_id, "start": start, "end": end})
            metas.append(md)

        if self._embeddings is None:
            self._embeddings = embs
            self._docs = docs
            self._metas = metas
            self._ids = ids
        else:
            # الحاق داده‌های جدید
            self._embeddings = np.vstack([self._embeddings, embs])
            self._docs.extend(docs)
            self._metas.extend(metas)
            self._ids.extend(ids)

        self._save()
        self._rebuild_index()

    def query(
        self,
        query_embeddings: List[List[float]],
        k: int = 5,
        where: Optional[Dict[str, Any]] = None,  # برای PoC استفاده نمی‌شود
    ) -> Dict[str, List[List[Any]]]:
        """
        Returns a dict with keys: ids, documents, metadatas, distances
        distances: cosine distance (0 = best). Use (1 - d) as similarity if needed.
        """
        if self._nn is None or self._embeddings is None or len(self._embeddings) == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        q = np.array(query_embeddings, dtype=np.float32)
        q = _l2_normalize(q)  # نرمال‌سازی کوئری

        nn_k = min(k, len(self._docs))

        # صراحتاً فاصله‌ها را هم می‌خواهیم
        distances, indices = self._nn.kneighbors(q, n_neighbors=nn_k, return_distance=True)

        docs_out: List[str] = []
        metas_out: List[Dict[str, Any]] = []
        ids_out: List[str] = []
        dists_out: List[float] = []

        # فقط برای اولین کوئری (batch size = 1)
        for idx, dist in zip(indices[0], distances[0]):
            doc = self._docs[idx]
            meta = self._metas[idx]
            _id = self._ids[idx]

            # (where) را برای PoC نادیده می‌گیریم
            docs_out.append(doc)
            metas_out.append(meta)
            ids_out.append(_id)
            dists_out.append(float(dist))  # cosine distance (0 → مشابه‌ترین)

        return {
            "ids": [ids_out],
            "documents": [docs_out],
            "metadatas": [metas_out],
            "distances": [dists_out],
        }
