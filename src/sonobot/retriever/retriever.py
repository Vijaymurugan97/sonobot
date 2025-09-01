from __future__ import annotations
import os
from typing import List, Dict
import numpy as np
from rank_bm25 import BM25Okapi

from ..embeddings.embedding_provider import EmbeddingProvider
from ..vectordb.faiss_store import FAISSStore, VDoc

class Retriever:
    def __init__(self, store: FAISSStore, embedder: EmbeddingProvider, bm25_weight: float = 0.35):
        self.store = store
        self.embedder = embedder
        self.bm25_weight = float(os.getenv('HYBRID_BM25_WEIGHT', bm25_weight))
        # Build BM25 corpus
        self.corpus_tokens = [d.text.split() for d in self.store.docs]
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None

    def retrieve(self, query: str, top_k: int = 6) -> List[VDoc]:
        # Dense
        q_emb = self.embedder.embed_one(query).reshape(1, -1)
        D, D_docs = self.store.search(q_emb, max(top_k, 10))
        dense_rank = D[0].tolist(); dense_docs = D_docs[0]
        # BM25
        if self.bm25 is not None and self.bm25_weight > 0:
            scores = self.bm25.get_scores(query.split())
            top_idx = np.argsort(scores)[::-1][:max(top_k, 10)]
            bm25_docs = [self.store.docs[i] for i in top_idx]
            bm25_scores = [scores[i] for i in top_idx]
        else:
            bm25_docs, bm25_scores = [], []
        # Fuse
        scored: Dict[str, float] = {}
        for d, s in zip(dense_docs, dense_rank):
            scored[d.id] = scored.get(d.id, 0.0) + (1.0 - self.bm25_weight) * float(s)
        for d, s in zip(bm25_docs, bm25_scores):
            scored[d.id] = scored.get(d.id, 0.0) + self.bm25_weight * float(s)
        # sort by fused score
        id2doc = {d.id: d for d in (dense_docs + bm25_docs)}
        ordered = sorted(scored.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [id2doc[i] for i, _ in ordered]
