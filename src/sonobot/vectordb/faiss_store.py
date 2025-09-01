from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import os
import json
import faiss
import numpy as np

@dataclass
class VDoc:
    id: str
    text: str
    meta: Dict

class FAISSStore:
    def __init__(self, index_dir: str, dim: int):
        self.index_dir = index_dir
        os.makedirs(index_dir, exist_ok=True)
        self.index_path = os.path.join(index_dir, 'index.faiss')
        self.meta_path = os.path.join(index_dir, 'meta.jsonl')
        self.dim = dim
        self.index = None
        self.docs: List[VDoc] = []

    def _new_index(self):
        idx = faiss.IndexFlatIP(self.dim)   # using cosine with normalized vectors
        return idx

    def add(self, embeddings: np.ndarray, docs: List[VDoc]):
        assert embeddings.shape[0] == len(docs)
        if self.index is None:
            self.index = self._new_index()
        # normalize
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.docs.extend(docs)

    def save(self):
        if self.index is None:
            self.index = self._new_index()
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, 'w', encoding='utf-8') as f:
            for d in self.docs:
                f.write(json.dumps({"id": d.id, "text": d.text, "meta": d.meta}, ensure_ascii=False) + "\n")

    def load(self):
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
        else:
            self.index = self._new_index()
        self.docs = []
        if os.path.exists(self.meta_path):
            with open(self.meta_path, 'r', encoding='utf-8') as f:
                for ln in f:
                    j = json.loads(ln)
                    self.docs.append(VDoc(j['id'], j['text'], j['meta']))

    def search(self, query_embeddings: np.ndarray, k: int) -> Tuple[np.ndarray, List[List[VDoc]]]:
        assert self.index is not None
        faiss.normalize_L2(query_embeddings)
        D, I = self.index.search(query_embeddings, k)
        out_docs: List[List[VDoc]] = []
        for row in I:
            out_docs.append([self.docs[i] for i in row if i >= 0 and i < len(self.docs)])
        return D, out_docs

    def __len__(self):
        return len(self.docs)
