from __future__ import annotations
from pydantic import BaseModel
import os

class Settings(BaseModel):
    embedding_model: str = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
    embedding_dim: int = int(os.getenv('EMBEDDING_DIM', '384'))
    index_dir: str = os.getenv('INDEX_DIR', 'indices/faiss')
    chunk_size: int = int(os.getenv('CHUNK_SIZE', '1200'))
    chunk_overlap: int = int(os.getenv('CHUNK_OVERLAP', '200'))
    top_k: int = int(os.getenv('TOP_K', '6'))
    hybrid_bm25_weight: float = float(os.getenv('HYBRID_BM25_WEIGHT', '0.35'))
    gen_backend: str = os.getenv('GEN_BACKEND', 'local-llama')
    app_title: str = os.getenv('APP_TITLE', 'SonoBot – Markdown RAG')
