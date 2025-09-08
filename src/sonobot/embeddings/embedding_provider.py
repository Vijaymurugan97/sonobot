from __future__ import annotations
import os
from functools import lru_cache
from typing import List
import numpy as np

# Disable SSL verification for Hugging Face downloads
os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '1'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''

from sentence_transformers import SentenceTransformer

class EmbeddingProvider:
    def __init__(self, model_name: str | None = None):
        if model_name is None:
            # Compute repo root (parent of 'src') and prefer local model there
            # __file__ = <repo>/src/sonobot/embeddings/embedding_provider.py
            # parents[0]=embeddings, [1]=sonobot, [2]=src, [3]=<repo>
            from pathlib import Path
            project_root = str(Path(__file__).resolve().parents[3])
            local_model = os.path.join(project_root, 'models', 'all-MiniLM-L6-v2')
            print(f"Project root: {project_root}")
            print(f"Checking for local model at: {local_model}")
            print(f"Directory exists: {os.path.exists(local_model)}")
            pytorch_path = os.path.join(local_model, 'pytorch_model.bin')
            safetensors_path = os.path.join(local_model, 'model.safetensors')
            print(f"pytorch_model.bin exists: {os.path.exists(pytorch_path)}")
            print(f"model.safetensors exists: {os.path.exists(safetensors_path)}")
            model_file_exists = (
                os.path.exists(pytorch_path) or
                os.path.exists(safetensors_path)
            )
            if os.path.exists(local_model) and model_file_exists:
                self.model_name = local_model
                print(f"Using local model: {self.model_name}")
            else:
                print(f"Local model not found or incomplete, using online model")
                self.model_name = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
        else:
            self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        self.dim = int(os.getenv('EMBEDDING_DIM', '384'))

    def embed(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(embs, dtype='float32')

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
