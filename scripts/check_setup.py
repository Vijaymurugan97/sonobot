#!/usr/bin/env python3
from __future__ import annotations
import os
from pathlib import Path
import sys


def main():
    # Resolve repo root assuming this file is at <repo>/scripts/check_setup.py
    repo_root = Path(__file__).resolve().parents[1]
    print(f"Repo root: {repo_root}")

    # Check model resolution
    try:
        sys.path.insert(0, str(repo_root / 'src'))
        from sonobot.embeddings.embedding_provider import EmbeddingProvider
        ep = EmbeddingProvider()
        model_path = ep.model_name
        print(f"Embedding model: {model_path}")
        if os.path.isdir(model_path):
            sf = Path(model_path) / 'model.safetensors'
            pb = Path(model_path) / 'pytorch_model.bin'
            print(f"- model.safetensors: {'OK' if sf.exists() else 'missing'}")
            print(f"- pytorch_model.bin: {'OK' if pb.exists() else 'missing'} (optional)")
    except Exception as e:
        print(f"Embedding model check failed: {e}")

    # Check docs and index paths
    docs_dir = Path(os.getenv('DOCS_DIR', str(repo_root / 'data' / 'docs')))
    index_dir = Path(os.getenv('INDEX_DIR', str(repo_root / 'indices' / 'faiss')))
    print(f"Docs dir: {docs_dir} ({'exists' if docs_dir.exists() else 'missing'})")
    print(f"Index dir: {index_dir} ({'exists' if index_dir.exists() else 'missing'})")

    # Inspect FAISS store if available
    try:
        sys.path.insert(0, str(repo_root / 'src'))
        from sonobot.vectordb.faiss_store import FAISSStore
        from sonobot.embeddings.embedding_provider import EmbeddingProvider as EP2
        ep2 = EP2()
        store = FAISSStore(str(index_dir), dim=ep2.dim)
        store.load()
        print(f"FAISS index file: {(index_dir / 'index.faiss')} ({'exists' if (index_dir / 'index.faiss').exists() else 'missing'})")
        print(f"FAISS meta file: {(index_dir / 'meta.jsonl')} ({'exists' if (index_dir / 'meta.jsonl').exists() else 'missing'})")
        print(f"Loaded docs in store: {len(store)}")
    except Exception as e:
        print(f"FAISS check failed: {e}")

    # LLM backend summary
    backend = os.getenv('GEN_BACKEND')
    if not backend:
        import platform
        backend = 'gpt4all' if platform.system() == 'Windows' else 'local-llama'
    print(f"Backend: {backend}")
    if backend == 'gpt4all':
        models_dir = Path(os.getenv('MODELS_DIR', str(repo_root / 'models')))
        model_file = os.getenv('GPT4ALL_MODEL', 'orca-mini-3b.gguf')
        gguf = models_dir / model_file
        print(f"- MODELS_DIR: {models_dir}")
        print(f"- GPT4ALL_MODEL: {model_file} ({'exists' if gguf.exists() else 'missing'})")
    elif backend == 'local-llama':
        llama_path = Path(os.getenv('LLAMA_MODEL_PATH', repo_root / 'models' / 'llama-7b.Q4_K_M.gguf'))
        print(f"- LLAMA_MODEL_PATH: {llama_path} ({'exists' if llama_path.exists() else 'missing'})")
    elif backend == 'openai':
        has_key = bool(os.getenv('OPENAI_API_KEY'))
        print(f"- OPENAI_API_KEY: {'set' if has_key else 'missing'}")


if __name__ == '__main__':
    main()
