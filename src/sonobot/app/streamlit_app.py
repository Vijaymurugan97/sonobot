from __future__ import annotations
import os
import sys
import tempfile
from pathlib import Path
import streamlit as st

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from sonobot.embeddings.embedding_provider import EmbeddingProvider
from sonobot.vectordb.faiss_store import FAISSStore
from sonobot.retriever.retriever import Retriever
from sonobot.rag.pipeline import RAGPipeline
from sonobot.indexers.index_md import main as reindex_main

st.set_page_config(page_title=os.getenv('APP_TITLE', 'SonoBot – Markdown RAG'), layout='wide')

st.title(os.getenv('APP_TITLE', 'SonoBot – Markdown RAG'))

INDEX_DIR = os.getenv('INDEX_DIR', 'indices/faiss')
DOCS_DIR = os.getenv('DOCS_DIR', 'data/docs')

# Sidebar: upload
with st.sidebar:
    st.header('Documents')
    uploaded = st.file_uploader('Upload Markdown files', type=['md'], accept_multiple_files=True)
    if uploaded:
        os.makedirs(DOCS_DIR, exist_ok=True)
        for f in uploaded:
            p = Path(DOCS_DIR) / f.name
            p.write_bytes(f.getvalue())
        st.success(f"Saved {len(uploaded)} files to {DOCS_DIR}")
        if st.button('Reindex now'):
            # trigger index build using CLI logic
            import sys
            old_argv = sys.argv
            try:
                sys.argv = ['index_md.py', '--docs', DOCS_DIR, '--index', INDEX_DIR]
                reindex_main()
                st.success('Index rebuilt')
            except Exception as e:
                st.error(f"Error rebuilding index: {str(e)}")
            finally:
                sys.argv = old_argv

# Load index & pipeline
try:
    embedder = EmbeddingProvider()
    store = FAISSStore(INDEX_DIR, dim=embedder.dim)
    store.load()
    retriever = Retriever(store, embedder)
    pipeline = RAGPipeline(retriever)
    
    # Chat area
    if 'history' not in st.session_state:
        st.session_state.history = []

    q = st.text_input('Ask a question about your docs:')
    if st.button('Ask') or q:
        if q:
            try:
                out = pipeline.answer(q)
                st.session_state.history.append((q, out))
            except Exception as e:
                st.error(f"Error generating answer: {str(e)}")

    for i, (qq, out) in enumerate(reversed(st.session_state.history[-12:])):
        with st.expander(f"Q{i+1}: {qq}", expanded=(i == 0)):
            st.markdown(out['answer'])
            st.caption('Sources:')
            for s in out['sources']:
                st.code(f"{s['file']} :: {s['section']}")

    st.divider()
    st.caption(f"Index has {len(store)} chunks • Model: {embedder.model_name}")
    
except Exception as e:
    st.error(f"Error initializing application: {str(e)}")
    st.info("Make sure to build the index first using: python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss")
