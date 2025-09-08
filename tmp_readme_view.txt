># SonoBot – Markdown-first RAG for Technical Docs
>
>**Why Markdown?** Cleaner structure, headings, tables, code blocks → higher fidelity retrieval. SonoBot keeps these boundaries intact, preserving context for accurate answers with citations.
>
>## ✨ Features
>- Section-aware loader & chunker (code/table-safe)
>- Hybrid retrieval (Dense + BM25), optional reranker
>- Local embeddings by default (MiniLM), FAISS persistence
>- Local LLMs (llama.cpp / gpt4all) or OpenAI fallback
>- Streamlit UI with uploads & live reindex
>- Evaluation utilities (Recall@K, groundedness)
>
>## 🚀 Quickstart
>```bash
>python3 -m venv .venv && source .venv/bin/activate
>pip install -r requirements.txt
>cp .env.example .env
>python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss
>streamlit run src/sonobot/app/streamlit_app.py
>```
>
>## 🔧 Config
>.env controls models, chunking, and retrieval weights. Defaults are sensible.
>
>## 📚 Tips
>•	Keep tables intact in the source .md – they'll be chunked atomically.
>•	Tune CHUNK_SIZE ~1000–1600 chars; CHUNK_OVERLAP 150–250.
>•	For highly precise queries, enable reranker with a small cross-encoder.
