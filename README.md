# SonoBot — Markdown-first RAG for Technical Docs

Why Markdown: cleaner structure, headings, tables, and code blocks yield higher‑fidelity retrieval. SonoBot preserves section boundaries for accurate answers with citations.

## Features
- Section‑aware loader and chunker (code/table‑safe)
- Hybrid retrieval (dense + BM25), optional reranker
- Local embeddings by default (MiniLM) with FAISS persistence
- Local LLMs (llama.cpp / gpt4all) or OpenAI fallback
- Streamlit UI with uploads and live reindex
- Evaluation utilities (Recall@K, groundedness)

## Quickstart

Unix/macOS (bash/zsh):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# (Optional) Download a local chat model and set env
python scripts/setup_llm.py --preset orca-mini-3b
python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss
streamlit run src/sonobot/app/streamlit_app.py
```

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# (Optional) Download a local chat model and set env
python scripts/setup_llm.py --preset orca-mini-3b
python -m src.sonobot.indexers.index_md --docs data\docs --index indices\faiss
streamlit run src/sonobot/app/streamlit_app.py
```

## LLM Setup
- Recommended on Windows: GPT4All small starter
  - `python scripts/setup_llm.py --preset orca-mini-3b`
- Llama.cpp tiny model (cross‑platform):
  - `python scripts/setup_llm.py --preset tinyllama-1.1b-chat-q4_k_m --backend local-llama`
- Larger GPT4All instruct model:
  - `python scripts/setup_llm.py --preset mistral-7b-instruct-q4_0`

What the script does
- Downloads the chosen `.gguf` into `models/`
- Updates `.env` with either:
  - GPT4All: `GEN_BACKEND=gpt4all`, `MODELS_DIR=models`, `GPT4ALL_MODEL=<file>`
  - Llama.cpp: `GEN_BACKEND=local-llama`, `LLAMA_MODEL_PATH=models/<file>.gguf`
- Restart your shell/app after running so env vars apply.

## Config
The `.env` file controls models, chunking, and retrieval weights. Defaults are sensible.

Key env vars
- `GEN_BACKEND`: `gpt4all` (Windows‑friendly), `local-llama`, or `openai`
- `MODELS_DIR` and `GPT4ALL_MODEL`: where GPT4All looks for the `.gguf`
- `LLAMA_MODEL_PATH`: full path to a `.gguf` for llama.cpp
- `OPENAI_API_KEY` and `OPENAI_MODEL`: for OpenAI fallback

## Tips
- Keep tables intact in source `.md` files; they are chunked atomically.
- Tune `CHUNK_SIZE` ~1000–1600 chars; `CHUNK_OVERLAP` 150–250.
- For higher precision, enable a cross‑encoder reranker.

## Utilities
- `scripts/check_setup.py`: Prints active model/backend, docs/index paths, and FAISS counts.
- `scripts/download_model.py`: Downloads sentence‑transformers embeddings to `models/all-MiniLM-L6-v2`.
- `scripts/download_file.py`: Generic downloader (supports env vars and prompts) to any folder.
- `scripts/run_all.ps1`: One-click Windows setup: downloads models, builds, indexes, and starts the app.
- `scripts/run_all.sh`: One-click Linux/macOS setup with the same flow.

## One-Command Setup
- Windows (PowerShell, GPT4All backend):
  - `powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1`
- Linux/macOS (bash, GPT4All backend):
  - `bash scripts/run_all.sh`
- Choose a different backend/preset:
  - PowerShell: `scripts\run_all.ps1 -Backend local-llama -Preset tinyllama-1.1b-chat-q4_k_m`
  - Bash: `bash scripts/run_all.sh local-llama tinyllama-1.1b-chat-q4_k_m`
