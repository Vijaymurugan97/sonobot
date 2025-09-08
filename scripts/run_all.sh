#!/usr/bin/env bash
set -euo pipefail

BACKEND="${1:-gpt4all}"   # gpt4all | local-llama | openai
PRESET="${2:-orca-mini-3b}"

info(){ echo -e "\033[36m[SonoBot]\033[0m $*"; }

cd "$(dirname "$0")/.."

info "Preparing folders and .env"
[[ -f .env ]] || { [[ -f .env.example ]] && cp .env.example .env; }
mkdir -p data/docs indices/faiss models

info "Ensuring embedding model (SentenceTransformers)"
python3 scripts/download_model.py

case "$BACKEND" in
  gpt4all)
    : "${PRESET:=orca-mini-3b}"
    info "Downloading chat model preset '$PRESET' for GPT4All"
    python3 scripts/setup_llm.py --preset "$PRESET"
    ;;
  local-llama)
    : "${PRESET:=tinyllama-1.1b-chat-q4_k_m}"
    info "Downloading chat model preset '$PRESET' for llama.cpp"
    python3 scripts/setup_llm.py --preset "$PRESET" --backend local-llama
    ;;
  openai)
    info "Using OpenAI backend. Ensure OPENAI_API_KEY is set in .env"
    ;;
  *)
    echo "Unknown backend: $BACKEND"; exit 1;
    ;;
esac

info "Building Docker image"
docker compose build

info "Indexing docs (data/docs -> indices/faiss)"
docker compose run --rm index

info "Starting app on http://localhost:8501"
docker compose up -d sonobot

info "Done. Follow logs with: docker compose logs -f sonobot"

