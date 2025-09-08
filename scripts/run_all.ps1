param(
  [ValidateSet('gpt4all','local-llama','openai')]
  [string]$Backend = 'gpt4all',
  [string]$Preset = 'orca-mini-3b'
)

$ErrorActionPreference = 'Stop'

function Info($msg){ Write-Host "[SonoBot] $msg" -ForegroundColor Cyan }
function Warn($msg){ Write-Warning $msg }

Set-Location (Resolve-Path "$PSScriptRoot\..")

Info "Preparing folders and .env"
if (-not (Test-Path .env) -and (Test-Path .env.example)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force -Path data\docs | Out-Null
New-Item -ItemType Directory -Force -Path indices\faiss | Out-Null
New-Item -ItemType Directory -Force -Path models | Out-Null

Info "Ensuring embedding model (SentenceTransformers)"
python scripts\download_model.py

if ($Backend -eq 'gpt4all') {
  if ($Preset -eq '') { $Preset = 'orca-mini-3b' }
  Info "Downloading chat model preset '$Preset' for GPT4All"
  python scripts\setup_llm.py --preset $Preset
}
elseif ($Backend -eq 'local-llama') {
  if ($Preset -eq '') { $Preset = 'tinyllama-1.1b-chat-q4_k_m' }
  Info "Downloading chat model preset '$Preset' for llama.cpp"
  python scripts\setup_llm.py --preset $Preset --backend local-llama
}
else {
  Info "Using OpenAI backend. Ensure OPENAI_API_KEY is set in .env"
}

Info "Building Docker image"
docker compose build

Info "Indexing docs (data/\docs -> indices/\faiss)"
docker compose run --rm index

Info "Starting app on http://localhost:8501"
docker compose up -d sonobot

Info "Done. Use 'docker compose logs -f sonobot' to watch logs."

