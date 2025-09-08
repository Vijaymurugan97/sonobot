#!/usr/bin/env python3
from __future__ import annotations
import argparse
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen, Request


PRESETS = {
    # Small and easy starter (GPT4All backend)
    "orca-mini-3b": {
        "url": "https://gpt4all.io/models/gguf/orca-mini-3b.gguf",
        "backend": "gpt4all",
    },
    # Popular 7B instruct quant (bigger download)
    "mistral-7b-instruct-q4_0": {
        "url": "https://gpt4all.io/models/gguf/mistral-7b-instruct-v0.2.Q4_0.gguf",
        "backend": "gpt4all",
    },
    # TinyLlama chat Q4_K_M (llama.cpp backend)
    "tinyllama-1.1b-chat-q4_k_m": {
        "url": "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        "backend": "local-llama",
    },
    # Qwen 2.5 1.5B Instruct Q4_K_M (compact, strong for its size)
    "qwen2.5-1.5b-instruct-q4_k_m": {
        "url": "https://huggingface.co/TheBloke/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct.Q4_K_M.gguf",
        "backend": "local-llama",
    },
    # Llama 3.1 8B Instruct Q4_K_M (larger, better quality)
    "llama-3.1-8b-instruct-q4_k_m": {
        "url": "https://huggingface.co/TheBloke/Llama-3.1-8B-Instruct-GGUF/resolve/main/llama-3.1-8b-instruct.Q4_K_M.gguf",
        "backend": "local-llama",
    },
    # Gemma 2 2B It Q4_K_M (Google, permissive)
    "gemma-2-2b-it-q4_k_m": {
        "url": "https://huggingface.co/TheBloke/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it.Q4_K_M.gguf",
        "backend": "local-llama",
    },
}


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "sonobot-setup-llm/1.0"})
    with urlopen(req) as resp, open(dest, 'wb') as out:
        total = int(resp.headers.get('Content-Length', '0'))
        read = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            read += len(chunk)
            if total:
                pct = int(read * 100 / max(total, 1))
                print(f"\rDownloaded {read}/{total} bytes ({pct}%)", end="")
        print()
    print(f"Saved to: {dest}")
    return dest


def load_env(env_path: Path) -> list[str]:
    if not env_path.exists():
        return []
    return env_path.read_text(encoding='utf-8').splitlines()


def set_env_lines(lines: list[str], updates: dict[str, str]) -> list[str]:
    # Replace or add KEY=VALUE entries, preserving unrelated lines and comments
    existing = {k: i for i, ln in enumerate(lines) if ln and not ln.strip().startswith('#') and '=' in ln for k in [ln.split('=', 1)[0].strip()]}
    for k, v in updates.items():
        entry = f"{k}={v}"
        if k in existing:
            lines[existing[k]] = entry
        else:
            lines.append(entry)
    return lines


def main():
    repo_root = Path(__file__).resolve().parents[1]
    default_models_dir = repo_root / 'models'

    ap = argparse.ArgumentParser(description='Download a GGUF model and configure SonoBot to use it')
    ap.add_argument('--preset', choices=sorted(PRESETS.keys()), default='orca-mini-3b', help='Named model preset to download')
    ap.add_argument('--bundle', choices=['starter'], help='Download a bundle of multiple presets (e.g., starter)')
    ap.add_argument('--url', help='Custom direct URL to a .gguf file (overrides preset URL)')
    ap.add_argument('--backend', choices=['gpt4all', 'local-llama'], help='Backend to configure (defaults to preset backend)')
    ap.add_argument('--models-dir', default=str(default_models_dir), help='Directory to store models (default: models)')
    ap.add_argument('--env-file', default=str(repo_root / '.env'), help='Path to .env to update (default: project .env)')
    ap.add_argument('--no-env', action='store_true', help='Do not write environment variables to .env')
    args = ap.parse_args()

    models_dir = Path(args.models_dir)

    def do_one(preset_key: str):
        preset = PRESETS[preset_key]
        url = args.url or preset['url']
        backend = args.backend or preset['backend']
        filename = os.path.basename(urlparse(url).path) or f"{preset_key}.gguf"
        out_path = models_dir / filename
        print(f"Downloading preset '{preset_key}' from:\n{url}\n-> {out_path}")
        download(url, out_path)
        return preset_key, backend, filename, out_path

    downloaded: list[tuple[str, str, str, Path]] = []
    if args.bundle == 'starter':
        bundle_list = [
            'orca-mini-3b',
            'tinyllama-1.1b-chat-q4_k_m',
            'mistral-7b-instruct-q4_0',
            'qwen2.5-1.5b-instruct-q4_k_m',
            'llama-3.1-8b-instruct-q4_k_m',
        ]
        for key in bundle_list:
            downloaded.append(do_one(key))
        # Choose a sensible default for .env (small, GPT4All)
        chosen = next((t for t in downloaded if t[0] == 'orca-mini-3b'), downloaded[0])
    else:
        downloaded.append(do_one(args.preset))
        chosen = downloaded[0]

    # Prepare env updates based on chosen default
    _, chosen_backend, chosen_filename, chosen_path = chosen
    updates: dict[str, str] = {}
    if chosen_backend == 'gpt4all':
        updates.update({
            'GEN_BACKEND': 'gpt4all',
            'MODELS_DIR': str(models_dir),
            'GPT4ALL_MODEL': chosen_filename,
        })
    else:
        updates.update({
            'GEN_BACKEND': 'local-llama',
            'LLAMA_MODEL_PATH': str(chosen_path),
        })

    if args.no_env:
        print('\nEnvironment variables to set:')
        for k, v in updates.items():
            print(f"- {k}={v}")
    else:
        env_file = Path(args.env_file)
        lines = load_env(env_file)
        lines = set_env_lines(lines, updates)
        env_file.write_text("\n".join(lines) + "\n", encoding='utf-8')
        print(f"\nUpdated {env_file} with:")
        for k, v in updates.items():
            print(f"- {k}={v}")

    print("\nAll set. Start the app after (re)activating your shell so .env is picked up.")


if __name__ == '__main__':
    main()
