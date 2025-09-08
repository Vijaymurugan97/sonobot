#!/usr/bin/env python3
from __future__ import annotations
import argparse
import os
from pathlib import Path

from sentence_transformers import SentenceTransformer


EXPECTED_FILES = (
    'pytorch_model.bin',
    'model.safetensors',
)


def model_present(dest: Path) -> bool:
    return dest.exists() and any((dest / f).exists() for f in EXPECTED_FILES)


def main():
    ap = argparse.ArgumentParser(description="Download a sentence-transformers model to a local folder")
    ap.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2', help='Model name or path on Hugging Face')
    ap.add_argument('--out', help='Destination folder (defaults to models/<model-name>)')
    ap.add_argument('--force', action='store_true', help='Overwrite existing directory')
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    default_dirname = args.model.split('/')[-1]
    out_dir = Path(args.out) if args.out else (project_root / 'models' / default_dirname)
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_present(out_dir) and not args.force:
        print(f"Model already present at: {out_dir}")
        return

    print(f"Downloading model '{args.model}' to: {out_dir}")
    model = SentenceTransformer(args.model)
    model.save(str(out_dir))
    print("Download complete.")


if __name__ == '__main__':
    main()

