#!/usr/bin/env python3
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen, Request


def sha256_of(path: Path, bufsize: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"File exists, skipping: {dest}")
        return dest

    req = Request(url, headers={"User-Agent": "sonobot-downloader/1.0"})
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
                pct = int(read * 100 / total)
                print(f"\rDownloaded {read}/{total} bytes ({pct}%)", end="")
        print()
    print(f"Saved to: {dest}")
    return dest


def main():
    ap = argparse.ArgumentParser(description="Download a file and save locally")
    ap.add_argument('--url', help='HTTP/HTTPS URL to download')
    ap.add_argument('--out', help='Destination file path or directory')
    ap.add_argument('--sha256', help='Expected SHA256 checksum to verify')
    ap.add_argument('--force', action='store_true', help='Overwrite if file exists')
    args = ap.parse_args()

    # Allow environment variables as a convenience
    url = args.url or os.getenv('DOWNLOAD_URL') or os.getenv('FILE_URL')
    out_arg = args.out or os.getenv('DOWNLOAD_OUT') or os.getenv('FILE_OUT')

    # If still missing, prompt interactively when in a TTY
    try:
        import sys
        if not url and sys.stdin.isatty():
            url = input('Enter URL to download: ').strip()
        if not out_arg and sys.stdin.isatty():
            out_arg = input('Enter destination path or directory: ').strip()
    except Exception:
        pass

    if not url or not out_arg:
        ap.error('Missing arguments: --url and --out (or set env DOWNLOAD_URL and DOWNLOAD_OUT)')

    out_path = Path(out_arg)
    if out_path.exists() and out_path.is_dir():
        # If a directory is given, place the file using the URL basename
        name = os.path.basename(urlparse(args.url).path) or 'download.bin'
        out_path = out_path / name
    elif not out_path.suffix:
        # If looks like a directory path (no extension) and doesn't exist, treat as dir
        if not out_path.exists():
            out_path.mkdir(parents=True, exist_ok=True)
        name = os.path.basename(urlparse(args.url).path) or 'download.bin'
        out_path = out_path / name

    dest = download(url, out_path, force=args.force)

    if args.sha256:
        got = sha256_of(dest)
        if got.lower() != args.sha256.lower():
            raise SystemExit(f"Checksum mismatch for {dest}: expected {args.sha256}, got {got}")
        print(f"Checksum OK: {got}")


if __name__ == '__main__':
    main()
