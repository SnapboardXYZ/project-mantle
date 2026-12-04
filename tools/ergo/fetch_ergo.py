#!/usr/bin/env python3
"""Resumable HuggingFace fetcher for Amazon Ergo (`Firworks/Ergo-IQ2_S-GGUF`),
`Amazon-FMR/Ergo-dspark` (5-layer block speculative drafter), and `Amazon-FMR/Ergo` tokenizer.
Uses 100% Python standard library (`urllib.request` with HTTP `Range` resume) or `huggingface-cli` if installed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

DEFAULT_GGUF_REPO = "Firworks/Ergo-IQ2_S-GGUF"
DEFAULT_DSPARK_REPO = "Amazon-FMR/Ergo-dspark"
DEFAULT_TOK_REPO = "Amazon-FMR/Ergo"


def hf_list_files(repo_id: str, token: str | None = None) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main"
    headers = {"User-Agent": "project-mantle/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def download_file_resumable(repo_id: str, rpath: str, dest: Path, token: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    if dest.exists():
        print(f"  [skip] {dest.name} already downloaded")
        return

    url = f"https://huggingface.co/{repo_id}/resolve/main/{rpath}"
    headers = {"User-Agent": "project-mantle/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    print(f"  [get]  {repo_id}/{rpath} -> {dest} (resume={existing} B)", flush=True)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        mode = "ab" if resp.status == 206 else "wb"
        with part.open(mode) as f:
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    part.rename(dest)


def fetch_repo(repo_id: str, out_dir: Path, allow_fn, token: str | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cli = shutil.which("huggingface-cli")
    entries = hf_list_files(repo_id, token)
    wanted = [e["path"] for e in entries if e.get("type") == "file" and allow_fn(e["path"])]
    if hf_cli:
        cmd = [hf_cli, "download", repo_id, "--local-dir", str(out_dir)] + wanted
        subprocess.run(cmd, check=True)
        return
    for rpath in wanted:
        download_file_resumable(repo_id, rpath, out_dir / rpath, token)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, type=Path, help="Base NVMe directory for Ergo weights")
    ap.add_argument("--gguf-repo", default=DEFAULT_GGUF_REPO)
    ap.add_argument("--dspark-repo", default=DEFAULT_DSPARK_REPO)
    ap.add_argument("--tok-repo", default=DEFAULT_TOK_REPO)
    ap.add_argument("--token", default=None, help="Optional HF_TOKEN")
    a = ap.parse_args()

    tok = a.token or None
    fetch_repo(
        a.tok_repo,
        a.dest / "tokenizer-src",
        lambda p: p in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json", "special_tokens_map.json"),
        tok,
    )
    fetch_repo(
        a.dspark_repo,
        a.dest / "dspark",
        lambda p: p.endswith((".safetensors", ".json")),
        tok,
    )
    fetch_repo(
        a.gguf_repo,
        a.dest / "gguf",
        lambda p: p.endswith(".gguf") and "imatrix" not in p.lower(),
        tok,
    )
    print(f"[fetch-ergo] Complete under {a.dest}")


if __name__ == "__main__":
    main()
