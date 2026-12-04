#!/usr/bin/env python3
"""Live OpenAI SSE streaming throughput, TTFT, and bit-exact KV-reuse benchmark for Project Mantle."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request


def stream_once(port: int, label: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = []
    timings = None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if piece:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(piece)
    wall_s = time.perf_counter() - t0
    text = "".join(chunks)
    tps = timings.get("predicted_per_second") if timings else None
    print(f"[{label}] model={model} ttft={ttft_ms:.1f}ms wall={wall_s:.2f}s tok/s={tps} timings={timings}", flush=True)
    return {"text": text, "timings": timings, "ttft_ms": ttft_ms}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    prompt = "Write a concise C++20 lock-free SPSC ring buffer class with cache-line alignment and acquire/release semantics."
    r1 = stream_once(a.port, "1_turbo_cold", "ergo-turbo", prompt, 480)
    r2 = stream_once(a.port, "2_turbo_warm_kv", "ergo-turbo", prompt, 480)
    print(f"[kv_prefix_bit_exact] {r1['text'] == r2['text']}")
    stream_once(a.port, "3_full_think", "ergo-full", prompt, 640)


if __name__ == "__main__":
    main()
