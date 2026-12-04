#!/usr/bin/env python3
"""Async OpenAI / Responses / Anthropic & Live Gear Gateway for Project Mantle.
Exposes model aliases (`ergo-sprint`, `ergo-turbo`, `ergo-full`, `ergo-precision`, `ergo-lossless`,
`amazon-ergo-iq2s-mantle`) and switches engine gears automatically when a gear-specific model is requested.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import urllib.request

DEFAULT_LISTEN_HOST = os.environ.get("MANTLE_HOST", "0.0.0.0")
DEFAULT_LISTEN_PORT = int(os.environ.get("MANTLE_PORT", "8080"))
DEFAULT_UPSTREAM_HOST = os.environ.get("MANTLE_UPSTREAM_HOST", "127.0.0.1")
DEFAULT_UPSTREAM_PORT = int(os.environ.get("MANTLE_UPSTREAM_PORT", "8052"))
UPSTREAM_MODEL = os.environ.get("MANTLE_MODEL_NAME", "amazon-ergo-iq2s-mantle")

CATALOG_IDS = [
    "ergo-turbo",
    "ergo-full",
    "ergo-sprint",
    "ergo-precision",
    "ergo-lossless",
    UPSTREAM_MODEL,
]

EFFORT_MAP = {
    "off": "none",
    "none": "none",
    "false": "none",
    "0": "none",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "max",
}

MODEL_GEAR_MAP = {
    "ergo-sprint": ("sprint", "none"),
    "ergo-turbo": ("turbo", "none"),
    "ergo-full": ("turbo", None),
    "ergo-precision": ("precision", None),
    "ergo-lossless": ("lossless", None),
}

_last_gear = "turbo"


def switch_upstream_gear_sync(upstream_host: str, upstream_port: int, gear: str) -> None:
    global _last_gear
    if gear == _last_gear:
        return
    try:
        req = urllib.request.Request(
            f"http://{upstream_host}:{upstream_port}/api/gear",
            data=json.dumps({"gear": gear}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=3):
            _last_gear = gear
    except Exception:
        pass


def rewrite_chat_body(raw: bytes, upstream_host: str, upstream_port: int) -> bytes:
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception:
        return raw
    if not isinstance(body, dict):
        return raw
    req_model = str(body.get("model") or "").strip().lower()
    body["model"] = UPSTREAM_MODEL

    target_gear, default_eff = MODEL_GEAR_MAP.get(
        req_model,
        (None, "none" if ("turbo" in req_model or "sprint" in req_model) else None),
    )
    if target_gear:
        switch_upstream_gear_sync(upstream_host, upstream_port, target_gear)

    eff = body.get("reasoning_effort")
    if eff is not None:
        key = str(eff).strip().lower()
        if key in EFFORT_MAP:
            body["reasoning_effort"] = EFFORT_MAP[key]
    elif default_eff is not None:
        body["reasoning_effort"] = default_eff
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


async def pipe_stream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            chunk = await reader.read(16384)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        pass


async def handle_client(
    c_reader: asyncio.StreamReader,
    c_writer: asyncio.StreamWriter,
    upstream_host: str,
    upstream_port: int,
) -> None:
    u_writer = None
    try:
        hdr_bytes = await c_reader.readuntil(b"\r\n\r\n")
        hdr_text = hdr_bytes.decode("latin-1")
        lines = hdr_text.split("\r\n")
        parts = lines[0].split(" ")
        method = parts[0].upper() if parts else "GET"
        path = parts[1] if len(parts) > 1 else "/"

        if method == "GET" and path.rstrip("/") == "/v1/models":
            payload = json.dumps({
                "object": "list",
                "data": [
                    {
                        "id": mid,
                        "object": "model",
                        "status": {"value": "loaded"},
                        "meta": {"n_ctx": 16384},
                    }
                    for mid in CATALOG_IDS
                ],
            }).encode("utf-8")
            resp = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("latin-1")
                + payload
            )
            c_writer.write(resp)
            await c_writer.drain()
            return

        content_len = 0
        out_hdrs = []
        for h in lines[1:]:
            if not h:
                continue
            low = h.lower()
            if low.startswith("content-length:"):
                content_len = int(h.split(":", 1)[1].strip())
                continue
            if low.startswith("host:"):
                out_hdrs.append(f"Host: {upstream_host}:{upstream_port}")
                continue
            out_hdrs.append(h)

        body = await c_reader.readexactly(content_len) if content_len > 0 else b""
        if method == "POST" and ("/chat/completions" in path or "/responses" in path) and body:
            body = await asyncio.to_thread(rewrite_chat_body, body, upstream_host, upstream_port)

        u_reader, u_writer = await asyncio.open_connection(upstream_host, upstream_port)
        req_out = (
            f"{lines[0]}\r\n"
            + "\r\n".join(out_hdrs)
            + f"\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode("latin-1") + body
        u_writer.write(req_out)
        await u_writer.drain()
        await pipe_stream(u_reader, c_writer)
    except Exception:
        pass
    finally:
        for w in (u_writer, c_writer):
            if w is not None:
                try:
                    w.close()
                except Exception:
                    pass


async def run_gateway(host: str, port: int, upstream_host: str, upstream_port: int) -> None:
    srv = await asyncio.start_server(
        lambda r, w: handle_client(r, w, upstream_host, upstream_port),
        host,
        port,
    )
    print(f"[mantle-router] listening on http://{host}:{port} -> http://{upstream_host}:{upstream_port}", flush=True)
    async with srv:
        await srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    ap.add_argument("--upstream-host", default=DEFAULT_UPSTREAM_HOST)
    ap.add_argument("--upstream-port", type=int, default=DEFAULT_UPSTREAM_PORT)
    a = ap.parse_args()
    asyncio.run(run_gateway(a.host, a.port, a.upstream_host, a.upstream_port))


if __name__ == "__main__":
    main()
