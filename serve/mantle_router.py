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
import re
import urllib.request

DEFAULT_LISTEN_HOST = os.environ.get("MANTLE_HOST", "0.0.0.0")
DEFAULT_LISTEN_PORT = int(os.environ.get("MANTLE_PORT", "8080"))
DEFAULT_UPSTREAM_HOST = os.environ.get("MANTLE_UPSTREAM_HOST", "127.0.0.1")
DEFAULT_UPSTREAM_PORT = int(os.environ.get("MANTLE_UPSTREAM_PORT", "8052"))
UPSTREAM_MODEL = os.environ.get("MANTLE_MODEL_NAME", "amazon-ergo-iq2s-strata")

CATALOG_IDS = [
    "ergo-turbo",
    "ergo-full",
    "ergo-sprint",
    "ergo-precision",
    "ergo-lossless",
    "amazon-ergo-iq2s-mantle",
    "amazon-ergo-iq2s-strata",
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

GEAR_OVERRIDES = {
    "sprint": (
        "cold_mode=strata allow_sub=1 max_draft=6 dspark_conf=0.22 draft_cost=0.10 sub_keep=0 ram_keep=0 "
        "early_keep=2 min_keep=3 r0_share=0.20 vram_strict=1 exact_ctrl=1 gpu_aff=0.05 aff_min_vram=40 "
        "sub_min_ratio=0.65 sub_drop=0.14 sub_kc=24 ddr4_layer_cap=4 ddr4_tok_cap=2 ddr4_heavy_share=0.22 norm_mode=3 l2_boost=1.65"
    ),
    "turbo": (
        "cold_mode=strata allow_sub=1 max_draft=6 dspark_conf=0.22 draft_cost=0.10 sub_keep=0 ram_keep=1 "
        "early_keep=3 min_keep=6 r0_share=0.16 vram_strict=1 exact_ctrl=1 gpu_aff=0.04 aff_min_vram=40 "
        "sub_min_ratio=0.66 sub_drop=0.14 sub_kc=24 ddr4_layer_cap=5 ddr4_tok_cap=2 ddr4_heavy_share=0.20 norm_mode=3 l2_boost=1.50"
    ),
    "precision": (
        "cold_mode=strata allow_sub=1 max_draft=6 dspark_conf=0.22 draft_cost=0.10 sub_keep=0 ram_keep=1 "
        "early_keep=3 min_keep=6 r0_share=0.14 vram_strict=1 exact_ctrl=1 gpu_aff=0.02 aff_min_vram=40 "
        "sub_min_ratio=0.66 sub_drop=0.14 sub_kc=26 ddr4_layer_cap=6 ddr4_tok_cap=2 ddr4_heavy_share=0.18 norm_mode=3 l2_boost=1.40"
    ),
    "lossless": (
        "cold_mode=exact allow_sub=0 max_draft=5 dspark_conf=0.24 draft_cost=0.12 sub_keep=8 ram_keep=8 "
        "early_keep=8 min_keep=8 exact_ctrl=1 gpu_aff=0.0"
    ),
}

MODEL_GEAR_MAP = {
    "ergo-sprint": ("sprint", "none"),
    "ergo-turbo": ("turbo", "low"),
    "ergo-full": ("turbo", "high"),
    "ergo-precision": ("precision", "high"),
    "ergo-lossless": ("lossless", "high"),
}

_last_gear: str | None = None


def switch_upstream_gear_sync(upstream_host: str, upstream_port: int, gear: str) -> None:
    global _last_gear
    if gear == _last_gear:
        return
    payload: dict[str, str] = {"gear": gear}
    if gear in GEAR_OVERRIDES:
        payload["overrides"] = GEAR_OVERRIDES[gear]
    try:
        req = urllib.request.Request(
            f"http://{upstream_host}:{upstream_port}/api/gear",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=3):
            _last_gear = gear
    except Exception:
        pass


def _sys_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            (p.get("text") or "") if isinstance(p, dict) else (p if isinstance(p, str) else "")
            for p in content
        )
    return ""


_ACTION_RE = re.compile(
    r"@thread:|\bthr_[a-z0-9]+\b"
    r"|\b(read|edit|write|bash|grep|glob|ls|inspect|examine|open|view|cat|search|find|list|"
    r"run|execute|compile|build|test|commit|diff|patch|modify|refactor|continue|resume|fix|debug|"
    r"check|status|show|create|add|update|delete|remove|deploy|git|npm|pytest|cargo|cmake|"
    r"license|readme|makefile|dockerfile)\b"
    r"|[\w./\\-]+\.[A-Za-z0-9]{1,8}\b",
    re.I,
)
_NO_TOOL_RE = re.compile(r"\b(without (?:using )?(?:any )?tools?|do not use (?:any )?tools?)\b", re.I)


def _first_sentence(desc: str, max_len: int) -> str:
    d = " ".join((desc or "").split())
    if len(d) <= max_len:
        return d
    m = re.match(r"^(.{20," + str(max_len) + r"}?[.!?])(?:\s|$)", d)
    if m:
        return m.group(1)
    return d[: max_len - 1].rstrip() + "…"


def _compact_schema(schema: object) -> object:
    if not isinstance(schema, dict):
        return schema
    out: dict = {}
    for k, v in schema.items():
        if k == "description" and isinstance(v, str):
            out[k] = _first_sentence(v, 96)
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: _compact_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            out[k] = _compact_schema(v)
        elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
            out[k] = [_compact_schema(x) for x in v]
        else:
            out[k] = v
    return out


def _compact_tools(body: dict) -> None:
    tools = body.get("tools")
    if not isinstance(tools, list) or not tools:
        return
    compacted = []
    for t in tools:
        if not isinstance(t, dict):
            compacted.append(t)
            continue
        fn = t.get("function")
        if isinstance(fn, dict):
            fn2 = dict(fn)
            if isinstance(fn2.get("description"), str):
                fn2["description"] = _first_sentence(fn2["description"], 180)
            if isinstance(fn2.get("parameters"), dict):
                fn2["parameters"] = _compact_schema(fn2["parameters"])
            compacted.append({**t, "function": fn2})
        else:
            t2 = dict(t)
            if isinstance(t2.get("description"), str):
                t2["description"] = _first_sentence(t2["description"], 180)
            if isinstance(t2.get("parameters"), dict):
                t2["parameters"] = _compact_schema(t2["parameters"])
            compacted.append(t2)
    body["tools"] = compacted


def _should_require_initial_tool(body: dict, has_tools: bool) -> bool:
    if not has_tools or body.get("tool_choice") not in (None, "auto"):
        return False
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return False
    last = msgs[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return False
    if any(isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls")) for m in msgs):
        return False
    u_txt = _sys_text(last.get("content")).strip()
    if not u_txt or _NO_TOOL_RE.search(u_txt):
        return False
    tool_names = [
        str((t.get("function") or t).get("name") or "")
        for t in (body.get("tools") or [])
        if isinstance(t, dict)
    ]
    for tn in tool_names:
        if tn and re.search(rf"\b{re.escape(tn)}\b", u_txt, re.I):
            return True
    return bool(_ACTION_RE.search(u_txt))


def _compact_skills_xml(skills_block: str, u_txt: str) -> str:
    kept = []
    for m in re.finditer(r"<skill>\s*<name>(.*?)</name>.*?</skill>", skills_block, flags=re.S):
        sname = m.group(1).strip()
        if sname and re.search(rf"(?:\b|/|\$){re.escape(sname)}\b", u_txt, re.I):
            kept.append(m.group(0).strip())
    if not kept:
        return ""
    return "<skills>\n" + "\n".join(kept) + "\n</skills>"


def _compact_project_context(pc_block: str, u_txt: str) -> str:
    blocks = list(re.finditer(r'<project_instructions\s+path="([^"]*)"[^>]*>(.*?)</project_instructions>', pc_block, flags=re.S))
    if not blocks:
        return pc_block.strip()[:1500]
    out_parts = ["Project context:"]
    for b in blocks:
        path_str, body_txt = b.group(1), b.group(2).strip()
        norm_p = path_str.replace("\\", "/").lower()
        if norm_p.endswith("/.pi/agent/agents.md"):
            # Global user AGENTS.md: keep directness style, only include domain-specific notes if relevant
            out_parts.append("- Act directly without preamble; keep replies to 1-2 sentences unless detail is requested.")
            if re.search(r"\b(runescape|osrs|jagex|bot|botting|grind)\b", u_txt, re.I):
                m_rs = re.search(r"## RuneScape.*?(?=\n## |\Z)", body_txt, flags=re.S)
                if m_rs:
                    out_parts.append(m_rs.group(0).strip())
            if re.search(r"\b(image|png|comfy|generate picture|photo|draw)\b", u_txt, re.I):
                m_im = re.search(r"## Generating images.*?(?=\n## |\Z)", body_txt, flags=re.S)
                if m_im:
                    out_parts.append(m_im.group(0).strip())
        else:
            out_parts.append(f'<project_instructions path="{path_str}">\n{body_txt[:1200]}\n</project_instructions>')
    return "\n".join(out_parts)


def _normalize_harness_messages(body: dict, has_tools: bool) -> None:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return
    m0 = msgs[0]
    if not isinstance(m0, dict) or m0.get("role") not in ("system", "developer"):
        return
    sys0 = _sys_text(m0.get("content"))
    is_pi_harness = "running inside pi, a coding agent harness" in sys0 or (
        "<tools>" in sys0 and "<cwd>" in sys0
    )
    if not is_pi_harness:
        return

    u_txt = "\n".join(
        _sys_text(m.get("content"))
        for m in msgs[1:]
        if isinstance(m, dict) and m.get("role") == "user"
    )

    if not has_tools:
        cleaned = re.sub(
            r"<(?:tools|docs|cwd|rules|skills|addendum|project_context)>.*?</(?:tools|docs|cwd|rules|skills|addendum|project_context)>\s*",
            "",
            sys0,
            flags=re.S,
        )
        cleaned = cleaned.replace(
            "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.",
            "",
        ).strip()
        rest = list(msgs[1:])
        if cleaned:
            for i, m in enumerate(rest):
                if isinstance(m, dict) and m.get("role") == "user":
                    c = m.get("content")
                    if isinstance(c, str):
                        rest[i] = {**m, "content": f"{cleaned}\n\n{c}"}
                    elif isinstance(c, list):
                        rest[i] = {**m, "content": [{"type": "text", "text": cleaned + "\n\n"}, *c]}
                    break
        body["messages"] = rest
        return

    # Compact harness sections so 16K-ctx IQ2_S Ergo is never drowned in 27 KB of XML boilerplate
    parts: list[str] = [
        "Coding agent workspace context (call tools directly; do not narrate plans before calling a tool):"
    ]

    m_cwd = re.search(r"<cwd>\s*(.*?)\s*</cwd>", sys0, flags=re.S)
    if m_cwd and m_cwd.group(1).strip():
        parts.append(f"Working directory: {m_cwd.group(1).strip()} (use relative paths for files inside this directory)")

    if "<addendum>" in sys0:
        if re.search(r"@thread:|\bthr_[a-z0-9]+\b|\bbb\b", u_txt, re.I):
            parts.append(
                'BB CLI: To inspect a referenced @thread:<id>, run `bb thread messages <id>` or `bb thread show <id>` via the bash tool.'
            )
        if any(
            isinstance(t, dict) and str((t.get("function") or t).get("name") or "") == "update_environment_directory"
            for t in (body.get("tools") or [])
        ):
            parts.append("If asked to switch checkout/directory, call `update_environment_directory` with the target path.")

    m_pc = re.search(r"<project_context>(.*?)</project_context>", sys0, flags=re.S)
    if m_pc:
        parts.append(_compact_project_context(m_pc.group(0), u_txt))

    m_sk = re.search(r"<skills>.*?</skills>", sys0, flags=re.S)
    if m_sk:
        sk_compact = _compact_skills_xml(m_sk.group(0), u_txt)
        if sk_compact:
            parts.append(sk_compact)

    if re.search(r"\b(pi\b|extension|theme|tui|keybinding|codemode)\b", u_txt, re.I):
        m_docs = re.search(r"<docs>.*?</docs>", sys0, flags=re.S)
        if m_docs:
            parts.append(m_docs.group(0).strip())

    rem = "\n".join(p for p in parts if p).strip()
    rest = list(msgs[1:])
    if rem:
        for i, m in enumerate(rest):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    rest[i] = {**m, "content": f"{rem}\n\nUser request: {c}"}
                elif isinstance(c, list):
                    rest[i] = {**m, "content": [{"type": "text", "text": rem + "\n\nUser request: "}, *c]}
                break
    body["messages"] = rest


def rewrite_chat_body(raw: bytes, upstream_host: str, upstream_port: int) -> bytes:
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception:
        return raw
    if not isinstance(body, dict):
        return raw
    req_model = str(body.get("model") or "").strip().lower()
    body["model"] = UPSTREAM_MODEL

    has_tools = bool(body.get("tools")) and body.get("tool_choice") != "none"
    if has_tools:
        _compact_tools(body)
    if _should_require_initial_tool(body, has_tools):
        body["tool_choice"] = "required"
    _normalize_harness_messages(body, has_tools)

    target_gear, default_eff = MODEL_GEAR_MAP.get(
        req_model,
        ("turbo", "none" if ("turbo" in req_model or "sprint" in req_model) else None),
    )
    if target_gear:
        switch_upstream_gear_sync(upstream_host, upstream_port, target_gear)

    eff = body.get("reasoning_effort")
    if eff is not None:
        key = str(eff).strip().lower()
        if key in EFFORT_MAP:
            mapped = EFFORT_MAP[key]
            if req_model == "ergo-turbo" and key == "medium":
                mapped = "low"
            body["reasoning_effort"] = "low" if (has_tools and mapped == "none" and req_model != "ergo-sprint") else mapped
    elif default_eff is not None:
        body["reasoning_effort"] = "low" if (has_tools and default_eff == "none" and req_model != "ergo-sprint") else default_eff

    final_eff = str(body.get("reasoning_effort") or "").strip().lower()
    if final_eff != "none" and body.get("thinking_budget") is None:
        if req_model == "ergo-turbo" or final_eff == "low":
            body["thinking_budget"] = 56 if has_tools else 48
        elif has_tools:
            body["thinking_budget"] = 80
        else:
            body["thinking_budget"] = 512
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


async def read_chunked_body(reader: asyncio.StreamReader) -> bytes:
    chunks: list[bytes] = []
    while True:
        sz_line = await reader.readuntil(b"\r\n")
        sz = int(sz_line.strip().split(b";", 1)[0], 16)
        if sz == 0:
            await reader.readuntil(b"\r\n")
            break
        chunks.append(await reader.readexactly(sz))
        await reader.readexactly(2)
    return b"".join(chunks)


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
                        "context_length": 16384,
                        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                    }
                    for mid in CATALOG_IDS
                ],
            }).encode("utf-8")
            resp = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Connection: close\r\n"
                + f"Content-Length: {len(payload)}\r\n\r\n".encode("latin-1")
                + payload
            )
            c_writer.write(resp)
            await c_writer.drain()
            return

        content_len = 0
        is_chunked = False
        out_hdrs = [lines[0]]
        for h in lines[1:]:
            if not h:
                continue
            low = h.lower()
            if low.startswith("content-length:"):
                content_len = int(h.split(":", 1)[1].strip())
                continue
            if low.startswith("transfer-encoding:") and "chunked" in low:
                is_chunked = True
                continue
            if low.startswith("connection:"):
                continue
            if low.startswith("host:"):
                out_hdrs.append(f"Host: {upstream_host}:{upstream_port}")
                continue
            out_hdrs.append(h)
        out_hdrs.append("Connection: close")

        if is_chunked:
            body = await read_chunked_body(c_reader)
        elif content_len > 0:
            body = await c_reader.readexactly(content_len)
        else:
            body = b""

        if method == "POST" and ("/chat/completions" in path or "/responses" in path or "/messages" in path) and body:
            body = rewrite_chat_body(body, upstream_host, upstream_port)

        if is_chunked or content_len > 0 or body:
            out_hdrs.append(f"Content-Length: {len(body)}")

        u_reader, u_writer = await asyncio.open_connection(upstream_host, upstream_port)
        req_out = ("\r\n".join(out_hdrs) + "\r\n\r\n").encode("latin-1") + body
        u_writer.write(req_out)
        await u_writer.drain()
        await pipe_stream(u_reader, c_writer)
    except Exception as exc:
        err = json.dumps({"error": {"message": f"mantle_router: {exc}", "type": "proxy_error"}}).encode("utf-8")
        try:
            c_writer.write(
                b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nConnection: close\r\n"
                + f"Content-Length: {len(err)}\r\n\r\n".encode("latin-1")
                + err
            )
            await c_writer.drain()
        except Exception:
            pass
    finally:
        if u_writer is not None:
            try:
                u_writer.close()
                await u_writer.wait_closed()
            except Exception:
                pass
        try:
            c_writer.close()
            await c_writer.wait_closed()
        except Exception:
            pass


async def main_async(host: str, port: int, upstream_host: str, upstream_port: int) -> None:
    srv = await asyncio.start_server(
        lambda r, w: handle_client(r, w, upstream_host, upstream_port),
        host,
        port,
        limit=32 * 1024 * 1024,
    )
    print(f"[mantle-router] {host}:{port} -> {upstream_host}:{upstream_port} (aliases={','.join(CATALOG_IDS)})", flush=True)
    async with srv:
        await srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=DEFAULT_LISTEN_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_LISTEN_PORT)
    ap.add_argument("--upstream-host", default=DEFAULT_UPSTREAM_HOST)
    ap.add_argument("--upstream-port", type=int, default=DEFAULT_UPSTREAM_PORT)
    args = ap.parse_args()
    asyncio.run(main_async(args.host, args.port, args.upstream_host, args.upstream_port))


if __name__ == "__main__":
    main()
