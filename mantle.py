#!/usr/bin/env python3
"""Project Mantle CLI (`./mantle.sh` / `python3 mantle.py`).
Auto-discovers NVIDIA GPUs (`sm_70` Volta through `sm_120` Blackwell), host DDR4/DDR5 RAM, and NVMe storage;
builds `mantle-ergo`; builds zero-copy `O_DIRECT` packs; launches the multi-protocol OpenAI/Responses/Anthropic
gateway + web studio; and hot-switches live routing gears (`sprint` | `turbo` | `precision` | `lossless`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CFG = ROOT / "mantle-ergo.json"
DEFAULT_PROF = ROOT / "data" / "ergo_coder.prof"


def detect_hardware() -> dict:
    gpus = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=index,uuid,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            )
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 5:
                    gpus.append({
                        "index": int(parts[0]),
                        "uuid": parts[1],
                        "name": parts[2],
                        "vram_mib": int(float(parts[3])),
                        "cc": parts[4],
                    })
        except Exception:
            pass

    ram_gib = 32.0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gib = round(kb / (1024.0 * 1024.0), 1)
                break

    cpu_cores = os.cpu_count() or 8

    sorted_gpus = sorted(gpus, key=lambda g: g["vram_mib"], reverse=True)
    tp_gpus = []
    draft_gpu = -1
    if len(sorted_gpus) >= 2 and abs(sorted_gpus[0]["vram_mib"] - sorted_gpus[1]["vram_mib"]) <= 8192 and sorted_gpus[1]["vram_mib"] >= 15000:
        tp_gpus = [sorted_gpus[0], sorted_gpus[1]]
        rem = [g for g in sorted_gpus[2:] if g["vram_mib"] >= 6000]
        if rem:
            draft_gpu = 2
            vis = tp_gpus + [rem[0]]
        else:
            vis = tp_gpus
    elif sorted_gpus:
        tp_gpus = [sorted_gpus[0]]
        rem = [g for g in sorted_gpus[1:] if g["vram_mib"] >= 6000]
        if rem:
            draft_gpu = 1
            vis = tp_gpus + [rem[0]]
        else:
            vis = tp_gpus
    else:
        vis = []

    ssd_cache_gib = max(8, int(ram_gib - 20))
    return {
        "gpus": gpus,
        "visible_gpus": vis,
        "tp_arg": ",".join(str(i) for i in range(len(tp_gpus))) if tp_gpus else "0",
        "draft_gpu": draft_gpu,
        "ram_gib": ram_gib,
        "ssd_cache_gib": ssd_cache_gib,
        "cpu_cores": cpu_cores,
    }


def print_hardware_plan(hw: dict) -> None:
    print("=== Project Mantle Hardware Auto-Discovery ===")
    print(f"Host RAM       : {hw['ram_gib']:.1f} GiB -> O_DIRECT DDR4 Expert Cache = {hw['ssd_cache_gib']} GiB (~{int(hw['ssd_cache_gib'] * 49.9)} whole IQ2_S experts)")
    print(f"CPU Threads    : {hw['cpu_cores']} logical cores (AVX2/AVX-512 single-write L1 column-slice lane)")
    if not hw["gpus"]:
        print("NVIDIA GPUs    : none detected via nvidia-smi")
        return
    for g in hw["gpus"]:
        print(f"  GPU {g['index']}: {g['name']} ({g['vram_mib']} MiB, sm_{g['cc'].replace('.', '')}, {g['uuid']})")
    n_tp = 2 if hw["tp_arg"] == "0,1" else 1
    tp_names = " + ".join(f"{g['name']} ({g['vram_mib']} MiB)" for g in hw["visible_gpus"][:n_tp])
    print(f"Backbone Tier  : TP={n_tp} on {tp_names}")
    if hw["draft_gpu"] >= 0:
        dg = hw["visible_gpus"][hw["draft_gpu"]]
        print(f"Drafter Tier   : Ergo-dspark (4.1 GiB L2-refined Q4_K, 5 layers) dedicated on {dg['name']} ({dg['vram_mib']} MiB)")
    else:
        print("Drafter Tier   : SuffixDrafter active (add a >= 6 GiB helper GPU to offload 5L Ergo-dspark)")


def build_engine(ggml_dir: str | None = None) -> Path:
    bdir = ROOT / "build"
    cmd = ["cmake", "-B", str(bdir), "-DCMAKE_BUILD_TYPE=Release"]
    if shutil.which("ninja"):
        cmd.extend(["-G", "Ninja"])
    if ggml_dir:
        cmd.append(f"-DMANTLE_GGML_DIR={ggml_dir}")
    print(f"[mantle] Configuring CMake in {bdir}...", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    jobs = str(min(16, os.cpu_count() or 8))
    print(f"[mantle] Compiling mantle-ergo (-j {jobs})...", flush=True)
    subprocess.run(["cmake", "--build", str(bdir), "--target", "mantle-ergo", "-j", jobs], cwd=ROOT, check=True)
    return bdir / ("mantle-ergo.exe" if os.name == "nt" else "mantle-ergo")


def write_config(pack_dir: Path, exe: Path, hw: dict, backend_port: int, max_ctx: int) -> Path:
    args = [
        "--pack", str(pack_dir.resolve()),
        "--gpus", hw["tp_arg"],
        "--draft-gpu", str(hw["draft_gpu"]),
        "--ssd-cache", str(hw["ssd_cache_gib"]),
        "--max-context", str(max_ctx),
        "--profile", str(DEFAULT_PROF.resolve()),
        "--max-draft", "6",
        "--conf-floor", "0.22",
        "--draft-cost", "0.10",
    ]
    vis_uuids = ",".join(g["uuid"] for g in hw["visible_gpus"]) if hw["visible_gpus"] else "0"
    lib_dirs = [d for d in ("/usr/local/cuda/lib64", "/usr/local/cuda-12.8/lib64", "/usr/local/cuda-12.8/targets/x86_64-linux/lib") if Path(d).is_dir()]
    cfg = {
        "exe": str(exe.resolve()),
        "args": args,
        "cwd": str(ROOT.resolve()),
        "tokenizer": str((pack_dir / "tokenizer").resolve()),
        "model_name": "amazon-ergo-iq2s-mantle",
        "sampling": {"temperature": 0.0, "top_p": 1.0},
        "reasoning_effort": "medium",
        "lib_dirs": lib_dirs,
        "port": backend_port,
        "host": "127.0.0.1",
        "open_browser": False,
        "model_management": True,
        "log": str((ROOT / "logs" / "engine.log").resolve()),
        "thinking_budget": 200,
        "fit_max_tokens": True,
        "env": {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": vis_uuids,
            "ERGO_COLD_MODE": "strata",
            "ERGO_DSPARK_QUANT": "q4k",
            "ERGO_PREFETCH": "0",
            "ERGO_SUB_KEEP": "0",
            "ERGO_RAM_KEEP": "0",
            "ERGO_EARLY_KEEP": "2",
            "ERGO_MIN_KEEP": "3",
            "ERGO_R0_RAM_SHARE": "0.20",
            "ERGO_VRAM_STRICT": "1",
            "ERGO_EXACT_CTRL": "1",
            "ERGO_GPU_AFFINITY": "0.05",
            "ERGO_AFF_MIN_VRAM": "40",
            "ERGO_SUB_MIN_RATIO": "0.65",
            "ERGO_SUB_MAX_DROP": "0.14",
            "ERGO_SUB_KC": "24",
            "ERGO_DDR4_LAYER_CAP": "4",
            "ERGO_DDR4_HEAVY_SHARE": "0.22",
            "ERGO_NORM_MODE": "3",
            "ERGO_L2_MAX_BOOST": "1.65",
        },
    }
    DEFAULT_CFG.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[mantle] Wrote config -> {DEFAULT_CFG}")
    return DEFAULT_CFG


def stop_daemons() -> None:
    subprocess.run(["pkill", "-f", "[m]antle_router.py"], check=False)
    subprocess.run(["pkill", "-f", "[m]antle-ergo.json"], check=False)
    subprocess.run(["pkill", "-x", "mantle-ergo"], check=False)
    for _ in range(25):
        if subprocess.run(["pgrep", "-x", "mantle-ergo"], capture_output=True).returncode != 0:
            break
        time.sleep(0.4)


def start_daemons(cfg_path: Path, port: int) -> None:
    stop_daemons()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    backend_port = int(cfg.get("port", 8052))
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    srv_log = logs / "server.log"
    rtr_log = logs / "router.log"

    env = os.environ.copy()
    env["MAYA_LOOP_KEEP"] = "0"
    py = sys.executable

    with srv_log.open("w") as sf:
        sproc = subprocess.Popen(
            [py, "-u", "serve/server.py", "--engine", "strata", "--config", str(cfg_path),
             "--fit-max-tokens", "--host", "127.0.0.1", "--port", str(backend_port)],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=sf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    with rtr_log.open("w") as rf:
        rproc = subprocess.Popen(
            [py, "-u", "serve/mantle_router.py", "--host", "0.0.0.0", "--port", str(port),
             "--upstream-host", "127.0.0.1", "--upstream-port", str(backend_port)],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=rf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    print(f"[mantle] Starting engine backend (pid={sproc.pid}, 127.0.0.1:{backend_port}) + gateway (pid={rproc.pid}, 0.0.0.0:{port})...", flush=True)
    t0 = time.time()
    while time.time() - t0 < 240:
        if sproc.poll() is not None:
            raise SystemExit(f"Backend exited early (rc={sproc.returncode}):\n{srv_log.read_text()[-2000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{backend_port}/health", timeout=2) as r:
                st = json.load(r)
                if st.get("status") == "ok":
                    print(f"[mantle] Ready in {time.time() - t0:.1f}s -> http://127.0.0.1:{port}/v1 (Studio: http://127.0.0.1:{backend_port}/)", flush=True)
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise SystemExit("Timed out waiting for mantle-ergo to become healthy.")


def set_gear(gear: str, port: int) -> None:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/gear",
        data=json.dumps({"gear": gear}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        print(json.dumps(json.load(r), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Project Mantle: Amazon Ergo 1.04T Offloading Engine & Multi-Protocol Server")
    ap.add_argument("--check", action="store_true", help="Inspect GPUs, DDR4/DDR5 RAM, and preview auto-tuned offloading plan")
    ap.add_argument("--build", action="store_true", help="Compile mantle-ergo C++/CUDA engine")
    ap.add_argument("--ggml-dir", default=None, help="Optional existing llama.cpp directory containing ggml/")
    ap.add_argument("--fetch-dest", type=Path, default=None, help="Download Ergo IQ2_S GGUF + Ergo-dspark + tokenizer into directory")
    ap.add_argument("--setup", action="store_true", help="Build engine and generate mantle-ergo.json for --pack")
    ap.add_argument("--pack", type=Path, default=None, help="Path to packed Ergo directory (or create with --gguf-dir/--dspark-dir/--tok-dir)")
    ap.add_argument("--gguf-dir", type=Path, default=None, help="Source GGUF shard dir (when building a new zero-copy pack)")
    ap.add_argument("--dspark-dir", type=Path, default=None, help="Source Ergo-dspark dir (when building a new zero-copy pack)")
    ap.add_argument("--tok-dir", type=Path, default=None, help="Source Ergo tokenizer dir (when building a new zero-copy pack)")
    ap.add_argument("--daemon", action="store_true", help="Start Project Mantle backend + OpenAI/Anthropic gateway in background")
    ap.add_argument("--stop", action="store_true", help="Stop running Project Mantle daemons")
    ap.add_argument("--gear", choices=["sprint", "turbo", "precision", "lossless"], default=None, help="Hot-switch live routing gear with zero restart")
    ap.add_argument("--bench", action="store_true", help="Run live OpenAI SSE streaming throughput & KV-reuse benchmark")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MANTLE_PORT", "8080")), help="Public API port (default: 8080)")
    ap.add_argument("--backend-port", type=int, default=8052, help="Internal server.py port (default: 8052)")
    ap.add_argument("--max-context", type=int, default=16384, help="KV context length (default: 16384)")
    a = ap.parse_args()

    hw = detect_hardware()
    if a.check:
        print_hardware_plan(hw)
        return

    if a.stop:
        stop_daemons()
        print("[mantle] Stopped.")
        return

    if a.gear:
        set_gear(a.gear, a.port)
        return

    if a.bench:
        subprocess.run([sys.executable, "-u", str(ROOT / "bench" / "bench_mantle_sse.py"), "--port", str(a.port)], check=True)
        return

    if a.fetch_dest:
        subprocess.run([sys.executable, "-u", str(ROOT / "tools" / "ergo" / "fetch_ergo.py"), "--dest", str(a.fetch_dest)], check=True)
        if not a.gguf_dir:
            a.gguf_dir = a.fetch_dest / "gguf"
        if not a.dspark_dir:
            a.dspark_dir = a.fetch_dest / "dspark"
        if not a.tok_dir:
            a.tok_dir = a.fetch_dest / "tokenizer-src"
        if not a.pack:
            a.pack = a.fetch_dest / "pack-ergo-iq2s"

    exe = ROOT / "build" / ("mantle-ergo.exe" if os.name == "nt" else "mantle-ergo")
    if a.build or (a.setup and not exe.exists()):
        exe = build_engine(a.ggml_dir)

    if a.gguf_dir and a.dspark_dir and a.tok_dir and a.pack:
        subprocess.run([
            sys.executable, "-u", str(ROOT / "tools" / "ergo" / "pack_ergo.py"),
            "--gguf-dir", str(a.gguf_dir),
            "--dspark-dir", str(a.dspark_dir),
            "--tok-dir", str(a.tok_dir),
            "--out", str(a.pack),
        ], check=True)

    if a.setup or (a.pack and not DEFAULT_CFG.exists()):
        if not a.pack:
            raise SystemExit("--setup requires --pack <path/to/pack-ergo-iq2s> (or --fetch-dest <nvme_dir>)")
        print_hardware_plan(hw)
        write_config(a.pack, exe, hw, a.backend_port, a.max_context)

    if a.daemon:
        if not DEFAULT_CFG.exists():
            raise SystemExit(f"Missing {DEFAULT_CFG}; run `./mantle.sh --setup --pack <pack_dir>` first.")
        start_daemons(DEFAULT_CFG, a.port)
        return

    if not any([a.check, a.build, a.setup, a.daemon, a.stop, a.gear, a.bench, a.fetch_dest]):
        print_hardware_plan(hw)
        ap.print_help()


if __name__ == "__main__":
    main()
