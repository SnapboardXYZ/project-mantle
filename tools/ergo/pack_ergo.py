#!/usr/bin/env python3
"""
Zero-copy pack builder for Project Mantle (`mantle-ergo`).
Indexes:
  - Firworks/Ergo-IQ2_S-GGUF (or hybrid GGUF shards)
  - Amazon-FMR/Ergo-dspark (model.safetensors + config.json)
  - Amazon-FMR/Ergo tokenizer + chat_template.jinja + config.json
into <out>/ergo.txt, <out>/tensors.txt, and <out>/tokenizer/ without copying weights.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import struct
from pathlib import Path


def load_gguf_module(maya_root: Path):
    spec = importlib.util.spec_from_file_location(
        "ds4_pack_gguf", maya_root / "tools" / "ds4" / "pack_gguf.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def safetensors_entries(path: Path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    base = 8 + n
    out = []
    for k in sorted(hdr.keys()):
        if k == "__metadata__":
            continue
        v = hdr[k]
        off0, off1 = v["data_offsets"]
        out.append((k, v["dtype"], list(v["shape"]), base + off0, off1 - off0))
    return out


def row_bytes(types_map: dict, t_id: int, cols: int) -> int:
    name, blk_vals, blk_bytes = types_map[t_id]
    assert cols % blk_vals == 0, f"{name}: cols {cols} not divisible by {blk_vals}"
    return (cols // blk_vals) * blk_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-dir", required=True, type=Path)
    ap.add_argument("--dspark-dir", required=True, type=Path)
    ap.add_argument("--tok-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--maya-root", default=Path(__file__).resolve().parents[2], type=Path)
    args = ap.parse_args()

    ds4 = load_gguf_module(args.maya_root)
    Gguf, TYPES = ds4.Gguf, ds4.TYPES

    shards = sorted(
        p for p in args.gguf_dir.glob("*.gguf")
        if "imatrix" not in p.name
    )
    if not shards:
        raise SystemExit(f"No model .gguf shards found in {args.gguf_dir}")

    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    files_dir = args.out / "files"
    files_dir.mkdir(exist_ok=True)

    file_list: list[str] = []
    tensor_rows: list[tuple[str, str, int, int, int, list[int]]] = []

    kv = {}
    for s_idx, sp in enumerate(shards):
        link = files_dir / sp.name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(sp.resolve(), link)
        rel_name = f"files/{sp.name}"
        file_list.append(rel_name)

        g = Gguf(sp)
        if s_idx == 0:
            kv.update(g.kv)

        n_embd = int(kv["ergo.embedding_length"])
        n_head = int(kv["ergo.attention.head_count"])
        n_kv = int(kv["ergo.attention.head_count_kv"])
        hd = int(kv["ergo.attention.key_length"])
        q_rows = n_head * hd
        kv_rows = n_kv * hd

        for name, t_id, dims, rel_off in g.tensors:
            abs_off = g.data_start + rel_off
            tname, blk_vals, blk_bytes = TYPES[t_id]

            if name == "token_embd.weight":
                rb = row_bytes(TYPES, t_id, dims[0])
                tensor_rows.append(("model.embed_tokens.weight", tname, s_idx, abs_off, rb * dims[1], [dims[1], dims[0]]))
            elif name == "output_norm.weight":
                rb = row_bytes(TYPES, t_id, dims[0])
                tensor_rows.append(("model.norm.weight", tname, s_idx, abs_off, rb, [dims[0]]))
            elif name == "output.weight":
                rb = row_bytes(TYPES, t_id, dims[0])
                tensor_rows.append(("lm_head.weight", tname, s_idx, abs_off, rb * dims[1], [dims[1], dims[0]]))
            else:
                m = re.match(r"^blk\.(\d+)\.(.+)$", name)
                if not m:
                    raise RuntimeError(f"Unexpected GGUF tensor: {name}")
                L = int(m.group(1))
                rest = m.group(2)

                if rest == "attn_qkv.weight":
                    assert dims[0] == n_embd and dims[1] == q_rows + 2 * kv_rows
                    rb = row_bytes(TYPES, t_id, n_embd)
                    q_bytes = q_rows * rb
                    kv_bytes = kv_rows * rb
                    tensor_rows.append((f"layers.{L}.attn.q_proj.weight", tname, s_idx, abs_off, q_bytes, [q_rows, n_embd]))
                    tensor_rows.append((f"layers.{L}.attn.k_proj.weight", tname, s_idx, abs_off + q_bytes, kv_bytes, [kv_rows, n_embd]))
                    tensor_rows.append((f"layers.{L}.attn.v_proj.weight", tname, s_idx, abs_off + q_bytes + kv_bytes, kv_bytes, [kv_rows, n_embd]))
                elif rest in ("ffn_up_exps.weight", "ffn_down_exps.weight"):
                    in_d, out_d, n_exp = dims[0], dims[1], dims[2]
                    rb = row_bytes(TYPES, t_id, in_d)
                    exp_bytes = rb * out_d
                    role = "up" if rest.startswith("ffn_up") else "down"
                    for e in range(n_exp):
                        e_off = abs_off + e * exp_bytes
                        tensor_rows.append((f"layers.{L}.experts.{e}.{role}.weight", tname, s_idx, e_off, exp_bytes, [out_d, in_d]))
                elif rest == "ffn_post_exp_norm.weight":
                    rb = row_bytes(TYPES, t_id, dims[0])
                    tensor_rows.append((f"layers.{L}.moe.post_exp_norm.weight", tname, s_idx, abs_off, rb * dims[1], [dims[1], dims[0]]))
                else:
                    MAP_1D = {
                        "attn_norm.weight": f"layers.{L}.attn_norm.weight",
                        "post_attention_norm.weight": f"layers.{L}.post_attn_norm.weight",
                        "attn_resid_scale.weight": f"layers.{L}.attn_resid_scale.weight",
                        "attn_q_norm.weight": f"layers.{L}.attn.q_norm.weight",
                        "attn_k_norm.weight": f"layers.{L}.attn.k_norm.weight",
                        "ffn_norm.weight": f"layers.{L}.ffn_norm.weight",
                        "post_ffw_norm.weight": f"layers.{L}.post_ffn_norm.weight",
                        "ffn_resid_scale.weight": f"layers.{L}.ffn_resid_scale.weight",
                        "exp_probs_b.bias": f"layers.{L}.moe.router_bias.weight",
                        "ffn_post_shexp_norm.weight": f"layers.{L}.shared_expert.post_norm.weight",
                    }
                    MAP_2D = {
                        "attn_output.weight": f"layers.{L}.attn.o_proj.weight",
                        "ffn_up.weight": f"layers.{L}.mlp.up_proj.weight",
                        "ffn_down.weight": f"layers.{L}.mlp.down_proj.weight",
                        "ffn_gate_inp.weight": f"layers.{L}.moe.gate.weight",
                        "ffn_up_shexp.weight": f"layers.{L}.shared_expert.up_proj.weight",
                        "ffn_down_shexp.weight": f"layers.{L}.shared_expert.down_proj.weight",
                    }
                    if rest in MAP_1D:
                        rb = row_bytes(TYPES, t_id, dims[0])
                        tensor_rows.append((MAP_1D[rest], tname, s_idx, abs_off, rb, [dims[0]]))
                    elif rest in MAP_2D:
                        rb = row_bytes(TYPES, t_id, dims[0])
                        tensor_rows.append((MAP_2D[rest], tname, s_idx, abs_off, rb * dims[1], [dims[1], dims[0]]))
                    else:
                        raise RuntimeError(f"Unhandled layer tensor: {name}")

    dsp_sf = args.dspark_dir / "model.safetensors"
    dsp_cfg_path = args.dspark_dir / "config.json"
    dsp_cfg = {}
    if dsp_sf.exists() and dsp_cfg_path.exists():
        dsp_cfg = json.loads(dsp_cfg_path.read_text())
        link = files_dir / "dspark.safetensors"
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(dsp_sf.resolve(), link)
        dsp_fidx = len(file_list)
        file_list.append("files/dspark.safetensors")
        for k, dt, shape, off, nb in safetensors_entries(dsp_sf):
            tensor_rows.append((f"dspark.{k}", dt, dsp_fidx, off, nb, shape))

    swa_pat = kv.get("ergo.attention.sliding_window_pattern")
    if not swa_pat:
        swa_pat = [(i + 1) % 4 != 0 for i in range(int(kv["ergo.block_count"]))]

    cfg_lines = [
        "format gguf",
        "arch ergo",
        f"model_dir {args.out}",
        f"hidden_size {int(kv['ergo.embedding_length'])}",
        f"num_hidden_layers {int(kv['ergo.block_count'])}",
        f"num_dense_blocks {int(kv['ergo.leading_dense_block_count'])}",
        f"first_dense_intermediate_size {int(kv['ergo.feed_forward_length'])}",
        f"num_attention_heads {int(kv['ergo.attention.head_count'])}",
        f"num_key_value_heads {int(kv['ergo.attention.head_count_kv'])}",
        f"head_dim {int(kv['ergo.attention.key_length'])}",
        f"local_attention_window {int(kv['ergo.attention.sliding_window'])}",
        f"swa_pattern {','.join('1' if x else '0' for x in swa_pat)}",
        f"num_experts {int(kv['ergo.expert_count'])}",
        f"num_experts_per_tok {int(kv['ergo.expert_used_count'])}",
        f"moe_intermediate_size {int(kv['ergo.expert_feed_forward_length'])}",
        f"shared_intermediate_size {int(kv['ergo.expert_shared_feed_forward_length'])}",
        f"routed_scaling_factor {float(kv['ergo.expert_weights_scale']):.10g}",
        f"rms_norm_eps {float(kv['ergo.attention.layer_norm_rms_epsilon']):.10g}",
        f"rope_theta {float(kv['ergo.rope.freq_base']):.10g}",
        f"vocab_size {len(kv['tokenizer.ggml.tokens'])}",
        f"bos_token_id {int(kv.get('tokenizer.ggml.bos_token_id', 2))}",
        f"eos_token_id {int(kv.get('tokenizer.ggml.eos_token_id', 248))}",
        "eos_token_id_alt 1",
    ]

    if dsp_cfg:
        df = dsp_cfg.get("dflash_config", {})
        taps = df.get("target_layer_ids", [1, 16, 31, 46, 61])
        cfg_lines.extend([
            "dspark.present 1",
            f"dspark.hidden_size {int(dsp_cfg['hidden_size'])}",
            f"dspark.num_hidden_layers {int(dsp_cfg['num_hidden_layers'])}",
            f"dspark.num_attention_heads {int(dsp_cfg['num_attention_heads'])}",
            f"dspark.num_key_value_heads {int(dsp_cfg['num_key_value_heads'])}",
            f"dspark.head_dim {int(dsp_cfg['head_dim'])}",
            f"dspark.intermediate_size {int(dsp_cfg['intermediate_size'])}",
            f"dspark.vocab_size {int(dsp_cfg['vocab_size'])}",
            f"dspark.block_size {int(dsp_cfg['block_size'])}",
            f"dspark.sliding_window {int(dsp_cfg.get('sliding_window', 32768))}",
            f"dspark.rms_norm_eps {float(dsp_cfg['rms_norm_eps']):.10g}",
            f"dspark.rope_theta {float(dsp_cfg['rope_theta']):.10g}",
            f"dspark.markov_rank {int(df.get('markov_rank', dsp_cfg.get('markov_rank', 256)))}",
            f"dspark.mask_token_id {int(df.get('mask_token_id', 4))}",
            f"dspark.target_layer_ids {','.join(str(x) for x in taps)}",
        ])

    (args.out / "ergo.txt").write_text("\n".join(cfg_lines) + "\n")

    t_lines = [f"file {i} {fn}" for i, fn in enumerate(file_list)]
    for name, dt, fidx, off, nb, shape in tensor_rows:
        dims_str = " ".join(str(d) for d in shape)
        t_lines.append(f"t {name} {dt} {fidx} {off} {nb} {dims_str}")
    (args.out / "tensors.txt").write_text("\n".join(t_lines) + "\n")

    out_tok = args.out / "tokenizer"
    out_tok.mkdir(exist_ok=True)
    for fn in ["tokenizer.json", "tokenizer.model", "tokenizer_config.json", "chat_template.jinja", "config.json", "generation_config.json"]:
        src = args.tok_dir / fn
        if src.exists():
            shutil.copy2(src, out_tok / fn)

    print(f"Packed {len(tensor_rows)} tensor slices across {len(file_list)} files into {args.out}")


if __name__ == "__main__":
    main()
