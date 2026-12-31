#!/usr/bin/env python3
"""Pack a FITQ 2.0 manifest checkpoint (e.g. MiniCPM-o-5_5-FITQ2-3.50bpw) directly into a Basalt qwen35moe .basalt."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import struct
import sys
import tempfile
import time
import numpy as np
from safetensors import safe_open

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/convert"))

import checkpoint as C
import checkpoint_qwen35 as Q
import model_file as MF
import model_sections as S
import tokenizer as TOK

FITQ2_BY_NAME = {
    "fq0p5":  (224, "FITQ2_0P5",    2,  4),
    "fq0p75": (225, "FITQ2_0P75",   3,  6),
    "fq1":    (226, "FITQ2_1",      4,  8),
    "fq1p25": (227, "FITQ2_1P25",   5, 10),
    "fq1p5":  (228, "FITQ2_1P5",    6, 12),
    "fq1p75": (229, "FITQ2_1P75",   7, 14),
    "fq2":    (230, "FITQ2_2",      8, 16),
    "fq2p5":  (231, "FITQ2_2P5",   10, 20),
    "fq3":    (232, "FITQ2_3",     12, 24),
    "fq3p5":  (233, "FITQ2_3P5",   14, 28),
    "fq4":    (234, "FITQ2_4",     16, 32),
    "fq4p5":  (235, "FITQ2_4P5",   18, 36),
    "fq5":    (236, "FITQ2_5",     20, 40),
    "fq5p5":  (237, "FITQ2_5P5",   22, 44),
    "fq6":    (238, "FITQ2_6",     24, 48),
    "plain8": (239, "FITQ2_PLAIN8", 32, 64),
}

def unpack_signs_f16(raw_u32: np.ndarray, n: int) -> np.ndarray:
    w = np.ascontiguousarray(raw_u32).view("<u4")
    i = np.arange(n, dtype=np.int64)
    bits = (w[i >> 5] >> (i & 31).astype(np.uint32)) & np.uint32(1)
    return np.where(bits == 1, -1.0, 1.0).astype("<f2")

def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    # Round to nearest even
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype("<u2")

def q8_0_rows(x: np.ndarray) -> bytes:
    """Quantize [R, C] float32 into ggml Q8_0 (32-value blocks: fp16 d + int8[32] qs)."""
    R, C_ = x.shape
    assert C_ % 32 == 0
    xb = x.reshape(R, C_ // 32, 32)
    amax = np.max(np.abs(xb), axis=-1)
    d = (amax / 127.0).astype("<f2")
    df = d.astype(np.float32)
    inv = np.where(df > 0, 1.0 / df, 0.0)
    qs = np.clip(np.rint(xb * inv[..., None]), -127, 127).astype(np.int8)
    out = np.empty((R, C_ // 32, 34), dtype=np.uint8)
    out[:, :, :2] = d.view(np.uint8).reshape(R, C_ // 32, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.tobytes()

class ManifestStore:
    def __init__(self, sf_dir: pathlib.Path):
        self.dir = sf_dir
        self.manifest = json.loads((sf_dir / "fitq_manifest.json").read_text())
        self.tensors = self.manifest["tensors"]
        self.wmap = json.loads((sf_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._handles = {}

    def get_raw(self, key: str) -> np.ndarray:
        fn = self.wmap[key]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(str(self.dir / fn), framework="numpy")
            self._handles[fn] = h
        return h.get_tensor(key)

    def get_raw_u16(self, key: str) -> np.ndarray:
        """Read BF16 tensor as raw uint16 via torch or numpy."""
        fn = self.wmap[key]
        # safetensors numpy doesn't support bfloat16 directly -> use raw bytes via safe_open torch
        import torch
        h = self._handles.get("pt:" + fn)
        if h is None:
            h = safe_open(str(self.dir / fn), framework="pt")
            self._handles["pt:" + fn] = h
        t = h.get_tensor(key)
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy()
        return t.numpy()

    def get_f32(self, key: str) -> np.ndarray:
        import torch
        fn = self.wmap[key]
        h = self._handles.get("pt:" + fn)
        if h is None:
            h = safe_open(str(self.dir / fn), framework="pt")
            self._handles["pt:" + fn] = h
        return h.get_tensor(key).to(torch.float32).numpy()

    def get_sign_in(self, entry: dict, K: int) -> np.ndarray:
        sk = self.tensors[entry["sign_in"]]["parts"]["bits"]
        return unpack_signs_f16(self.get_raw(sk), K)

    def close(self):
        self._handles.clear()

def pack_dense_fitq2(ms: ManifestStore, mkey: str, how: str, v_heads: int, k_heads: int, head_dim: int):
    e = ms.tensors[mkey]
    N, K = int(e["shape"][0]), int(e["shape"][1])
    kind = e["kind"]
    suh = ms.get_sign_in(e, K)
    svh = unpack_signs_f16(ms.get_raw(e["parts"]["out_signs"]), N)
    srow = np.ascontiguousarray(ms.get_raw(e["parts"]["s_row"]).reshape(-1), dtype="<f4")

    if kind == "plain8":
        tid, tname, k_x4, words_u32 = FITQ2_BY_NAME["plain8"]
        u8 = np.ascontiguousarray(ms.get_raw(e["parts"]["u8"]), dtype=np.uint8)
        assert u8.shape == (N, K)
        if how in ("vrows", "zrows"):
            first = (2 * k_heads * head_dim) if how == "vrows" else 0
            idx = S.gdn_index(N, first, v_heads, k_heads, head_dim)
            u8 = np.ascontiguousarray(u8[idx, :])
            svh = np.ascontiguousarray(svh[idx])
            srow = np.ascontiguousarray(srow[idx])
        elif how == "vcols":
            idx = S.gdn_index(K, 0, v_heads, k_heads, head_dim)
            u8 = np.ascontiguousarray(u8[:, idx])
            suh = np.ascontiguousarray(suh[idx])
        t_bytes = u8.tobytes()
    else:
        code = e["code"]
        tid, tname, k_x4, words_u32 = FITQ2_BY_NAME[code]
        streams = ms.get_raw(e["parts"]["streams"])  # [K/16, N/16, words_u32] uint32
        assert streams.shape == (K // 16, N // 16, words_u32), f"{mkey}: {streams.shape}"
        if how in ("vrows", "zrows"):
            first_blk = (2 * k_heads) if how == "vrows" else 0
            n_blk = N // 128
            perm = np.arange(n_blk, dtype=np.int64)
            perm[first_blk:] = first_blk + S.gdn_block_source(v_heads, k_heads)[: n_blk - first_blk]
            streams = streams.reshape(K // 16, n_blk, 8, words_u32)[:, perm, :, :].reshape(K // 16, N // 16, words_u32)
            svh = svh.reshape(n_blk, 128)[perm, :].reshape(-1)
            srow = srow.reshape(n_blk, 128)[perm, :].reshape(-1)
        elif how == "vcols":
            k_blk = K // 128
            perm = S.gdn_block_source(v_heads, k_heads)[:k_blk]
            streams = streams.reshape(k_blk, 8, N // 16, words_u32)[perm, :, :, :].reshape(K // 16, N // 16, words_u32)
            suh = suh.reshape(k_blk, 128)[perm, :].reshape(-1)
        t_bytes = np.ascontiguousarray(streams, dtype="<u4").tobytes()

    expected_tb = (N * K * k_x4) // 32
    assert len(t_bytes) == expected_tb, f"{mkey}: {len(t_bytes)} != {expected_tb}"
    blob = t_bytes + suh.tobytes() + svh.tobytes() + srow.tobytes()
    return tid, tname, [K, N], blob

def pack_expert_blob(ms: ManifestStore, layer: int, e_idx: int, E: int, F: int) -> bytes:
    gu_key = f"model.language_model.layers.{layer}.mlp.experts.{e_idx}.gate_up"
    dn_key = f"model.language_model.layers.{layer}.mlp.experts.{e_idx}.down"
    gu_e = ms.tensors[gu_key]
    dn_e = ms.tensors[dn_key]
    gu_tid, _, _, gu_w = FITQ2_BY_NAME[gu_e["code"]]
    dn_tid, _, _, dn_w = FITQ2_BY_NAME[dn_e["code"]]

    # gate_up streams: [E/16, 2*F/16, gu_w] -> split gate [0..F/16) & up [F/16..2*F/16), transpose to N-major [F/16, E/16, gu_w]
    gu_st = ms.get_raw(gu_e["parts"]["streams"])
    nf = F // 16
    g_nm = np.ascontiguousarray(np.transpose(gu_st[:, :nf, :], (1, 0, 2)), dtype="<u4").tobytes()
    u_nm = np.ascontiguousarray(np.transpose(gu_st[:, nf:, :], (1, 0, 2)), dtype="<u4").tobytes()

    # down streams: [F/16, E/16, dn_w] -> transpose to N-major [E/16, F/16, dn_w]
    dn_st = ms.get_raw(dn_e["parts"]["streams"])
    d_nm = np.ascontiguousarray(np.transpose(dn_st, (1, 0, 2)), dtype="<u4").tobytes()

    su_gu = ms.get_sign_in(gu_e, E)
    sv_gu = unpack_signs_f16(ms.get_raw(gu_e["parts"]["out_signs"]), 2 * F)
    sr_gu = np.ascontiguousarray(ms.get_raw(gu_e["parts"]["s_row"]).reshape(-1), dtype="<f4")
    su_d = ms.get_sign_in(dn_e, F)
    sv_d = unpack_signs_f16(ms.get_raw(dn_e["parts"]["out_signs"]), E)
    sr_d = np.ascontiguousarray(ms.get_raw(dn_e["parts"]["s_row"]).reshape(-1), dtype="<f4")

    up_off = len(g_nm)
    down_off = up_off + len(u_nm)
    tail_off = down_off + len(d_nm)
    hdr = struct.pack("<IIIHH", up_off, down_off, tail_off, gu_tid, dn_tid)
    tail = (
        su_gu.tobytes() + sv_gu[:F].tobytes() + sr_gu[:F].tobytes()
        + su_gu.tobytes() + sv_gu[F:].tobytes() + sr_gu[F:].tobytes()
        + su_d.tobytes() + sv_d.tobytes() + sr_d.tobytes()
    )
    raw = hdr + g_nm + u_nm + d_nm + tail
    pad = (-len(raw)) % 16
    return raw + (b"\x00" * pad)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq2-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="MiniCPM-o-5_5 FITQ2 3.50bpw")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sf_dir = pathlib.Path(args.fitq2_dir)
    ms = ManifestStore(sf_dir)
    cfg = json.loads((sf_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    tc.setdefault("full_attention_interval", 4)
    cfg.setdefault("image_token_id", 248056)
    cfg.setdefault("video_token_id", 248057)
    cfg.setdefault("vision_start_token_id", 248053)
    cfg.setdefault("vision_end_token_id", 248054)

    n_layers = int(tc["num_hidden_layers"])
    E = int(tc["hidden_size"])
    F = int(tc["moe_intermediate_size"])
    n_exp = int(tc["num_experts"])
    n_used = int(tc["num_experts_per_tok"])
    k_heads = int(tc["linear_num_key_heads"])
    v_heads = int(tc["linear_num_value_heads"])
    head_dim = int(tc["linear_key_head_dim"])
    layer_types = tc["layer_types"]
    qk_rows = 2 * k_heads * head_dim

    # Build a minimal Checkpoint shim for Q.model_kv & C.tokenizer_kv
    class FakeCk:
        pass
    ck = FakeCk()
    ck.dir = sf_dir
    ck.config = cfg
    ck.text = tc
    ck.shards = sorted(sf_dir.glob("*.safetensors"))

    tj = json.loads((sf_dir / "tokenizer.json").read_text())
    split_rx = [pr.get("pattern", {}).get("Regex") for pr in tj.get("pre_tokenizer", {}).get("pretokenizers", []) if pr.get("type") == "Split"][0]
    kv = Q.model_kv(ck, args.name, "qwen35moe", split=split_rx)
    A = "qwen35moe."
    kv.pop(A + "feed_forward_length", None)
    kv.update({
        A + "expert_count": n_exp,
        A + "expert_used_count": n_used,
        A + "expert_feed_forward_length": F,
        A + "expert_shared_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
        A + "fitq2_experts": 1,
    })

    # 1. Pack experts to temp file and record per-expert byte offsets
    tmp_exp = pathlib.Path(args.out + ".experts.tmp")
    offsets = np.zeros(n_layers * n_exp, dtype="<u8")
    exp_pos = 0
    print(f"[pack] Packing {n_layers}x{n_exp} FITQ2 mixed-bit routed experts...", flush=True)
    with open(tmp_exp, "wb") as ef:
        for l in range(n_layers):
            for e_idx in range(n_exp):
                offsets[l * n_exp + e_idx] = exp_pos
                blob = pack_expert_blob(ms, l, e_idx, E, F)
                ef.write(blob)
                exp_pos += len(blob)
            if (l + 1) % 10 == 0:
                print(f"  layer {l+1}/{n_layers}: {exp_pos/1024**3:.2f} GiB ({time.perf_counter()-t0:.1f}s)", flush=True)
    kv[A + "fitq2_experts_bytes"] = int(exp_pos)
    print(f"[pack] Routed experts done: {exp_pos/1024**3:.3f} GiB in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Pack GGUF dense/exact tensors to temp file
    tmp_gguf = pathlib.Path(args.out + ".gguf.tmp")
    tens = {}
    cur_off = 0
    align = MF.TENSOR_ALIGN

    def emit(out_f, name: str, tid: int, tname: str, shape: list[int], data: bytes):
        nonlocal cur_off
        pad = ((cur_off + align - 1) // align) * align - cur_off
        if pad:
            out_f.write(b"\x00" * pad)
            cur_off += pad
        out_f.write(data)
        tens[name] = {"type": tname, "type_id": tid, "shape": shape, "bytes": len(data), "offset": cur_off}
        cur_off += len(data)

    print("[pack] Packing dense projections, norms, embeddings, and lm_head...", flush=True)
    with open(tmp_gguf, "wb") as gf:
        # token_embd.weight -> BF16 [E, V]
        em = ms.tensors["model.language_model.embed_tokens.weight"]
        V = int(em["shape"][0])
        u8 = ms.get_raw(em["parts"]["u8"])
        sc = ms.get_raw(em["parts"]["scale"]).astype(np.float32)
        emb_bf16 = f32_to_bf16_u16((u8.astype(np.float32) - 128.0) * sc[:, None])
        emit(gf, "token_embd.weight", 30, "BF16", [E, V], emb_bf16.tobytes())
        del u8, emb_bf16

        # output_norm.weight -> F32 (+1.0)
        on = ms.get_f32("model.language_model.norm.weight") + np.float32(1.0)
        emit(gf, "output_norm.weight", 0, "F32", [E], np.ascontiguousarray(on, dtype="<f4").tobytes())

        # output.weight (lm_head) -> Q8_0 [E, V]
        hm = ms.tensors["lm_head.weight"]
        u8 = ms.get_raw(hm["parts"]["u8"])
        sc = ms.get_raw(hm["parts"]["scale"]).astype(np.float32)
        # Chunk rows to keep peak RAM low
        q8_parts = []
        for r0 in range(0, V, 16384):
            r1 = min(V, r0 + 16384)
            xf = (u8[r0:r1].astype(np.float32) - 128.0) * sc[r0:r1, None]
            q8_parts.append(q8_0_rows(xf))
        emit(gf, "output.weight", 8, "Q8_0", [E, V], b"".join(q8_parts))
        del u8, q8_parts

        # Per-layer tensors
        for l in range(n_layers):
            lp = f"model.language_model.layers.{l}."
            bp = f"blk.{l}."
            # Norms (+1.0)
            for src_s, dst_s in [("input_layernorm.weight", "attn_norm.weight"),
                                 ("post_attention_layernorm.weight", "post_attention_norm.weight")]:
                w = ms.get_f32(lp + src_s) + np.float32(1.0)
                emit(gf, bp + dst_s, 0, "F32", [int(w.size)], np.ascontiguousarray(w, dtype="<f4").tobytes())

            if layer_types[l] == "linear_attention":
                for src_s, dst_s, how in [
                    ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight", "vrows"),
                    ("linear_attn.in_proj_z.weight", "attn_gate.weight", "zrows"),
                    ("linear_attn.out_proj.weight", "ssm_out.weight", "vcols"),
                ]:
                    tid, tname, shape, blob = pack_dense_fitq2(ms, lp + src_s, how, v_heads, k_heads, head_dim)
                    emit(gf, bp + dst_s, tid, tname, shape, blob)

                # BF16 heads-permuted alpha/beta
                idx_h = C._index("heads", v_heads, qk_rows, v_heads)
                for src_s, dst_s in [("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
                                     ("linear_attn.in_proj_b.weight", "ssm_beta.weight")]:
                    u16 = ms.get_raw_u16(lp + src_s)
                    if idx_h is not None:
                        u16 = np.ascontiguousarray(u16[idx_h])
                    emit(gf, bp + dst_s, 30, "BF16", [int(u16.shape[1]), int(u16.shape[0])], u16.tobytes())

                # A_log -> -exp, heads-permuted F32
                alog = (-np.exp(ms.get_f32(lp + "linear_attn.A_log").astype(np.float64))).astype("<f4")
                if idx_h is not None:
                    alog = np.ascontiguousarray(alog[idx_h])
                emit(gf, bp + "ssm_a", 0, "F32", [int(alog.size)], alog.tobytes())

                # dt_bias -> heads-permuted F32
                dt = ms.get_f32(lp + "linear_attn.dt_bias").astype("<f4")
                if idx_h is not None:
                    dt = np.ascontiguousarray(dt[idx_h])
                emit(gf, bp + "ssm_dt.bias", 0, "F32", [int(dt.size)], dt.tobytes())

                # conv1d -> [ch, 1, k] -> [ch, k], gconv-permuted F32
                cv = ms.get_f32(lp + "linear_attn.conv1d.weight")[:, 0, :]
                idx_c = C._index("gconv", cv.shape[0], qk_rows, v_heads)
                if idx_c is not None:
                    cv = np.ascontiguousarray(cv[idx_c])
                emit(gf, bp + "ssm_conv1d.weight", 0, "F32", [int(cv.shape[1]), int(cv.shape[0])], np.ascontiguousarray(cv, dtype="<f4").tobytes())

                # linear_attn.norm.weight -> F32 id (no +1)
                sn = ms.get_f32(lp + "linear_attn.norm.weight").astype("<f4")
                emit(gf, bp + "ssm_norm.weight", 0, "F32", [int(sn.size)], sn.tobytes())
            else:
                for src_s, dst_s in [
                    ("self_attn.q_proj.weight", "attn_q.weight"),
                    ("self_attn.k_proj.weight", "attn_k.weight"),
                    ("self_attn.v_proj.weight", "attn_v.weight"),
                    ("self_attn.o_proj.weight", "attn_output.weight"),
                ]:
                    tid, tname, shape, blob = pack_dense_fitq2(ms, lp + src_s, "id", v_heads, k_heads, head_dim)
                    emit(gf, bp + dst_s, tid, tname, shape, blob)
                for src_s, dst_s in [("self_attn.q_norm.weight", "attn_q_norm.weight"),
                                     ("self_attn.k_norm.weight", "attn_k_norm.weight")]:
                    w = ms.get_f32(lp + src_s) + np.float32(1.0)
                    emit(gf, bp + dst_s, 0, "F32", [int(w.size)], np.ascontiguousarray(w, dtype="<f4").tobytes())

            # Shared expert (FITQ2) + routers (BF16)
            for src_s, dst_s in [
                ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"),
                ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
                ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"),
            ]:
                tid, tname, shape, blob = pack_dense_fitq2(ms, lp + src_s, "id", v_heads, k_heads, head_dim)
                emit(gf, bp + dst_s, tid, tname, shape, blob)

            for src_s, dst_s in [
                ("mlp.gate.weight", "ffn_gate_inp.weight"),
                ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"),
            ]:
                u16 = ms.get_raw_u16(lp + src_s)
                emit(gf, bp + dst_s, 30, "BF16", [int(u16.shape[1]), int(u16.shape[0])], np.ascontiguousarray(u16, dtype="<u2").tobytes())

    ms.close()
    print(f"[pack] Dense + embed + head done: {cur_off/1024**3:.3f} GiB in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Assemble final .basalt with tokenizer files + meta + gguf + experts + experts.offsets
    meta = {
        "format": "basalt",
        "version": 2,
        "name": args.name,
        "arch": "qwen35moe",
        "converter": {"tool": "tools/convert/pack_fitq2_qwen35moe.py"},
        "gguf_kv": kv,
        "tensors": tens,
        "experts": {
            "format": "fitq2_mixed",
            "count": n_exp,
            "used": n_used,
            "ff": F,
            "layers": n_layers,
            "bytes": int(exp_pos),
        },
    }
    with tempfile.TemporaryDirectory() as td:
        TOK.extract_metadata(kv, pathlib.Path(td))
        w = MF.ModelWriter(args.out)
        w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        for p in sorted(q for q in (pathlib.Path(td) / "tokenizer").iterdir() if q.is_file()):
            w.add_file(f"tokenizer/{p.name}", str(p))
        w.add_file("gguf", str(tmp_gguf))
        w.add_file("experts", str(tmp_exp))
        w.add_bytes("experts.offsets", offsets.tobytes())
        w.close()

    tmp_gguf.unlink(missing_ok=True)
    tmp_exp.unlink(missing_ok=True)
    sz = os.path.getsize(args.out)
    print(f"[pack] WROTE {args.out} ({sz/1024**3:.3f} GiB) in {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()

