#!/usr/bin/env python3
"""Comprehensive Spark GB10 benchmark for Basalt FITQ 2.0 models (plain + spec sweep + 2K/8K prefill + C1..C12 concurrency)."""
from __future__ import annotations
import argparse, concurrent.futures, json, os, pathlib, re, signal, subprocess, sys, time, urllib.request

BASALT_BIN = "/home/davidwallace/ip620-basalt-fitq2/bin/basalt"
PORT = 8895

PROSE_PROMPT = (
    "Explain in thorough, clear technical prose how memory bandwidth, L2 cache residency, "
    "warp occupancy, and speculative decoding interact on a unified-memory GPU like NVIDIA GB10 "
    "when serving quantized Mixture-of-Experts and dense language models."
)
CODE_PROMPT = (
    "Write a complete, self-contained Python 3 module implementing an async token-bucket rate limiter "
    "with sliding-window burst accounting, per-tenant fairness queues, Prometheus-style metrics export, "
    "and comprehensive unit tests using unittest. Use clean type annotations and docstrings."
)
JSON_PROMPT = (
    "Generate a valid JSON object representing a detailed datacenter hardware inventory for a 6-node "
    "AI inference cluster. Include fields: cluster_name, region, nodes (array of 6 objects each with "
    "hostname, gpu_model, memory_gb, interconnect, services array with port, model, quant, max_ctx, "
    "and health_thresholds object). Output ONLY valid JSON with no markdown fences."
)

def make_long_prompt(target_tokens: int) -> str:
    unit = (
        "The architectural separation between prefill compute throughput and autoregressive decode "
        "memory bandwidth defines modern transformer inference optimization across unified memory systems. "
    )
    # ~24 tokens per repeat
    reps = max(1, target_tokens // 24)
    return (unit * reps) + "\n\nSummarize the central theme above in three concise sentences."

def http_req(url: str, payload: dict | None = None, timeout: int = 300) -> dict:
    if payload is None:
        req = urllib.request.Request(url)
    else:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())

def wait_ready(proc, port: int, log_path: str, timeout: int = 240) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            tail = pathlib.Path(log_path).read_text(errors="replace")[-2500:]
            raise RuntimeError(f"basalt exited early rc={proc.returncode}\n{tail}")
        try:
            r = http_req(f"http://127.0.0.1:{port}/health", timeout=3)
            if r.get("status") in ("ok", "ready", "healthy") or r:
                return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"basalt did not become ready on :{port} in {timeout}s")

def run_chat(port: int, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> dict:
    t0 = time.perf_counter()
    res = http_req(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        {
            "model": "default",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=300,
    )
    dt = time.perf_counter() - t0
    u = res.get("usage", {})
    t_info = res.get("timings", {})
    msg = res["choices"][0]["message"]
    content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    ptok = int(u.get("prompt_tokens", 0))
    ctok = int(u.get("completion_tokens", 0))
    # Extract Basalt timings if present
    pp_tps = t_info.get("prompt_per_second")
    tg_tps = t_info.get("predicted_per_second")
    pp_ms = t_info.get("prompt_ms")
    tg_ms = t_info.get("predicted_ms")
    return {
        "ptok": ptok,
        "ctok": ctok,
        "wall_s": round(dt, 3),
        "wall_tps": round(ctok / dt, 2) if dt > 0 else 0.0,
        "pp_tps": round(pp_tps, 1) if pp_tps else (round(ptok / (pp_ms / 1000.0), 1) if pp_ms else None),
        "tg_tps": round(tg_tps, 2) if tg_tps else (round(ctok / (tg_ms / 1000.0), 2) if tg_ms else None),
        "pp_ms": round(pp_ms, 1) if pp_ms else None,
        "tg_ms": round(tg_ms, 1) if tg_ms else None,
        "timings": t_info,
        "preview": content[:140].replace("\n", " "),
        "full_text": content,
    }

def run_concurrent(port: int, c: int, max_tokens: int = 256) -> dict:
    prompts = [
        f"Request #{i+1}: " + ([PROSE_PROMPT, CODE_PROMPT, JSON_PROMPT][i % 3])
        for i in range(c)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        futs = [ex.submit(run_chat, port, p, max_tokens, 0.0) for p in prompts]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_ctok = sum(o["ctok"] for o in outs)
    tot_ptok = sum(o["ptok"] for o in outs)
    agg_tps = tot_ctok / wall if wall > 0 else 0.0
    per_stream = agg_tps / c
    return {
        "concurrency": c,
        "total_ctok": tot_ctok,
        "total_ptok": tot_ptok,
        "wall_s": round(wall, 3),
        "agg_tps": round(agg_tps, 2),
        "per_stream_tps": round(per_stream, 2),
    }

def start_server(model_path: str, extra_args: list[str], log_path: str, max_running: int = 12, max_ctx: int = 16384):
    cmd = [
        "/home/davidwallace/ip620-basalt-venv/bin/python", "-m", "serve.server",
        "--engine-bin", BASALT_BIN,
        "--model", model_path,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--max-running", str(max_running),
        "--request-lines",
        "--max-context", str(max_ctx),
    ] + extra_args
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=str(pathlib.Path(BASALT_BIN).parents[1]), stdout=lf, stderr=subprocess.STDOUT)
    boot_s = wait_ready(proc, PORT, log_path)
    return proc, lf, boot_s

def stop_server(proc, lf):
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    lf.close()
    time.sleep(1.0)

def bench_config(name: str, model_path: str, extra_args: list[str], log_dir: pathlib.Path,
                 do_prefill: bool = False, do_concurrency: bool = False, max_running: int = 12, max_ctx: int = 16384):
    log_path = str(log_dir / f"{name}.log")
    proc, lf, boot_s = start_server(model_path, extra_args, log_path, max_running=max_running, max_ctx=max_ctx)
    try:
        # Warmup
        _ = run_chat(PORT, "Say hello in one sentence.", max_tokens=32, temperature=0.0)
        prose = run_chat(PORT, PROSE_PROMPT, max_tokens=384, temperature=0.0)
        code = run_chat(PORT, CODE_PROMPT, max_tokens=384, temperature=0.0)
        js = run_chat(PORT, JSON_PROMPT, max_tokens=384, temperature=0.0)
        avg_tg = round(sum((x["tg_tps"] or x["wall_tps"]) for x in (prose, code, js)) / 3.0, 2)
        res = {
            "config": name,
            "extra_args": extra_args,
            "boot_s": round(boot_s, 2),
            "prose": {k: v for k, v in prose.items() if k != "full_text"},
            "code": {k: v for k, v in code.items() if k != "full_text"},
            "json": {k: v for k, v in js.items() if k != "full_text"},
            "avg_tg_tps": avg_tg,
            "prose_text": prose["full_text"],
        }
        if do_prefill:
            pf = {}
            for ntok in (2048, 8192):
                p_txt = make_long_prompt(ntok)
                r_pf = run_chat(PORT, p_txt, max_tokens=16, temperature=0.0)
                pf[f"pp{ntok}"] = {k: v for k, v in r_pf.items() if k != "full_text"}
            res["prefill"] = pf
        if do_concurrency:
            conc = []
            for c in (1, 2, 4, 8, 12):
                if c <= max_running:
                    conc.append(run_concurrent(PORT, c, max_tokens=256))
            res["concurrency"] = conc
        # Extract any drafter acceptance / trunk lines from log
        log_txt = pathlib.Path(log_path).read_text(errors="replace")
        trunk_lines = [ln for ln in log_txt.splitlines() if any(k in ln.lower() for k in ("trunk", "dflash", "draft", "assistant", "acc=", "tg=", "pp="))][-30:]
        res["log_hints"] = trunk_lines
        return res
    finally:
        stop_server(proc, lf)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--specs", default="1,4,6,8,12")
    ap.add_argument("--extra", default="")
    ap.add_argument("--max-running", type=int, default=12)
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log_dir = pathlib.Path(f"/tmp/bench_{args.tag}")
    log_dir.mkdir(parents=True, exist_ok=True)
    base_extra = args.extra.split() if args.extra.strip() else []
    specs = [int(x) for x in args.specs.split(",") if x.strip()]

    results = {"tag": args.tag, "model": args.model, "runs": []}
    plain_text = None
    best_spec = None
    best_tps = -1.0

    for sp in specs:
        ex = list(base_extra) + ["--spec", str(sp)]
        cname = f"spec_{sp}"
        print(f"\n=== [{args.tag}] Running {cname} ({ex}) ===", flush=True)
        r = bench_config(cname, args.model, ex, log_dir, do_prefill=(sp == specs[0]), do_concurrency=False,
                         max_running=args.max_running, max_ctx=args.max_ctx)
        if sp in (0, 1):
            plain_text = r["prose_text"]
        elif plain_text is not None:
            # Check prefix match with plain greedy!
            a, b = plain_text, r["prose_text"]
            n_match = 0
            for ca, cb in zip(a, b):
                if ca == cb: n_match += 1
                else: break
            r["greedy_match_chars"] = n_match
            r["greedy_exact"] = (a == b)
        r.pop("prose_text", None)
        print(f"  -> avg={r['avg_tg_tps']} tok/s (prose={r['prose']['tg_tps'] or r['prose']['wall_tps']}, code={r['code']['tg_tps'] or r['code']['wall_tps']}, json={r['json']['tg_tps'] or r['json']['wall_tps']})", flush=True)
        if "prefill" in r:
            for k, v in r["prefill"].items():
                print(f"  -> {k}: ptok={v['ptok']} pp_tps={v['pp_tps']} pp_ms={v['pp_ms']} wall={v['wall_s']}s", flush=True)
        results["runs"].append(r)
        if sp >= 2 and r["avg_tg_tps"] > best_tps:
            best_tps = r["avg_tg_tps"]
            best_spec = sp

    # Now run full prefill + C1..C12 concurrency at best_spec (and also check plain if no spec > 1)
    win_spec = best_spec if best_spec is not None else 1
    print(f"\n=== [{args.tag}] Full Prefill + Concurrency sweep at optimal --spec {win_spec} ===", flush=True)
    ex = list(base_extra) + ["--spec", str(win_spec)]
    r_full = bench_config(f"optimal_spec_{win_spec}_full", args.model, ex, log_dir,
                          do_prefill=True, do_concurrency=True, max_running=args.max_running, max_ctx=args.max_ctx)
    r_full.pop("prose_text", None)
    results["optimal_spec"] = win_spec
    results["optimal_full"] = r_full
    print("  CONCURRENCY:", json.dumps(r_full.get("concurrency", [])), flush=True)
    print("  PREFILL:", json.dumps(r_full.get("prefill", {})), flush=True)

    pathlib.Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSAVED -> {args.out}", flush=True)

if __name__ == "__main__":
    main()

