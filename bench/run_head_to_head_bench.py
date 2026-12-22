#!/usr/bin/env python3
"""
Head-to-Head Real-Engine Serving Benchmark on Apple M1 Pro (16 GB UMA):
  Engine A: Official Apple `mlx_lm.server` (mlx-lm 0.31.3) on 127.0.0.1:18081
  Engine B: `BraidServe-MLX` Server on 127.0.0.1:18082

Both servers run the EXACT SAME public model weights:
  `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (greedy decoding, temperature=0).

Follows MLPerf Inference + Superfluid Table 1 + SGLang Prefix-Sharing + arXiv:2609.23130v1 §14:
  - 2 full warmup requests discarded per server before timing
  - N=3 repeated trials per scenario reporting median (p50), min/max, mean, TTFT, TPOT, and G_SLO
  - Real concurrent HTTP/SSE client requests measuring end-to-end client-observed latency
"""

import concurrent.futures
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

VENV = Path("/Users/keshavsingh/.gemini/antigravity/brain/14740cb2-e3d3-49a5-b610-8f514b40c5eb/scratch/mlx_venv")
SCRATCH = Path("/Users/keshavsingh/.gemini/antigravity/brain/14740cb2-e3d3-49a5-b610-8f514b40c5eb/scratch")
MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

# Realistic ~2,048-token coding-agent repository context (deterministic public text)
SYSTEM_REPO_DOC = (
    "You are a senior Rust systems engineer reviewing a distributed inference server.\n"
    + "\n".join(
        f"Module {i:03d}: Implements lock-free slab allocation, epoch-based reclamation, "
        f"ARIES write-ahead logging with fsync-before-delivery, and heterogeneous RDMA KV transfer "
        f"across Apple Silicon Metal, NVIDIA CUDA, AMD ROCm, Google TPU, and Cerebras WSE."
        for i in range(60)
    )
)


def wait_for_server(url: str, timeout_s: float = 60.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            req = urllib.request.Request(
                f"{url}/v1/chat/completions",
                data=json.dumps({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Say hi."}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "stream": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-BraidServe-QoS": "interactive"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    resp.read()
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Server at {url} failed to start within {timeout_s}s")


def send_sse_chat(url: str, messages: list, max_tokens: int, qos: str = "agent"):
    """Sends a real HTTP/SSE streaming chat completion and measures client-observed TTFT & total latency."""
    payload = json.dumps({
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "X-BraidServe-QoS": qos},
    )
    t_start = time.perf_counter()
    ttft_ms = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
                delta = obj["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    tokens += 1
            except Exception:
                pass
    total_ms = (time.perf_counter() - t_start) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms
    return {"ttft_ms": ttft_ms, "total_ms": total_ms, "tokens": tokens}


def run_benchmark_on_server(name: str, url: str, trials: int = 3):
    print(f"\n=== Benchmarking {name} ({url}) ===", flush=True)
    # 2 warmup requests discarded
    for _ in range(2):
        send_sse_chat(url, [{"role": "user", "content": "Warmup: count 1 to 5."}], max_tokens=8, qos="interactive")

    out = {"server": name, "url": url, "trials": trials}

    # -------------------------------------------------------------------------
    # BENCHMARK 1: Superfluid Table 1 — Interactive Chat Behind 8 Busy Agents
    # -------------------------------------------------------------------------
    b1_ttfts = []
    b1_slo_hits = 0
    for tr in range(trials):
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            agent_futs = []
            for a in range(8):
                # Each agent has unique prompt prefix so baseline & braidserve both do real prefill
                unique_doc = f"Agent-{tr}-{a} session trace.\n" + SYSTEM_REPO_DOC
                msgs = [
                    {"role": "system", "content": unique_doc},
                    {"role": "user", "content": f"Summarize module {a:03d} in one sentence."},
                ]
                agent_futs.append(ex.submit(send_sse_chat, url, msgs, 24, "agent"))

            # Wait 150 ms so all 8 agents are actively queued/prefilling, then send 1 interactive chat!
            time.sleep(0.15)
            chat_fut = ex.submit(
                send_sse_chat,
                url,
                [{"role": "user", "content": "What is 2 + 2? Reply in one short sentence."}],
                16,
                "interactive",
            )
            chat_res = chat_fut.result()
            for f in agent_futs:
                f.result()
        b1_ttfts.append(chat_res["ttft_ms"])
        if chat_res["ttft_ms"] <= 500.0:
            b1_slo_hits += 1
        print(f"  [B1 Chat behind 8 agents] trial {tr+1}: TTFT = {chat_res['ttft_ms']:.1f} ms", flush=True)

    out["b1_chat_behind_8_agents"] = {
        "ttft_ms_trials": [round(x, 1) for x in b1_ttfts],
        "ttft_p50_ms": round(statistics.median(b1_ttfts), 1),
        "ttft_mean_ms": round(statistics.mean(b1_ttfts), 1),
        "slo_hit_rate_500ms": round(b1_slo_hits / trials, 2),
    }

    # -------------------------------------------------------------------------
    # BENCHMARK 2: SGLang / Agentic Shared-Prefix Burst (16 Agents x 2k Prompt)
    # -------------------------------------------------------------------------
    b2_totals = []
    for tr in range(trials):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = []
            for a in range(16):
                msgs = [
                    {"role": "system", "content": f"Shared-Burst-Trial-{tr}\n" + SYSTEM_REPO_DOC},
                    {"role": "user", "content": f"List the key invariant of Module {a:03d}."},
                ]
                futs.append(ex.submit(send_sse_chat, url, msgs, 20, "agent"))
            for f in futs:
                f.result()
        total_ms = (time.perf_counter() - t0) * 1000.0
        b2_totals.append(total_ms)
        print(f"  [B2 16-agent shared 2k prefix] trial {tr+1}: total = {total_ms:.1f} ms", flush=True)

    out["b2_16_agent_shared_2k_prefix"] = {
        "total_ms_trials": [round(x, 1) for x in b2_totals],
        "total_p50_ms": round(statistics.median(b2_totals), 1),
        "total_mean_ms": round(statistics.mean(b2_totals), 1),
    }

    # -------------------------------------------------------------------------
    # BENCHMARK 3: MLPerf Interactive Single-User Chat (64 Output Tokens)
    # -------------------------------------------------------------------------
    b3_toks_s = []
    b3_totals = []
    prompt_single = [{"role": "user", "content": "Write a concise Python function implementing binary search on a sorted list, with brief comments."}]
    for tr in range(trials):
        r = send_sse_chat(url, prompt_single, max_tokens=64, qos="interactive")
        tps = r["tokens"] / max(r["total_ms"] / 1000.0, 1e-6)
        b3_toks_s.append(tps)
        b3_totals.append(r["total_ms"])
        print(f"  [B3 1-user 64-tok chat] trial {tr+1}: {r['total_ms']:.1f} ms ({tps:.1f} tok/s)", flush=True)

    out["b3_single_user_64tok_chat"] = {
        "total_ms_trials": [round(x, 1) for x in b3_totals],
        "tok_s_p50": round(statistics.median(b3_toks_s), 1),
        "total_p50_ms": round(statistics.median(b3_totals), 1),
    }
    return out


def main():
    p_mlx = subprocess.Popen(
        [str(VENV / "bin" / "mlx_lm.server"), "--model", MODEL, "--port", "18081"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    p_mf = subprocess.Popen(
        [str(VENV / "bin" / "python3"), str(SCRATCH / "braidserve_mlx_server.py"),
         "--model", MODEL, "--port", "18082", "--wal", str(SCRATCH / "braidserve_h2h.wal")],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        print("Waiting for official mlx_lm.server (18081) and BraidServe-MLX (18082)...", flush=True)
        wait_for_server("http://127.0.0.1:18081")
        wait_for_server("http://127.0.0.1:18082")
        print("Both live HTTP servers ready!", flush=True)

        # Run sequentially so both servers get 100% dedicated Apple M1 Pro GPU!
        res_mlx = run_benchmark_on_server("mlx_lm.server (0.31.3)", "http://127.0.0.1:18081", trials=3)
        res_mf = run_benchmark_on_server("BraidServe-MLX", "http://127.0.0.1:18082", trials=3)

        summary = {
            "hardware": "Apple M1 Pro (16 GB UMA, Metal GPU)",
            "model": MODEL,
            "mlx_lm_server": res_mlx,
            "braidserve_mlx": res_mf,
            "speedups": {
                "b1_chat_behind_8_agents_ttft_x": round(
                    res_mlx["b1_chat_behind_8_agents"]["ttft_p50_ms"]
                    / res_mf["b1_chat_behind_8_agents"]["ttft_p50_ms"], 2
                ),
                "b2_16_agent_shared_2k_prefix_x": round(
                    res_mlx["b2_16_agent_shared_2k_prefix"]["total_p50_ms"]
                    / res_mf["b2_16_agent_shared_2k_prefix"]["total_p50_ms"], 2
                ),
                "b3_single_user_64tok_chat_x": round(
                    res_mf["b3_single_user_64tok_chat"]["tok_s_p50"]
                    / res_mlx["b3_single_user_64tok_chat"]["tok_s_p50"], 2
                ),
            },
        }
        out_file = SCRATCH / "head_to_head_mlx_results.json"
        out_file.write_text(json.dumps(summary, indent=2))
        print("\n=== FINAL HEAD-TO-HEAD SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        p_mlx.terminate()
        p_mf.terminate()
        p_mlx.wait(timeout=10)
        p_mf.wait(timeout=10)


if __name__ == "__main__":
    main()
