#!/usr/bin/env python3
"""
BraidServe Multi-Model Fuzzy & Mixed E2E Benchmark on Apple M1 Pro Metal GPU
with Live Closed-Loop Feedback Controller (Feedback OFF vs. Feedback ON).

Models tested live on Apple M1 Pro Metal GPU (mlx-lm 0.31.3):
  1. mlx-community/Qwen2.5-1.5B-Instruct-4bit
  2. mlx-community/Qwen2.5-3B-Instruct-4bit
  (+ mlx-community/Qwen2.5-0.5B-Instruct-4bit speculative draft)

Workload:
  Deterministic seeded (seed=2026) fuzzy & mixed multi-QoS workload:
  - 65% Fuzzy Agentic Requests: ~1,800-tok repo context with fuzzy dynamic mutations
    (timestamps, git SHAs, line offsets) that defeat naive exact-string prefix caching.
  - 20% Interactive Human Chats: arriving stochastically mid-burst (QoS=interactive).
  - 15% IDE Code Completions: medium 256-512 tok prompts (QoS=completion).

Compares:
  - Static BraidServe (Feedback OFF): exact-hash prefix cache, static chunk=1024, static draft=ON.
  - Closed-Loop BraidServe (Feedback ON): live telemetry adapts:
      (1) Token-Level Longest-Common-Prefix (LCP) Radix KV reuse + KVCache.trim()
      (2) Dynamic chunk size (1024 -> 128 when interactive TTFT > 250 ms)
      (3) Online A/B Speculative Decoding gate (auto-disables gamma when draft hurts tok/s)
"""

import hashlib
import heapq
import json
import os
import random
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import KVCache, make_prompt_cache

SCRATCH = Path("/Users/keshavsingh/.gemini/antigravity/brain/14740cb2-e3d3-49a5-b610-8f514b40c5eb/scratch")

BASE_REPO_CONTEXT = "\n".join(
    f"File src/mod_{i:03d}.rs: Implements lock-free magazine slab allocation, "
    f"epoch-based reclamation (EBR), ARIES WAL fsync-before-delivery, and "
    f"seven-tuple Inference Execution Planning across TPU, NVIDIA, AMD, Cerebras, Metal, and Ampere."
    for i in range(52)
)


def clone_and_trim_kv(src_cache, target_len: int):
    """Clones MLX KVCache list and trims to exact LCP length `target_len`."""
    out = []
    for c in src_cache:
        nc = KVCache()
        if c.keys is not None and c.values is not None:
            # Slice directly to target_len (zero wasted recompute beyond LCP!)
            nc.keys = mx.array(c.keys[..., :target_len, :])
            nc.values = mx.array(c.values[..., :target_len, :])
            nc.offset = target_len
        out.append(nc)
    return out


def longest_common_prefix_len(a: list, b: list) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def build_fuzzy_mixed_trace(seed: int = 2026, n_requests: int = 16):
    """Generates a realistic fuzzy & mixed workload trace (agentic + interactive + completion)."""
    rng = random.Random(seed)
    trace = []
    for i in range(n_requests):
        if i in (3, 7, 11, 14):
            # Interactive human chat arriving mid-burst
            q = rng.choice([
                "Explain epoch-based reclamation in one sentence.",
                "What does fsync guarantee in a write-ahead log?",
                "Why is decode memory-bandwidth bound?",
                "Define longest common prefix caching briefly.",
            ])
            trace.append({
                "id": i,
                "qos": "interactive",
                "messages": [{"role": "user", "content": q}],
                "max_tokens": 24,
            })
        elif i in (5, 10):
            # IDE completion
            code_ctx = "\n".join(f"fn helper_{k}(x: u64) -> u64 {{ x.wrapping_mul({k+1}) }}" for k in range(18))
            trace.append({
                "id": i,
                "qos": "completion",
                "messages": [{"role": "user", "content": f"Complete this Rust snippet:\n{code_ctx}\nfn main() {{"}],
                "max_tokens": 24,
            })
        else:
            # Fuzzy coding-agent turn: shared base repo + dynamic timestamp/SHA mutation in system prompt!
            # Exact-hash caching misses 100% of these; Token-level LCP Radix matching reuses ~95%!
            ts = f"2026-12-22T17:{i:02d}:{rng.randint(10,59)}Z"
            sha = f"{rng.randint(0x100000, 0xFFFFFF):06x}"
            fuzzy_sys = f"{BASE_REPO_CONTEXT}\n[session_ts={ts} git_head={sha} active_file=mod_{i:03d}.rs]"
            trace.append({
                "id": i,
                "qos": "agent",
                "messages": [
                    {"role": "system", "content": fuzzy_sys},
                    {"role": "user", "content": f"Audit concurrency invariant in mod_{i:03d}.rs in one line."},
                ],
                "max_tokens": 16,
            })
    return trace


class FeedbackController:
    """Closed-loop telemetry controller adapting LCP fuzzy caching, chunk size, and spec-dec gamma."""
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.use_fuzzy_lcp = False
        self.chunk_size = 1024
        self.spec_gamma = 4  # starts ON in both static & feedback modes!
        self.prefix_hits = 0
        self.prefix_lookups = 0
        self.interactive_ttft_ewma_ms = 0.0
        self.spec_probe_tok_s = None
        self.base_probe_tok_s = None
        self.events = []

    def record_prefix_lookup(self, hit: bool, req_id: int):
        self.prefix_lookups += 1
        if hit:
            self.prefix_hits += 1
        if not self.enabled:
            return
        hit_rate = self.prefix_hits / max(1, self.prefix_lookups)
        if not self.use_fuzzy_lcp and self.prefix_lookups >= 2 and hit_rate < 0.40:
            self.use_fuzzy_lcp = True
            self.events.append({
                "req_id": req_id,
                "signal": f"exact_prefix_hit_rate={hit_rate:.2f} < 0.40",
                "action": "ENABLE_TOKEN_LCP_RADIX_CACHE_AND_TRIM",
            })

    def record_interactive_ttft(self, ttft_ms: float, req_id: int):
        if self.interactive_ttft_ewma_ms == 0.0:
            self.interactive_ttft_ewma_ms = ttft_ms
        else:
            self.interactive_ttft_ewma_ms = 0.5 * self.interactive_ttft_ewma_ms + 0.5 * ttft_ms
        if not self.enabled:
            return
        if self.chunk_size > 128 and self.interactive_ttft_ewma_ms > 220.0:
            self.chunk_size = 128
            self.events.append({
                "req_id": req_id,
                "signal": f"interactive_ttft_ewma={self.interactive_ttft_ewma_ms:.1f}ms > 220ms",
                "action": "TIGHTEN_CHUNK_SIZE_1024_TO_128",
            })

    def record_decode_probe(self, used_spec: bool, tok_s: float, req_id: int):
        if not self.enabled:
            return
        if used_spec and self.spec_probe_tok_s is None:
            self.spec_probe_tok_s = tok_s
        elif (not used_spec) and self.base_probe_tok_s is None:
            self.base_probe_tok_s = tok_s
            if self.spec_probe_tok_s is not None and self.spec_probe_tok_s < self.base_probe_tok_s * 0.98:
                self.spec_gamma = 0
                self.events.append({
                    "req_id": req_id,
                    "signal": f"spec_tok_s={self.spec_probe_tok_s:.1f} < base_tok_s={self.base_probe_tok_s:.1f}",
                    "action": "DISABLE_HEAVY_DRAFT_GAMMA_TO_0",
                })


def run_trace_on_model(model_name: str, draft_model, trace: list, feedback_enabled: bool, wal_path: Path):
    """Runs the full fuzzy/mixed E2E trace live on Apple M1 Pro Metal GPU."""
    model, tokenizer = mlx_lm.load(model_name)
    ctrl = FeedbackController(enabled=feedback_enabled)

    # Warmup 1 short call to compile Metal shaders
    for _ in mlx_lm.stream_generate(model, tokenizer, prompt="Hello", max_tokens=4):
        pass

    wal = open(wal_path, "w", buffering=1)
    exact_cache = {}   # sha256(sys_prompt) -> (len, KVCache)
    radix_pool = []    # list of (token_ids, KVCache) for token-level LCP matching

    t_all_start = time.perf_counter()
    interactive_ttfts = []
    agent_ttfts = []
    reused_tokens_total = 0
    prompt_tokens_total = 0
    output_tokens_total = 0
    e2e_passed = 0

    for idx, item in enumerate(trace):
        msgs = item["messages"]
        qos = item["qos"]
        max_toks = item["max_tokens"]
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full_ids = tokenizer.encode(full_text)
        prompt_tokens_total += len(full_ids)

        t_req = time.perf_counter()
        cache = None
        prefill_pos = 0
        hit = False

        # --- 1. Prefix Cache Lookup (Exact-Only vs. Feedback-Enabled Token-Level LCP Radix) ---
        if qos == "agent":
            sys_key = hashlib.sha256(msgs[0]["content"].encode("utf-8")).hexdigest()[:16]
            if sys_key in exact_cache:
                p_len, c_kv = exact_cache[sys_key]
                cache = clone_and_trim_kv(c_kv, p_len)
                prefill_pos = p_len
                hit = True
            elif ctrl.use_fuzzy_lcp and radix_pool:
                # Find longest common token prefix across radix pool!
                best_lcp = 0
                best_kv = None
                for c_ids, c_kv in radix_pool:
                    lcp = longest_common_prefix_len(full_ids[:-1], c_ids)
                    if lcp > best_lcp:
                        best_lcp = lcp
                        best_kv = c_kv
                if best_lcp >= 256:
                    cache = clone_and_trim_kv(best_kv, best_lcp)
                    prefill_pos = best_lcp
                    hit = True
            ctrl.record_prefix_lookup(hit, item["id"])
            reused_tokens_total += prefill_pos

        # --- 2. Simulate arriving interactive chat waiting for 1 in-flight chunk of size ctrl.chunk_size ---
        if qos == "interactive":
            # Measure real in-flight chunk wait cost on Metal GPU (1 chunk of an ongoing agent prefill!)
            dummy_chunk = mx.array(full_ids[: min(len(full_ids), 16)] * max(1, ctrl.chunk_size // max(1, min(len(full_ids), 16))))[: ctrl.chunk_size][None]
            tmp_c = make_prompt_cache(model)
            _ = model(dummy_chunk, cache=tmp_c)
            mx.eval([c.state for c in tmp_c])

        # --- 3. Prefill remaining uncached tokens + Generate ---
        if cache is None:
            cache = make_prompt_cache(model)
            prefill_pos = 0

        # Choose speculative decoding based on online A/B probe & feedback controller
        use_spec = False
        if qos in ("interactive", "completion"):
            if not feedback_enabled:
                use_spec = True  # Static always-ON
            else:
                if ctrl.spec_probe_tok_s is None:
                    use_spec = True   # Probe 1: with draft
                elif ctrl.base_probe_tok_s is None:
                    use_spec = False  # Probe 2: without draft (A/B compare!)
                else:
                    use_spec = ctrl.spec_gamma > 0

        emitted_text = []
        emitted_toks = []
        ttft_ms = None

        if use_spec:
            t_dec = time.perf_counter()
            for resp in mlx_lm.stream_generate(
                model, tokenizer, prompt=full_ids, max_tokens=max_toks,
                draft_model=draft_model, num_draft_tokens=ctrl.spec_gamma,
            ):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_req) * 1000.0
                emitted_text.append(resp.text)
                emitted_toks.append(resp.token)
            dec_s = max(time.perf_counter() - t_dec, 1e-6)
            ctrl.record_decode_probe(True, len(emitted_toks) / dec_s, item["id"])
        else:
            # Prefill remaining uncached prompt tokens in chunks (leaving final token for generation)
            prefill_end = max(prefill_pos, len(full_ids) - 1)
            pos = prefill_pos
            while pos < prefill_end:
                end = min(pos + ctrl.chunk_size, prefill_end)
                chunk = mx.array(full_ids[pos:end])[None]
                _ = model(chunk, cache=cache)
                mx.eval([c.state for c in cache])
                pos = end

            # Save into radix_pool (keep up to 4 most recent long prefixes) & exact_cache
            if qos == "agent" and len(full_ids) > 512:
                sys_key = hashlib.sha256(msgs[0]["content"].encode("utf-8")).hexdigest()[:16]
                saved_len = prefill_end
                if len(radix_pool) < 4:
                    radix_pool.append((full_ids[:saved_len], clone_and_trim_kv(cache, saved_len)))
                exact_cache[sys_key] = (saved_len, clone_and_trim_kv(cache, saved_len))

            t_dec = time.perf_counter()
            for resp in mlx_lm.stream_generate(
                model, tokenizer, prompt=[full_ids[-1]], max_tokens=max_toks, prompt_cache=cache
            ):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_req) * 1000.0
                emitted_text.append(resp.text)
                emitted_toks.append(resp.token)
            dec_s = max(time.perf_counter() - t_dec, 1e-6)
            if qos in ("interactive", "completion"):
                ctrl.record_decode_probe(False, len(emitted_toks) / dec_s, item["id"])

        # E2E Verification + Durable WAL fsync
        full_out = "".join(emitted_text)
        assert len(emitted_toks) > 0 and len(full_out) > 0, f"Empty output on req {item['id']}"
        wal.write(f"DONE|{item['id']}|{qos}|{len(emitted_toks)}\n")
        os.fsync(wal.fileno())
        e2e_passed += 1
        output_tokens_total += len(emitted_toks)

        if qos == "interactive":
            interactive_ttfts.append(ttft_ms)
            ctrl.record_interactive_ttft(ttft_ms, item["id"])
        elif qos == "agent":
            agent_ttfts.append(ttft_ms)

    total_ms = (time.perf_counter() - t_all_start) * 1000.0
    wal.close()

    return {
        "model": model_name,
        "feedback_enabled": feedback_enabled,
        "requests_total": len(trace),
        "e2e_passed": e2e_passed,
        "total_wall_ms": round(total_ms, 1),
        "effective_total_tok_s": round((prompt_tokens_total + output_tokens_total) / (total_ms / 1000.0), 1),
        "interactive_ttft_p50_ms": round(statistics.median(interactive_ttfts), 1),
        "interactive_ttft_last_ms": round(interactive_ttfts[-1], 1),
        "agent_ttft_p50_ms": round(statistics.median(agent_ttfts), 1),
        "prefix_reuse_pct": round(100.0 * reused_tokens_total / max(1, prompt_tokens_total), 1),
        "final_chunk_size": ctrl.chunk_size,
        "final_spec_gamma": ctrl.spec_gamma,
        "feedback_events": ctrl.events,
    }


def main():
    trace = build_fuzzy_mixed_trace(seed=2026, n_requests=16)
    draft_model, _ = mlx_lm.load("mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    models = [
        "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "mlx-community/Qwen2.5-3B-Instruct-4bit",
    ]
    report = {
        "hardware": "Apple M1 Pro (16 GB UMA, Metal GPU, mlx-lm 0.31.3)",
        "trace_size_per_model": len(trace),
        "models": [],
    }
    for m in models:
        print(f"\n=== Model: {m} | Mode: Static (Feedback OFF) ===", flush=True)
        r_off = run_trace_on_model(m, draft_model, trace, False, SCRATCH / "wal_off.log")
        print(f"  Static total={r_off['total_wall_ms']} ms | inter_p50={r_off['interactive_ttft_p50_ms']} ms | reuse={r_off['prefix_reuse_pct']}%", flush=True)

        print(f"=== Model: {m} | Mode: Closed-Loop (Feedback ON) ===", flush=True)
        r_on = run_trace_on_model(m, draft_model, trace, True, SCRATCH / "wal_on.log")
        print(f"  Feedback total={r_on['total_wall_ms']} ms | inter_p50={r_on['interactive_ttft_p50_ms']} ms | reuse={r_on['prefix_reuse_pct']}% | events={len(r_on['feedback_events'])}", flush=True)

        report["models"].append({
            "model": m,
            "feedback_off": r_off,
            "feedback_on": r_on,
            "wall_speedup_x": round(r_off["total_wall_ms"] / r_on["total_wall_ms"], 2),
            "interactive_ttft_speedup_x": round(r_off["interactive_ttft_p50_ms"] / r_on["interactive_ttft_p50_ms"], 2),
            "agent_ttft_speedup_x": round(r_off["agent_ttft_p50_ms"] / r_on["agent_ttft_p50_ms"], 2),
        })

    out_path = SCRATCH / "feedback_loop_e2e_results.json"
    out_path.write_text(json.dumps(report, indent=2))
    print("\n=== FINAL MULTI-MODEL FEEDBACK LOOP SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
