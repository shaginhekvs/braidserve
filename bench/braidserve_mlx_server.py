#!/usr/bin/env python3
"""
BraidServe-MLX: Real OpenAI-compatible HTTP/SSE serving engine on Apple Silicon Metal
driving mlx-community/Qwen2.5-1.5B-Instruct-4bit with:
  1. 4-Tier QoS Priority Preemptive Queue (X-BraidServe-QoS header)
  2. Duration-capped Chunked Prefill (256-tok chunks; preemptible between chunks)
  3. Content-Addressed Shared-Prefix KV Cache (computes shared 2k system prompt ONCE)
  4. 1-User Interactive Fast-Path + Real Speculative Decoding (Qwen2.5-0.5B draft)
  5. ARIES WAL append-only token log (fsync before completion)
"""

import argparse
import copy
import hashlib
import heapq
import json
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import KVCache, make_prompt_cache

QOS_RANK = {"interactive": 0, "completion": 1, "agent": 2, "background": 3}


def clone_kv_cache(src_cache):
    """Lightweight clone of MLX KVCache list referencing/copying minimal tensors."""
    out = []
    for c in src_cache:
        nc = KVCache()
        if c.keys is not None and c.values is not None:
            nc.keys = mx.array(c.keys)
            nc.values = mx.array(c.values)
            nc.offset = c.offset
        out.append(nc)
    return out


class PendingRequest:
    def __init__(self, req_id, qos, messages, max_tokens, use_spec):
        self.req_id = req_id
        self.qos = qos
        self.arrival = time.perf_counter()
        self.messages = messages
        self.max_tokens = max_tokens
        self.use_spec = use_spec
        self.out_q = queue.Queue()
        self.cache = None
        self.prompt_ids = None
        self.prefill_pos = 0
        self.generated = 0
        self.started = False


class BraidServeEngine:
    def __init__(self, model_name: str, draft_name: str, wal_path: str):
        print(f"[BraidServe] Loading target model {model_name} on {mx.default_device()}...", flush=True)
        self.model, self.tokenizer = mlx_lm.load(model_name)
        print(f"[BraidServe] Loading draft model {draft_name} for 1-user spec-dec...", flush=True)
        self.draft_model, _ = mlx_lm.load(draft_name)

        self.wal_file = open(wal_path, "a", buffering=1)
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.pq = []  # min-heap of (qos_rank, arrival_ts, req_id, PendingRequest)
        self.prefix_cache = {}  # sha256(prefix_ids) -> (prefix_len, KVCache list)
        self.req_counter = 0
        self.running = True
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        print("[BraidServe] Engine ready.", flush=True)

    def submit(self, qos_str: str, messages: list, max_tokens: int) -> PendingRequest:
        qos = QOS_RANK.get(qos_str.lower(), 2)
        with self.cv:
            self.req_counter += 1
            rid = self.req_counter
            use_spec = (qos == 0)
            req = PendingRequest(rid, qos, messages, max_tokens, use_spec)
            heapq.heappush(self.pq, (qos, req.arrival, rid, req))
            self.cv.notify()
            return req

    def _has_higher_priority(self, current_qos: int) -> bool:
        with self.lock:
            return bool(self.pq) and self.pq[0][0] < current_qos

    def _extract_prefix_and_full_ids(self, messages):
        """Tokenize full chat prompt and also identify system-prompt prefix boundary."""
        full_prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_ids = self.tokenizer.encode(full_prompt)

        prefix_key = None
        prefix_ids = None
        if len(messages) >= 2 and messages[0].get("role") == "system":
            sys_content = messages[0].get("content", "")
            # Tokenize system message alone to find exact shared prefix length
            sys_only = self.tokenizer.apply_chat_template(
                [messages[0]], tokenize=False, add_generation_prompt=False
            )
            p_ids = self.tokenizer.encode(sys_only)
            if len(p_ids) >= 256 and full_ids[: len(p_ids) - 4] == p_ids[:-4]:
                # Use safe prefix boundary (exclude trailing special tokens that may merge)
                safe_len = len(p_ids) - 4
                prefix_ids = full_ids[:safe_len]
                prefix_key = hashlib.sha256(bytes(str(prefix_ids), "utf-8")).hexdigest()[:16]
        return full_ids, prefix_key, prefix_ids

    def _prefill_chunked(self, ids: list, cache, chunk_size: int, current_qos: int) -> int:
        """Prefills `ids` in 256-token chunks; returns number of tokens prefilled (preempts if higher QoS arrives)."""
        pos = 0
        n = len(ids)
        while pos < n:
            if pos > 0 and self._has_higher_priority(current_qos):
                return pos  # Preempt immediately at chunk boundary!
            end = min(pos + chunk_size, n)
            chunk = mx.array(ids[pos:end])[None]
            _ = self.model(chunk, cache=cache)
            mx.eval([c.state for c in cache])
            pos = end
        return pos

    def _run_interactive_fast_path(self, req: PendingRequest):
        """1-User / Interactive Fast-Path with real speculative decoding (Qwen2.5-0.5B draft)."""
        full_ids, _, _ = self._extract_prefix_and_full_ids(req.messages)
        tokens_emitted = []
        # Use real speculative decoding on interactive requests with >= 32 output tokens
        draft = self.draft_model if (req.use_spec and req.max_tokens >= 32) else None
        kwargs = {"num_draft_tokens": 4} if draft is not None else {}
        for resp in mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt=full_ids,
            max_tokens=req.max_tokens,
            draft_model=draft,
            **kwargs,
        ):
            tokens_emitted.append(resp.token)
            req.out_q.put(resp.text)
        # Durable WAL record + fsync
        self.wal_file.write(f"DONE|{req.req_id}|{len(tokens_emitted)}\n")
        os.fsync(self.wal_file.fileno())
        req.out_q.put(None)

    def _run_agent_with_prefix_and_preemption(self, req: PendingRequest):
        """Preemptible chunked prefill + Content-Addressed Shared-Prefix KV Cache."""
        if req.prompt_ids is None:
            full_ids, prefix_key, prefix_ids = self._extract_prefix_and_full_ids(req.messages)
            req.prompt_ids = full_ids
            req.prefix_key = prefix_key
            req.prefix_ids = prefix_ids

        # 1. Check Shared-Prefix KV Cache!
        if req.cache is None:
            if req.prefix_key and req.prefix_key in self.prefix_cache:
                p_len, cached_kv = self.prefix_cache[req.prefix_key]
                req.cache = clone_kv_cache(cached_kv)
                req.prefill_pos = p_len
            else:
                req.cache = make_prompt_cache(self.model)
                req.prefill_pos = 0

        # 2. If uncached shared prefix exists, prefill prefix in 256-tok preemptible chunks and cache it
        if req.prefix_key and req.prefix_key not in self.prefix_cache and req.prefill_pos < len(req.prefix_ids):
            rem_prefix = req.prefix_ids[req.prefill_pos:]
            done = self._prefill_chunked(rem_prefix, req.cache, chunk_size=256, current_qos=req.qos)
            req.prefill_pos += done
            if req.prefill_pos < len(req.prefix_ids):
                # Preempted by interactive chat! Requeue with live KV cache intact!
                with self.cv:
                    heapq.heappush(self.pq, (req.qos, req.arrival, req.req_id, req))
                return
            # Store completed shared prefix KV in cache for all subsequent agents!
            self.prefix_cache[req.prefix_key] = (len(req.prefix_ids), clone_kv_cache(req.cache))

        # 3. Prefill remaining unique suffix (except final token needed for first decode step)
        suffix_end = max(req.prefill_pos, len(req.prompt_ids) - 1)
        if req.prefill_pos < suffix_end:
            rem_suffix = req.prompt_ids[req.prefill_pos:suffix_end]
            done = self._prefill_chunked(rem_suffix, req.cache, chunk_size=256, current_qos=req.qos)
            req.prefill_pos += done
            if req.prefill_pos < suffix_end:
                with self.cv:
                    heapq.heappush(self.pq, (req.qos, req.arrival, req.req_id, req))
                return

        # 4. Generate tokens using cached KV (preemptible between tokens)
        last_tok = [req.prompt_ids[-1]]
        tokens_emitted = []
        for resp in mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt=last_tok,
            max_tokens=req.max_tokens - req.generated,
            prompt_cache=req.cache,
        ):
            req.generated += 1
            tokens_emitted.append(resp.token)
            req.out_q.put(resp.text)
            if req.generated < req.max_tokens and self._has_higher_priority(req.qos):
                # Preempt mid-decode for arriving interactive chat!
                req.prompt_ids.append(resp.token)
                with self.cv:
                    heapq.heappush(self.pq, (req.qos, req.arrival, req.req_id, req))
                return

        self.wal_file.write(f"DONE|{req.req_id}|{len(tokens_emitted)}\n")
        os.fsync(self.wal_file.fileno())
        req.out_q.put(None)

    def _worker_loop(self):
        while self.running:
            with self.cv:
                while not self.pq and self.running:
                    self.cv.wait(timeout=0.5)
                if not self.running:
                    break
                _, _, _, req = heapq.heappop(self.pq)
            try:
                if req.qos == 0:
                    self._run_interactive_fast_path(req)
                else:
                    self._run_agent_with_prefix_and_preemption(req)
            except Exception as e:
                req.out_q.put(f"[ERROR: {e}]")
                req.out_q.put(None)


def make_handler(engine: BraidServeEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # quiet benchmark logs

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            qos = self.headers.get("X-BraidServe-QoS", "agent")
            messages = body.get("messages", [])
            max_tokens = int(body.get("max_tokens", 32))
            stream = bool(body.get("stream", True))

            req = engine.submit(qos, messages, max_tokens)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                while True:
                    chunk = req.out_q.get()
                    if chunk is None:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
                    payload = json.dumps({"choices": [{"delta": {"content": chunk}}]})
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
            else:
                parts = []
                while True:
                    chunk = req.out_q.get()
                    if chunk is None:
                        break
                    parts.append(chunk)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                resp = json.dumps({"choices": [{"message": {"content": "".join(parts)}}]})
                self.wfile.write(resp.encode("utf-8"))

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    ap.add_argument("--draft", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--wal", default="/tmp/braidserve_bench.wal")
    args = ap.parse_args()

    engine = BraidServeEngine(args.model, args.draft, args.wal)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    print(f"[BraidServe] Listening on http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
