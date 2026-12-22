# bench/AGENTS.md

Reproducible benchmark scripts and verified raw JSON outputs:
- `braidserve_bench.json` — Rust 8-thread magazine slab (61.4×), diffusion bump arena (13.4×), 1-user fast-path (17.9×).
- `head_to_head_mlx_results.json` & `run_head_to_head_bench.py` — Live HTTP/SSE comparison against official `mlx_lm.server` (0.31.3) on `Qwen2.5-1.5B-Instruct-4bit`.
- `m1pro_gpu_bench.json` & `m1pro_gpu_bench.py` — Live PyTorch 2.3 MPS FP16 serving (125.9M GQA + 4L DiT).
- `feedback_loop_e2e_results.json` & `braidserve_feedback_e2e.py` — Live multi-model fuzzy/mixed E2E trace (`Qwen2.5-1.5B` & `Qwen2.5-3B`) comparing Feedback OFF vs ON.
- `perf_report.json` & `perf_model.py` — Audited 6-node heterogeneous roofline model anchored to Superfluid v1's measured 64-user baseline.
- `llvm_coverage_report.txt` — Official LLVM 23.1.7 coverage report (100.00% line & function coverage).

## Rules
- Never fabricate or manually edit JSON numbers.
- Keep large model weights, `.venv/`, and temporary `.wal` files gitignored.
