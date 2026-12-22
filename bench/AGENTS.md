# bench/AGENTS.md

Reproducible benchmark scripts and verified raw JSON outputs:
- `braidserve_bench.json` — Rust 8-thread magazine slab (61.4×), diffusion bump arena (13.4×), 1-user fast-path (17.8×).
- `head_to_head_mlx_results.json` & `run_head_to_head_bench.py` — Live HTTP/SSE comparison against official `mlx_lm.server` (0.31.3) on `Qwen2.5-1.5B-Instruct-4bit` ($N=3$).
- `feedback_loop_e2e_results.json` & `braidserve_feedback_e2e.py` — Clean 3-arm live multi-model fuzzy-footer E2E trace (`Qwen2.5-1.5B` & `Qwen2.5-3B`: `cold_static` vs `self_healing` vs `tuned_oracle`, zero `dummy_chunk`).
- `perf_report.json` & `perf_model.py` — Coupled 6-node heterogeneous MoE roofline model anchored to Superfluid v1's measured 64-user baseline.
- `llvm_coverage_report.txt` — Official LLVM 23.1.7 coverage report (100.00% line & function coverage).

## Rules
- Never fabricate or manually edit JSON numbers.
- Keep large model weights, `.venv/`, and temporary `.wal` files gitignored.
