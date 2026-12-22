# crates/braidserve-core/AGENTS.md

Irreducible six-module Rust control plane for BraidServe:
- `src/allocator.rs` — ABA-safe per-thread magazine slab allocator, 3-epoch EBR RDMA retirement ring, and `O(1)` 64-byte-aligned diffusion bump arena.
- `src/hal.rs` — Universal 6-vendor `AcceleratorBackend` HAL (`GoogleTpu`, `NvidiaCuda`, `AmdRocm`, `CerebrasWse`, `AppleMetal`, `AmpereCpu`), `adapt_shape`, and `negotiate_transport`.
- `src/iep.rs` — 7-tuple Inference Execution Planner, transfer-vs-recompute crossover, online EWMA `DriftCalibrator` with roofline fallback, bounded flow gate, and zero-alloc `DecisionTrace`.
- `src/scheduler.rs` — `UnifiedTickScheduler` with 4.3 ns single-user bypass, atomic KV halving, priority aging, step-preemptible Non-AR diffusion Walk-Graph lanes, and HMAC `ClaimCheck` registry.
- `src/sim.rs` — In-process BLIS-style policy simulator for safe P:D and routing evaluation.
- `src/wal.rs` — ARIES `fsync` token WAL, `SplitMix64` deterministic counter PRNG, and `MAX_FAULTS=2` poison-pill quarantine.

## Verification
```bash
cargo test --all-targets
cargo run --release --bin braidserve-bench
```
Target: **31/31 tests passing** and **100.00% LLVM line & function coverage** across all six modules.
