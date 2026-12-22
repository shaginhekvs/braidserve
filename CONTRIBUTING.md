# Contributing to BraidServe

Thank you for contributing to **BraidServe**! Because BraidServe is a lock-free, recursive self-healing inference control plane spanning multi-tiered workloads and heterogeneous hardware, all contributions must preserve our six-module architectural boundaries and pass our verification gates.

## Adding a New Hardware Backend (`AcceleratorBackend`)

1. Inspect `crates/braidserve-core/src/hal.rs` and `crates/braidserve-core/AGENTS.md`.
2. Add your accelerator family or concrete adapter implementing `AcceleratorBackend` and advertising accurate `HardwareCaps` (`MemoryModel`, `ShapeExecutionMode`, `ridge_point_flops_per_byte`, `supported_transports`).
3. **Zero Core Leaks**: Never add vendor-specific `#[cfg]` branches inside `iep.rs` or `scheduler.rs`. Static-shape accelerators (e.g., XLA/CSL) must rely on `adapt_shape` rather than branching in the scheduler.
4. **Day-0 Fallback**: Every backend must support Portable Tier-0 execution and Noise TCP fallback when native AOT megakernels or RDMA fabrics are unavailable.
5. Add unit and transport-negotiation tests in `crates/braidserve-core/tests/cov_allocator_hal.rs`.

## Adding a New Self-Healing Policy or Feedback Action

1. Classify the timescale cleanly: **Loop 1 (inner, ms)** per-tick execution, **Loop 2 (middle, s)** process/fabric recovery, or **Loop 3 (outer, s–min)** meta-control flow/pool reshaping.
2. Add bounded hysteresis / rollback so a noisy signal cannot oscillate or degrade interactive SLOs (e.g., online A/B speculative draft gating or roofline drift fallback).
3. Verify zero regressions in `crates/braidserve-core/tests/` and add a reproducible JSON-emitting benchmark under `bench/`.

## Mandatory Pre-PR Verification Gates

Before opening a pull request:
1. **Full Test Suite**: `make test` must pass 31/31 tests with 0 failures and 0 compiler warnings.
2. **Code Coverage**: Core modules (`allocator.rs`, `hal.rs`, `iep.rs`, `scheduler.rs`, `sim.rs`, `wal.rs`) must maintain ≥98% LLVM line and function coverage (`make coverage`).
3. **Concurrency & WAL Safety**: Any change to `allocator.rs` or `wal.rs` must preserve 8-thread ABA-free allocation, 2-epoch EBR RDMA safety, zero-duplicate WAL replay, and `MAX_FAULTS=2` poison-pill quarantine.
4. **Honest Benchmarks & Paper Sync**: Never hand-edit or fabricate numbers in `paper/main.tex` or `docs/index.html`; regenerate figures from raw JSON logs in `bench/` and reconcile `paper/claims.json`.
