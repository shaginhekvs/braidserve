# AGENTS.md — BraidServe Contributor & Agent Guide

Welcome to **BraidServe** — a recursive self-healing, lock-free Rust control plane for serving multi-tiered AI workloads (AR chat, coding agents, batch jobs, Non-AR diffusion, multimodal encoders) across heterogeneous hardware fleets (Google TPU, NVIDIA, AMD GPU, Cerebras WSE, Apple Silicon, Ampere ARM64).

This guide is for both **human contributors** and **coding agents**. Read the relevant subsystem `AGENTS.md` before editing:

| Directory | What Lives Here & When to Read It |
| :--- | :--- |
| `crates/braidserve-core/AGENTS.md` | Irreducible 6-module Rust core (`allocator`, `hal`, `iep`, `scheduler`, `sim`, `wal`) & 100% coverage tests |
| `bench/AGENTS.md` | Reproducible Rust, `mlx_lm.server`, PyTorch MPS, live feedback E2E, and 6-node roofline benchmarks |
| `paper/AGENTS.md` | LaTeX manuscript, Transformer-Explainer SVG diagrams, matplotlib figures, HTML export, and `claims.json` |

## Quick Commands

```bash
make build       # Build release Rust control plane
make test        # Run all 31 concurrency, HAL, IEP, scheduler, WAL & sim proofs
make bench       # Run Rust allocator & scheduler microbenchmarks
make coverage    # Generate LLVM coverage profile
make figures     # Regenerate SVG + matplotlib figures and sync to docs/assets/
make paper       # Recompile paper/main.pdf and paper/braidserve_paper.pdf
```

## Non-Negotiable Architecture Invariants

1. **Zero-Mutex Hot Path**: Never introduce global locks on the KV allocation (`allocator.rs`) or tick dispatch (`scheduler.rs`) hot paths.
2. **2-Epoch EBR RDMA Safety**: Freed KV blocks referenced by GPU/RDMA fences must never be reused before two global epochs advance.
3. **Zero-Duplicate ARIES WAL & Poison-Pill Cap**: Every delivered token must be `fsync`ed before client delivery; recovery replays strictly from `prompt || committed[..last_acked_seq]`; sessions exceeding `MAX_FAULTS=2` must be quarantined.
4. **HMAC Claim-Check Isolation**: Multimodal encoders have zero RDMA `rkey` access and pass embeddings strictly via tenant-scoped HMAC-signed `ClaimCheck` handles with pre-decode bomb caps.
5. **Universal HAL Cleanliness**: Keep `iep.rs` and `scheduler.rs` hardware-agnostic; express hardware differences solely through `HardwareCaps`, `adapt_shape`, and `negotiate_transport` in `hal.rs`.
6. **Evidence Honesty**: Never conflate directly measured Apple M1 Pro numbers with modeled 6-node roofline projections in docs, figures, or the paper.
